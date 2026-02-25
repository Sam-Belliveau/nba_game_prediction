"""Tests for the Continuous-Time NBA Transformer (multi-head).

Covers tensor shape invariants, Kaiser-windowed Fourier features,
token fusion, causal mask correctness, and forward+backward pass
for the multi-head output model.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import pytest

# Ensure the transformer source directory is on sys.path
TRANSFORMER_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(TRANSFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFORMER_DIR))

from config import TransformerConfig, resolve_device
from fourier_features import (
    KaiserFourierEmbedding,
    KaiserFourierFeature,
    ContinuousFourierEncoder,
)
from embeddings import (
    ActionEmbedding,
    IsFieldGoalEmbedding,
    LocationEmbedding,
    PeriodEmbedding,
    PlayerEmbedding,
    ShotResultEmbedding,
    ShotValueEmbedding,
    SubTypeEmbedding,
    TeamEmbedding,
)
from fusion import TokenFusion
from model import CausalNBATransformer


# Use CPU for deterministic, fast testing
TEST_DEVICE = torch.device("cpu")

TEST_CONFIG = TransformerConfig(
    d_model=64,
    n_heads=4,
    n_layers=2,
    d_fourier=16,
    kaiser_beta=14.0,
    dropout=0.0,
    max_sequence_length=20,
    num_action_categories=32,
    num_players=100,
    num_sub_types=66,
    num_teams=40,
    num_shot_results=4,
    num_shot_values=5,
    num_locations=4,
    num_periods=8,
    num_is_field_goal=3,
    d_fourier_score_diff=8,
    d_fourier_points_total=8,
    d_fourier_shot_distance=6,
    d_fourier_x_legacy=6,
    d_fourier_y_legacy=6,
    device_str="cpu",
)

BATCH_SIZE = 2
SEQ_LEN = 10


@pytest.fixture
def sample_batch() -> dict[str, torch.Tensor]:
    """Create a small synthetic batch for testing with all features."""
    return {
        "game_clock": torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0,
        "action_ids": torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN)),
        "player_ids": torch.randint(0, 100, (BATCH_SIZE, SEQ_LEN)),
        "score_diff": torch.randn(BATCH_SIZE, SEQ_LEN) * 10,
        "period_ids": torch.randint(1, 5, (BATCH_SIZE, SEQ_LEN)),
        "sub_type_ids": torch.randint(0, 64, (BATCH_SIZE, SEQ_LEN)),
        "team_ids": torch.randint(0, 40, (BATCH_SIZE, SEQ_LEN)),
        "shot_result_ids": torch.randint(0, 3, (BATCH_SIZE, SEQ_LEN)),
        "is_field_goal_ids": torch.randint(0, 2, (BATCH_SIZE, SEQ_LEN)),
        "shot_value_ids": torch.randint(0, 4, (BATCH_SIZE, SEQ_LEN)),
        "x_legacy": torch.randn(BATCH_SIZE, SEQ_LEN) * 100,
        "y_legacy": torch.randn(BATCH_SIZE, SEQ_LEN) * 100,
        "shot_distance": torch.rand(BATCH_SIZE, SEQ_LEN) * 30,
        "points_total": torch.randint(0, 50, (BATCH_SIZE, SEQ_LEN)).float(),
        "location_ids": torch.randint(0, 3, (BATCH_SIZE, SEQ_LEN)),
        "padding_mask": torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.bool),
    }


# =====================================================================
# Fourier Features — KaiserFourierEmbedding (game clock)
# =====================================================================


class TestKaiserFourierEmbedding:
    def test_output_shape(self) -> None:
        emb = KaiserFourierEmbedding(d_fourier=16, kaiser_beta=14.0)
        game_clock = torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0
        output = emb(game_clock)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 16)

    def test_output_shape_64(self) -> None:
        emb = KaiserFourierEmbedding(d_fourier=64, kaiser_beta=14.0)
        game_clock = torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0
        output = emb(game_clock)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_different_times_produce_different_embeddings(self) -> None:
        emb = KaiserFourierEmbedding(d_fourier=16, kaiser_beta=14.0)
        clock_a = torch.tensor([[0.0, 100.0]])
        clock_b = torch.tensor([[500.0, 2880.0]])
        emb_a = emb(clock_a)
        emb_b = emb(clock_b)
        assert not torch.allclose(emb_a, emb_b)

    def test_deterministic(self) -> None:
        emb = KaiserFourierEmbedding(d_fourier=16, kaiser_beta=14.0)
        clock = torch.tensor([[720.0, 1440.0]])
        out1 = emb(clock)
        out2 = emb(clock)
        assert torch.allclose(out1, out2)

    def test_d_fourier_must_be_even(self) -> None:
        with pytest.raises(AssertionError):
            KaiserFourierEmbedding(d_fourier=15)

    def test_kaiser_fourier_embedding_kernel_properties(self) -> None:
        """Mathematically verifies the continuous-time attention kernel properties."""

        # Initialize the corrected embedder
        embedder = KaiserFourierEmbedding(d_fourier=64, kaiser_beta=6.0)

        # Setup test time variables (Shape: [Batch=1, SeqLen=1])
        t_base = torch.tensor([[1000.0]])
        t_close = torch.tensor([[1005.0]])  # 5 seconds later
        t_far = torch.tensor([[1060.0]])  # 60 seconds later
        t_extreme = torch.tensor([[2000.0]])  # 1000 seconds later

        # Generate embeddings
        emb_base = embedder(t_base)
        emb_close = embedder(t_close)
        emb_far = embedder(t_far)
        emb_extreme = embedder(t_extreme)

        # Calculate unnormalized attention scores (dot products)
        dot_self = torch.sum(emb_base * emb_base, dim=-1)
        dot_close = torch.sum(emb_base * emb_close, dim=-1)
        dot_far = torch.sum(emb_base * emb_far, dim=-1)
        dot_extreme = torch.sum(emb_base * emb_extreme, dim=-1)

        # ---------------------------------------------------------
        # Property 1 & 2: Peak at Delta=0 and Monotonic Decay
        # ---------------------------------------------------------
        assert dot_self.item() > dot_close.item(), (
            f"Expected self-attention ({dot_self.item():.2f}) to be > close attention ({dot_close.item():.2f})"
        )

        assert dot_close.item() > dot_far.item(), (
            f"Expected smooth decay: close attention ({dot_close.item():.2f}) > far attention ({dot_far.item():.2f})"
        )

        assert dot_far.item() > dot_extreme.item(), (
            f"Expected continued decay: far attention ({dot_far.item():.2f}) > extreme attention ({dot_extreme.item():.2f})"
        )

        # ---------------------------------------------------------
        # Property 3: Shift-Invariance (Trigonometric Identity)
        # ---------------------------------------------------------
        # The dot product of (t, t + 10) must equal (t + 1000, t + 1010)
        t_base_shifted = torch.tensor([[2000.0]])
        t_close_shifted = torch.tensor([[2010.0]])

        emb_base_shifted = embedder(t_base_shifted)
        emb_close_shifted = embedder(t_close_shifted)

        # Calculate dot product for a 10-second gap at t=1000
        dot_gap_early = torch.sum(emb_base * embedder(torch.tensor([[1010.0]])), dim=-1)

        # Calculate dot product for a 10-second gap at t=2000
        dot_gap_late = torch.sum(emb_base_shifted * emb_close_shifted, dim=-1)

        torch.testing.assert_close(
            dot_gap_early,
            dot_gap_late,
            rtol=1e-4,
            atol=1e-4,
            msg="Embedding failed shift-invariance. The kernel is dependent on absolute time, not relative time.",
        )


# =====================================================================
# KaiserFourierFeature (general-purpose)
# =====================================================================


class TestKaiserFourierFeature:
    def test_output_shape(self) -> None:
        feat = KaiserFourierFeature(d_out=12, scale=50.0)
        x = torch.randn(BATCH_SIZE, SEQ_LEN)
        output = feat(x)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 12)

    def test_d_out_must_be_even(self) -> None:
        with pytest.raises(AssertionError):
            KaiserFourierFeature(d_out=7, scale=1.0)

    def test_different_values_produce_different_embeddings(self) -> None:
        feat = KaiserFourierFeature(d_out=12, scale=50.0)
        a = torch.tensor([[5.0, 10.0]])
        b = torch.tensor([[30.0, 45.0]])
        emb_a = feat(a)
        emb_b = feat(b)
        assert not torch.allclose(emb_a, emb_b)

    def test_negative_values_produce_valid_embeddings(self) -> None:
        """Negative values should produce finite, non-zero embeddings."""
        feat = KaiserFourierFeature(d_out=12, scale=50.0)
        neg = torch.tensor([[-10.0, -25.0, -50.0]])
        output = feat(neg)
        assert torch.isfinite(output).all()
        assert output.abs().sum() > 0  # not all zeros

    def test_negative_differs_from_positive(self) -> None:
        """Sign matters — -5 and +5 should produce different embeddings."""
        feat = KaiserFourierFeature(d_out=12, scale=50.0)
        pos = feat(torch.tensor([[5.0]]))
        neg = feat(torch.tensor([[-5.0]]))
        assert not torch.allclose(pos, neg)

    def test_deterministic(self) -> None:
        feat = KaiserFourierFeature(d_out=12, scale=50.0)
        x = torch.tensor([[15.0, -3.0]])
        out1 = feat(x)
        out2 = feat(x)
        assert torch.allclose(out1, out2)

    def test_nearby_values_more_similar(self) -> None:
        """Values closer together should have higher cosine similarity."""
        feat = KaiserFourierFeature(d_out=32, scale=50.0)
        base = feat(torch.tensor([[10.0]]))
        close = feat(torch.tensor([[11.0]]))
        far = feat(torch.tensor([[40.0]]))

        sim_close = torch.nn.functional.cosine_similarity(
            base.flatten(), close.flatten(), dim=0
        )
        sim_far = torch.nn.functional.cosine_similarity(
            base.flatten(), far.flatten(), dim=0
        )
        assert sim_close > sim_far


# =====================================================================
# ContinuousFourierEncoder
# =====================================================================


class TestContinuousFourierEncoder:
    def test_output_shape(self) -> None:
        encoder = ContinuousFourierEncoder(
            d_score_diff=8,
            d_points_total=8,
            d_shot_distance=6,
            d_x_legacy=6,
            d_y_legacy=6,
        )
        output = encoder(
            score_diff=torch.randn(BATCH_SIZE, SEQ_LEN),
            points_total=torch.rand(BATCH_SIZE, SEQ_LEN) * 100,
            shot_distance=torch.rand(BATCH_SIZE, SEQ_LEN) * 30,
            x_legacy=torch.randn(BATCH_SIZE, SEQ_LEN) * 100,
            y_legacy=torch.randn(BATCH_SIZE, SEQ_LEN) * 100,
        )
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 34)  # 8+8+6+6+6

    def test_total_d(self) -> None:
        encoder = ContinuousFourierEncoder(
            d_score_diff=8,
            d_points_total=8,
            d_shot_distance=6,
            d_x_legacy=6,
            d_y_legacy=6,
        )
        assert encoder.total_d == 34

    def test_encode_single(self) -> None:
        encoder = ContinuousFourierEncoder(
            d_score_diff=8,
            d_points_total=8,
            d_shot_distance=6,
            d_x_legacy=6,
            d_y_legacy=6,
        )
        x = torch.randn(BATCH_SIZE, SEQ_LEN)
        output = encoder.encode_single(x, "score_diff")
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 8)

    def test_get_feature_dim(self) -> None:
        encoder = ContinuousFourierEncoder(
            d_score_diff=8,
            d_points_total=8,
            d_shot_distance=6,
            d_x_legacy=6,
            d_y_legacy=6,
        )
        assert encoder.get_feature_dim("score_diff") == 8
        assert encoder.get_feature_dim("x_legacy") == 6


# =====================================================================
# Embeddings
# =====================================================================


class TestEmbeddings:
    def test_action_embedding_shape(self) -> None:
        emb = ActionEmbedding(num_categories=32, d_model=64)
        ids = torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_player_embedding_shape(self) -> None:
        # num_players now includes the sentinel (no +1 internally)
        emb = PlayerEmbedding(num_players=101, d_model=64)
        ids = torch.randint(0, 101, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_player_embedding_uses_direct_index(self) -> None:
        """Player IDs should be used as direct indices (no hashing)."""
        emb = PlayerEmbedding(num_players=101, d_model=64)
        # Sentinel (0) should produce zeros due to padding_idx
        sentinel = emb(torch.zeros(1, 1, dtype=torch.long))
        assert torch.allclose(sentinel, torch.zeros(1, 1, 64))

    def test_sub_type_embedding_shape(self) -> None:
        emb = SubTypeEmbedding(num_sub_types=66, d_model=64)
        ids = torch.randint(0, 64, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_team_embedding_shape(self) -> None:
        emb = TeamEmbedding(num_teams=40, d_model=64)
        # Pass large NBA-style team IDs — they should be hashed internally
        ids = torch.tensor([[1610612737, 1610612738]] * BATCH_SIZE)
        out = emb(ids)
        assert out.shape == (BATCH_SIZE, 2, 64)

    def test_period_embedding_shape(self) -> None:
        emb = PeriodEmbedding(num_periods=8, d_model=64)
        ids = torch.randint(1, 5, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_shot_result_embedding_shape(self) -> None:
        emb = ShotResultEmbedding(num_shot_results=4, d_model=64)
        ids = torch.randint(0, 3, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_location_embedding_shape(self) -> None:
        emb = LocationEmbedding(num_locations=4, d_model=64)
        ids = torch.randint(0, 3, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)


# =====================================================================
# Token Fusion
# =====================================================================


class TestTokenFusion:
    def test_output_shape(self) -> None:
        fusion = TokenFusion(d_fourier=16, d_model=64, dropout=0.0)
        fourier = torch.randn(BATCH_SIZE, SEQ_LEN, 16)
        streams = [torch.randn(BATCH_SIZE, SEQ_LEN, 64) for _ in range(10)]
        output = fusion(fourier, *streams)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_additive_fusion_is_commutative(self) -> None:
        """Sum-based fusion should be order-independent (ignoring LayerNorm)."""
        fusion = TokenFusion(d_fourier=16, d_model=64, dropout=0.0)
        fourier = torch.randn(BATCH_SIZE, SEQ_LEN, 16)
        streams = [torch.randn(BATCH_SIZE, SEQ_LEN, 64) for _ in range(10)]
        out1 = fusion(fourier, *streams)
        # Reverse the d_model streams — should get same result since it's a sum
        out2 = fusion(fourier, *reversed(streams))
        assert torch.allclose(out1, out2, atol=1e-5)


# =====================================================================
# Causal Mask
# =====================================================================


class TestCausalMask:
    def test_mask_blocks_future_tokens(self) -> None:
        """The causal mask must be -inf (or large negative) above the diagonal.

        This ensures position i cannot attend to positions > i.
        """
        model = CausalNBATransformer(TEST_CONFIG)
        mask = model._get_causal_mask(5, device=TEST_DEVICE)

        # mask[i, j] should be -inf for j > i (future positions)
        for i in range(5):
            for j in range(5):
                if j > i:
                    assert mask[i, j] == float("-inf") or mask[i, j] < -1e9, (
                        f"Future position mask[{i},{j}] = {mask[i, j]} is not blocking"
                    )

    def test_mask_allows_past_and_present(self) -> None:
        """Positions <= i should be 0 (allowed)."""
        model = CausalNBATransformer(TEST_CONFIG)
        mask = model._get_causal_mask(5, device=TEST_DEVICE)

        for i in range(5):
            for j in range(i + 1):
                assert mask[i, j] == 0.0, (
                    f"Past/present mask[{i},{j}] = {mask[i, j]} should be 0"
                )

    def test_mask_is_cached(self) -> None:
        """Requesting the same seq_len should return the same object."""
        model = CausalNBATransformer(TEST_CONFIG)
        mask1 = model._get_causal_mask(5, device=TEST_DEVICE)
        mask2 = model._get_causal_mask(5, device=TEST_DEVICE)
        assert mask1 is mask2  # same object, not a copy


# =====================================================================
# Full Model Forward + Backward
# =====================================================================


class TestCausalNBATransformer:
    def test_output_shapes(self, sample_batch: dict[str, torch.Tensor]) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        outputs = model(**sample_batch)

        # Categorical heads
        assert outputs["logits_action"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_action_categories,
        )
        assert outputs["logits_sub_type"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_sub_types,
        )
        assert outputs["logits_player"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_players + 1,
        )
        assert outputs["logits_team"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_teams,
        )
        assert outputs["logits_period"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_periods,
        )
        assert outputs["logits_shot_result"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_shot_results,
        )
        assert outputs["logits_location"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_locations,
        )
        assert outputs["logits_is_field_goal"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_is_field_goal,
        )
        assert outputs["logits_shot_value"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_shot_values,
        )

        # Continuous heads (Fourier embedding space)
        assert outputs["pred_game_clock"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_fourier,
        )
        assert outputs["pred_score_diff"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_fourier_score_diff,
        )
        assert outputs["pred_points_total"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_fourier_points_total,
        )
        assert outputs["pred_shot_distance"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_fourier_shot_distance,
        )
        assert outputs["pred_x_legacy"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_fourier_x_legacy,
        )
        assert outputs["pred_y_legacy"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_fourier_y_legacy,
        )

        # Hidden states
        assert outputs["hidden_states"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_model,
        )

    def test_forward_backward_pass(self, sample_batch: dict[str, torch.Tensor]) -> None:
        """The model must be able to compute loss and backpropagate."""
        model = CausalNBATransformer(TEST_CONFIG)
        outputs = model(**sample_batch)

        # Use action head for loss
        logits = outputs["logits_action"]
        targets = torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN))
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        # Also test cosine loss on a continuous head
        pred_emb = outputs["pred_score_diff"]
        with torch.no_grad():
            target_emb = model.continuous_fourier.encode_single(
                sample_batch["score_diff"], "score_diff"
            )
        cos_loss = (
            1.0
            - torch.nn.functional.cosine_similarity(pred_emb, target_emb, dim=-1).mean()
        )
        total_loss = loss + cos_loss
        total_loss.backward()

        # Verify gradients exist
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
        )
        assert has_grad, "No gradients computed during backward pass"

    def test_deterministic_output(self, sample_batch: dict[str, torch.Tensor]) -> None:
        """Same input should produce identical output in eval mode."""
        model = CausalNBATransformer(TEST_CONFIG)
        model.eval()

        with torch.no_grad():
            out1 = model(**sample_batch)
            out2 = model(**sample_batch)

        assert torch.allclose(out1["logits_action"], out2["logits_action"], atol=1e-6)
        assert torch.allclose(
            out1["pred_score_diff"], out2["pred_score_diff"], atol=1e-6
        )

    def test_logits_are_finite(self, sample_batch: dict[str, torch.Tensor]) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        model.eval()
        with torch.no_grad():
            outputs = model(**sample_batch)
        for key, val in outputs.items():
            assert torch.isfinite(val).all(), f"{key} contains non-finite values"

    def test_all_heads_produce_different_outputs(
        self, sample_batch: dict[str, torch.Tensor]
    ) -> None:
        """Different categorical heads should produce different logits."""
        model = CausalNBATransformer(TEST_CONFIG)
        model.eval()
        with torch.no_grad():
            outputs = model(**sample_batch)

        action_sum = outputs["logits_action"].sum().item()
        sub_type_sum = outputs["logits_sub_type"].sum().item()
        assert action_sum != sub_type_sum, (
            "Action and sub_type heads produce identical outputs"
        )


# =====================================================================
# Device Resolution
# =====================================================================


class TestDeviceResolution:
    def test_cpu_explicit(self) -> None:
        assert resolve_device("cpu") == torch.device("cpu")

    def test_auto_resolves(self) -> None:
        device = resolve_device("auto")
        assert device.type in ("mps", "cpu")
