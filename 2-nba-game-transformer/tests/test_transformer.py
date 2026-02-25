"""Tests for the refactored Causal NBA Transformer (per-stream MLP heads).

Covers:
  - SinusoidalEncoding shape and properties
  - Embedding shapes (including right-sized PeriodEmbedding)
  - Concatenated token formation
  - Causal mask correctness
  - Full model forward + backward pass with new architecture
  - Per-stream MLP head outputs
  - Auxiliary game-state head outputs
  - StreamMLP shape verification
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
from fourier_features import SinusoidalEncoding
from model import CausalNBATransformer, PeriodEmbedding, StreamMLP


# Use CPU for deterministic, fast testing
TEST_DEVICE = torch.device("cpu")

TEST_CONFIG = TransformerConfig(
    d_time_dims=32,
    d_score_diff_dims=32,
    d_points_total_dims=24,
    d_action_dims=16,
    d_player_dims=24,
    d_team_dims=16,
    d_sub_type_dims=8,
    d_period_dims=8,
    # d_model inferred = 32+32+24+16+24+16+8+8 = 160
    n_heads=8,  # 160 / 8 = 20 per head ✓
    n_layers=2,
    dropout=0.0,
    max_sequence_length=20,
    num_action_categories=32,
    num_players=100,
    num_sub_types=66,
    num_teams=40,
    num_periods=8,
    d_embed_period=8,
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
        "points_total": torch.randint(0, 50, (BATCH_SIZE, SEQ_LEN)).float(),
        "padding_mask": torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.bool),
    }


# =====================================================================
# Sinusoidal Encoding
# =====================================================================


class TestSinusoidalEncoding:
    def test_output_shape(self) -> None:
        enc = SinusoidalEncoding(d_fourier=16)
        game_clock = torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0
        output = enc(game_clock)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 16)

    def test_output_shape_64(self) -> None:
        enc = SinusoidalEncoding(d_fourier=64)
        game_clock = torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0
        output = enc(game_clock)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_different_times_produce_different_embeddings(self) -> None:
        enc = SinusoidalEncoding(d_fourier=16)
        clock_a = torch.tensor([[0.0, 100.0]])
        clock_b = torch.tensor([[500.0, 2880.0]])
        emb_a = enc(clock_a)
        emb_b = enc(clock_b)
        assert not torch.allclose(emb_a, emb_b)

    def test_deterministic(self) -> None:
        enc = SinusoidalEncoding(d_fourier=16)
        clock = torch.tensor([[720.0, 1440.0]])
        out1 = enc(clock)
        out2 = enc(clock)
        assert torch.allclose(out1, out2)

    def test_d_fourier_must_be_even(self) -> None:
        with pytest.raises(AssertionError):
            SinusoidalEncoding(d_fourier=15)


# =====================================================================
# Embeddings
# =====================================================================


class TestEmbeddings:
    def test_period_embedding_shape(self) -> None:
        emb = PeriodEmbedding(num_periods=8, d_model=64, d_embed=16)
        ids = torch.randint(1, 5, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)


# =====================================================================
# StreamMLP
# =====================================================================


class TestStreamMLP:
    def test_output_shape(self) -> None:
        mlp = StreamMLP(d_input=160, d_output=32)
        x = torch.randn(BATCH_SIZE, SEQ_LEN, 160)
        assert mlp(x).shape == (BATCH_SIZE, SEQ_LEN, 32)

    def test_different_stream_sizes(self) -> None:
        for d_out in [8, 16, 32, 64, 128]:
            mlp = StreamMLP(d_input=160, d_output=d_out)
            x = torch.randn(2, 5, 160)
            assert mlp(x).shape == (2, 5, d_out)


# =====================================================================
# Causal Mask
# =====================================================================


class TestCausalMask:
    def test_mask_blocks_future_tokens(self) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        mask = model._get_causal_mask(5, device=TEST_DEVICE)
        for i in range(5):
            for j in range(5):
                if j > i:
                    assert mask[i, j] == float("-inf") or mask[i, j] < -1e9

    def test_mask_allows_past_and_present(self) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        mask = model._get_causal_mask(5, device=TEST_DEVICE)
        for i in range(5):
            for j in range(i + 1):
                assert mask[i, j] == 0.0

    def test_mask_is_cached(self) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        mask1 = model._get_causal_mask(5, device=TEST_DEVICE)
        mask2 = model._get_causal_mask(5, device=TEST_DEVICE)
        assert mask1 is mask2


# =====================================================================
# Full Model Forward + Backward
# =====================================================================


class TestCausalNBATransformer:
    def test_d_model_is_sum_of_stream_dims(self) -> None:
        """d_model should be inferred from per-stream dims."""
        assert TEST_CONFIG.d_model == (
            TEST_CONFIG.d_time_dims
            + TEST_CONFIG.d_score_diff_dims
            + TEST_CONFIG.d_points_total_dims
            + TEST_CONFIG.d_action_dims
            + TEST_CONFIG.d_player_dims
            + TEST_CONFIG.d_team_dims
            + TEST_CONFIG.d_sub_type_dims
            + TEST_CONFIG.d_period_dims
        )

    def test_output_shapes(self, sample_batch: dict[str, torch.Tensor]) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        outputs = model(**sample_batch)

        d_model = TEST_CONFIG.d_model

        # Per-stream MLP predictions
        assert outputs["pred_time"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_time_dims,
        )
        assert outputs["pred_score_diff"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_score_diff_dims,
        )
        assert outputs["pred_points_total"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.d_points_total_dims,
        )

        # Categorical readout logits
        assert outputs["logits_action"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_action_categories,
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
        assert outputs["logits_sub_type"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_sub_types,
        )
        assert outputs["logits_period"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TEST_CONFIG.num_periods,
        )

        # Auxiliary heads
        assert outputs["logits_next_scorer"].shape == (BATCH_SIZE, SEQ_LEN, 3)
        assert outputs["pred_score_delta"].shape == (BATCH_SIZE, SEQ_LEN, 1)

        # Hidden states
        assert outputs["hidden_states"].shape == (BATCH_SIZE, SEQ_LEN, d_model)

    def test_forward_backward_pass(self, sample_batch: dict[str, torch.Tensor]) -> None:
        """The model must be able to compute loss and backpropagate."""
        model = CausalNBATransformer(TEST_CONFIG)
        outputs = model(**sample_batch)

        # Cross-entropy on action readout
        logits = outputs["logits_action"]
        targets = torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN))
        ce_loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )

        # Cosine similarity on per-stream time prediction
        pred_time = outputs["pred_time"]
        target_time = model.time_encoding(sample_batch["game_clock"])
        cos_loss = (
            1.0
            - torch.nn.functional.cosine_similarity(
                pred_time.reshape(-1, TEST_CONFIG.d_time_dims),
                target_time.reshape(-1, TEST_CONFIG.d_time_dims),
                dim=-1,
            )
        ).mean()

        # Auxiliary head losses
        ns_logits = outputs["logits_next_scorer"]
        ns_targets = torch.randint(0, 3, (BATCH_SIZE, SEQ_LEN))
        ns_loss = torch.nn.functional.cross_entropy(
            ns_logits.reshape(-1, 3), ns_targets.reshape(-1)
        )

        sd_pred = outputs["pred_score_delta"].squeeze(-1)
        sd_targets = torch.randn(BATCH_SIZE, SEQ_LEN)
        sd_loss = torch.nn.functional.mse_loss(sd_pred, sd_targets)

        total_loss = ce_loss + cos_loss + ns_loss + sd_loss
        total_loss.backward()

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

        assert torch.allclose(out1["pred_time"], out2["pred_time"], atol=1e-6)
        assert torch.allclose(out1["logits_action"], out2["logits_action"], atol=1e-6)
        assert torch.allclose(
            out1["logits_next_scorer"], out2["logits_next_scorer"], atol=1e-6
        )

    def test_logits_are_finite(self, sample_batch: dict[str, torch.Tensor]) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        model.eval()
        with torch.no_grad():
            outputs = model(**sample_batch)
        for key, val in outputs.items():
            assert torch.isfinite(val).all(), f"{key} contains non-finite values"

    def test_slice_boundaries_cover_full_d_model(self) -> None:
        """All slices should cover the full d_model range without gaps."""
        model = CausalNBATransformer(TEST_CONFIG)
        slices = [
            model.slice_time,
            model.slice_score_diff,
            model.slice_points_total,
            model.slice_action,
            model.slice_player,
            model.slice_team,
            model.slice_sub_type,
            model.slice_period,
        ]
        # Check contiguous and covering
        assert slices[0][0] == 0
        for i in range(len(slices) - 1):
            assert slices[i][1] == slices[i + 1][0]
        assert slices[-1][1] == TEST_CONFIG.d_model

    def test_kwargs_absorbs_extra_inputs(
        self, sample_batch: dict[str, torch.Tensor]
    ) -> None:
        """Model should accept x_legacy/y_legacy via **kwargs without error."""
        model = CausalNBATransformer(TEST_CONFIG)
        extra_batch = {
            **sample_batch,
            "x_legacy": torch.randn(BATCH_SIZE, SEQ_LEN),
            "y_legacy": torch.randn(BATCH_SIZE, SEQ_LEN),
        }
        outputs = model(**extra_batch)
        assert "hidden_states" in outputs

    def test_no_pred_embedding_key(self, sample_batch: dict[str, torch.Tensor]) -> None:
        """Output should not contain old pred_embedding key."""
        model = CausalNBATransformer(TEST_CONFIG)
        outputs = model(**sample_batch)
        assert "pred_embedding" not in outputs

    def test_auxiliary_heads_receive_full_context(self) -> None:
        """Auxiliary heads should use full d_model, not a slice."""
        model = CausalNBATransformer(TEST_CONFIG)
        assert model.next_scorer_head.in_features == TEST_CONFIG.d_model
        assert model.score_delta_head.in_features == TEST_CONFIG.d_model

    def test_categorical_heads_receive_full_context(self) -> None:
        """Categorical readout heads should use full d_model, not a slice."""
        model = CausalNBATransformer(TEST_CONFIG)
        assert model.readout_action.in_features == TEST_CONFIG.d_model
        assert model.readout_player.in_features == TEST_CONFIG.d_model
        assert model.readout_team.in_features == TEST_CONFIG.d_model
        assert model.readout_sub_type.in_features == TEST_CONFIG.d_model
        assert model.readout_period.in_features == TEST_CONFIG.d_model


# =====================================================================
# Device Resolution
# =====================================================================


class TestDeviceResolution:
    def test_cpu_explicit(self) -> None:
        assert resolve_device("cpu") == torch.device("cpu")

    def test_auto_resolves(self) -> None:
        device = resolve_device("auto")
        assert device.type in ("mps", "cpu")
