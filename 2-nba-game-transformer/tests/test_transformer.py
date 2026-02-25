"""Tests for the refactored Causal NBA Transformer (concatenated tokens).

Covers:
  - SinusoidalEncoding shape and properties
  - Embedding shapes (including right-sized PeriodEmbedding)
  - Concatenated token formation
  - Causal mask correctness
  - Full model forward + backward pass with new architecture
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
from embeddings import (
    ActionEmbedding,
    PeriodEmbedding,
    PlayerEmbedding,
    SubTypeEmbedding,
    TeamEmbedding,
)
from model import CausalNBATransformer


# Use CPU for deterministic, fast testing
TEST_DEVICE = torch.device("cpu")

TEST_CONFIG = TransformerConfig(
    d_time_dims=32,
    d_score_diff_dims=16,
    d_points_total_dims=16,
    d_action_dims=16,
    d_player_dims=32,
    d_team_dims=16,
    d_sub_type_dims=8,
    d_period_dims=8,
    # d_model inferred = 32+16+16+16+32+16+8+8 = 144
    n_heads=8,  # 144 / 8 = 18 per head ✓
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
        "x_legacy": torch.randn(BATCH_SIZE, SEQ_LEN) * 100,
        "y_legacy": torch.randn(BATCH_SIZE, SEQ_LEN) * 100,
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
    def test_action_embedding_shape(self) -> None:
        emb = ActionEmbedding(num_categories=32, d_model=64)
        ids = torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_player_embedding_shape(self) -> None:
        emb = PlayerEmbedding(num_players=101, d_model=64)
        ids = torch.randint(0, 101, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_player_embedding_uses_direct_index(self) -> None:
        emb = PlayerEmbedding(num_players=101, d_model=64)
        sentinel = emb(torch.zeros(1, 1, dtype=torch.long))
        assert torch.allclose(sentinel, torch.zeros(1, 1, 64))

    def test_sub_type_embedding_shape(self) -> None:
        emb = SubTypeEmbedding(num_sub_types=66, d_model=64)
        ids = torch.randint(0, 64, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_team_embedding_shape(self) -> None:
        emb = TeamEmbedding(num_teams=40, d_model=64)
        ids = torch.randint(0, 40, (BATCH_SIZE, SEQ_LEN))
        out = emb(ids)
        assert out.shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_team_embedding_sentinel_is_zero(self) -> None:
        emb = TeamEmbedding(num_teams=40, d_model=64)
        sentinel = emb(torch.zeros(1, 1, dtype=torch.long))
        assert torch.allclose(sentinel, torch.zeros(1, 1, 64))

    def test_period_embedding_shape(self) -> None:
        emb = PeriodEmbedding(num_periods=8, d_model=64, d_embed=16)
        ids = torch.randint(1, 5, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)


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

        # Predicted embedding (same shape as input token)
        assert outputs["pred_embedding"].shape == (BATCH_SIZE, SEQ_LEN, d_model)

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

        # Cosine similarity on time slice of pred_embedding
        pred_time = outputs["pred_embedding"][..., : TEST_CONFIG.d_time_dims]
        target_time = model.time_encoding(sample_batch["game_clock"])
        cos_loss = (
            1.0
            - torch.nn.functional.cosine_similarity(
                pred_time.reshape(-1, TEST_CONFIG.d_time_dims),
                target_time.reshape(-1, TEST_CONFIG.d_time_dims),
                dim=-1,
            )
        ).mean()

        total_loss = ce_loss + cos_loss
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

        assert torch.allclose(out1["pred_embedding"], out2["pred_embedding"], atol=1e-6)
        assert torch.allclose(out1["logits_action"], out2["logits_action"], atol=1e-6)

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


# =====================================================================
# Device Resolution
# =====================================================================


class TestDeviceResolution:
    def test_cpu_explicit(self) -> None:
        assert resolve_device("cpu") == torch.device("cpu")

    def test_auto_resolves(self) -> None:
        device = resolve_device("auto")
        assert device.type in ("mps", "cpu")
