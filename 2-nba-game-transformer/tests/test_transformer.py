"""Tests for the Continuous-Time NBA Transformer.

Covers tensor shape invariants, Kaiser-windowed Fourier features,
token fusion, causal mask correctness, and forward+backward pass.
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
from fourier_features import KaiserFourierEmbedding
from embeddings import ActionEmbedding, PlayerEmbedding, ScoreDifferentialProjection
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
    device_str="cpu",
)

BATCH_SIZE = 2
SEQ_LEN = 10


@pytest.fixture
def sample_batch() -> dict[str, torch.Tensor]:
    """Create a small synthetic batch for testing."""
    return {
        "game_clock": torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0,
        "action_ids": torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN)),
        "player_ids": torch.randint(0, 100, (BATCH_SIZE, SEQ_LEN)),
        "score_diff": torch.randn(BATCH_SIZE, SEQ_LEN) * 10,
        "padding_mask": torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.bool),
    }


# =====================================================================
# Fourier Features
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
# Embeddings
# =====================================================================


class TestEmbeddings:
    def test_action_embedding_shape(self) -> None:
        emb = ActionEmbedding(num_categories=32, d_model=64)
        ids = torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_player_embedding_shape(self) -> None:
        emb = PlayerEmbedding(num_players=100, d_model=64)
        ids = torch.randint(0, 100, (BATCH_SIZE, SEQ_LEN))
        assert emb(ids).shape == (BATCH_SIZE, SEQ_LEN, 64)

    def test_score_projection_shape(self) -> None:
        proj = ScoreDifferentialProjection(d_model=64)
        scores = torch.randn(BATCH_SIZE, SEQ_LEN)
        assert proj(scores).shape == (BATCH_SIZE, SEQ_LEN, 64)


# =====================================================================
# Token Fusion
# =====================================================================


class TestTokenFusion:
    def test_output_shape(self) -> None:
        fusion = TokenFusion(d_fourier=16, d_model=64, dropout=0.0)
        fourier = torch.randn(BATCH_SIZE, SEQ_LEN, 16)
        action = torch.randn(BATCH_SIZE, SEQ_LEN, 64)
        player = torch.randn(BATCH_SIZE, SEQ_LEN, 64)
        score = torch.randn(BATCH_SIZE, SEQ_LEN, 64)
        output = fusion(fourier, action, player, score)
        assert output.shape == (BATCH_SIZE, SEQ_LEN, 64)


# =====================================================================
# Causal Mask
# =====================================================================


class TestCausalMask:
    def test_mask_blocks_future_tokens(self) -> None:
        """The causal mask must be -inf (or large negative) above the diagonal.

        This ensures position i cannot attend to positions > i.
        """
        model = CausalNBATransformer(TEST_CONFIG)
        mask = model._generate_causal_mask(5, device=TEST_DEVICE)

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
        mask = model._generate_causal_mask(5, device=TEST_DEVICE)

        for i in range(5):
            for j in range(i + 1):
                assert mask[i, j] == 0.0, (
                    f"Past/present mask[{i},{j}] = {mask[i, j]} should be 0"
                )


# =====================================================================
# Full Model Forward + Backward
# =====================================================================


class TestCausalNBATransformer:
    def test_output_shapes(self, sample_batch: dict[str, torch.Tensor]) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        logits, hidden = model(**sample_batch)

        assert logits.shape == (BATCH_SIZE, SEQ_LEN, TEST_CONFIG.num_action_categories)
        assert hidden.shape == (BATCH_SIZE, SEQ_LEN, TEST_CONFIG.d_model)

    def test_forward_backward_pass(self, sample_batch: dict[str, torch.Tensor]) -> None:
        """The model must be able to compute loss and backpropagate."""
        model = CausalNBATransformer(TEST_CONFIG)
        logits, _ = model(**sample_batch)

        targets = torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN))
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        )
        loss.backward()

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
            logits1, _ = model(**sample_batch)
            logits2, _ = model(**sample_batch)

        assert torch.allclose(logits1, logits2, atol=1e-6)

    def test_logits_are_finite(self, sample_batch: dict[str, torch.Tensor]) -> None:
        model = CausalNBATransformer(TEST_CONFIG)
        model.eval()
        with torch.no_grad():
            logits, _ = model(**sample_batch)
        assert torch.isfinite(logits).all()


# =====================================================================
# Device Resolution
# =====================================================================


class TestDeviceResolution:
    def test_cpu_explicit(self) -> None:
        assert resolve_device("cpu") == torch.device("cpu")

    def test_auto_resolves(self) -> None:
        device = resolve_device("auto")
        assert device.type in ("mps", "cpu")
