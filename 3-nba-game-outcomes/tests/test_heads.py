"""Tests for the value heads: win probability and player points PMF.

Covers output bounds, PMF normalization, CDF monotonicity,
slice-aware head shapes, and backward pass correctness.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import pytest

HEADS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(HEADS_DIR) not in sys.path:
    sys.path.insert(0, str(HEADS_DIR))

from heads import WinProbabilityHead, SliceAwareWinProbabilityHead, PlayerPointsPMFHead


D_MODEL = 64
BATCH_SIZE = 8
SEQ_LEN = 20
NUM_BINS = 100

# Slice boundaries for a toy d_model=64 layout:
# score_diff: [16:32], points_total: [32:48]
SLICE_SCORE_DIFF = (16, 32)
SLICE_POINTS_TOTAL = (32, 48)


@pytest.fixture
def random_hidden() -> torch.Tensor:
    """Random hidden states simulating Transformer output (B, d_model)."""
    return torch.randn(BATCH_SIZE, D_MODEL)


@pytest.fixture
def random_hidden_seq() -> torch.Tensor:
    """Random hidden states simulating full sequence (B, T, d_model)."""
    return torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)


@pytest.fixture
def padding_mask() -> torch.Tensor:
    """Padding mask: last 5 positions are padded for each sequence."""
    mask = torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.bool)
    mask[:, -5:] = True
    return mask


@pytest.fixture
def win_head() -> WinProbabilityHead:
    return WinProbabilityHead(d_model=D_MODEL, hidden_dim=32)


@pytest.fixture
def slice_aware_win_head() -> SliceAwareWinProbabilityHead:
    return SliceAwareWinProbabilityHead(
        d_model=D_MODEL,
        slice_score_diff=SLICE_SCORE_DIFF,
        slice_points_total=SLICE_POINTS_TOTAL,
        hidden_dim=32,
        dropout=0.0,
    )


@pytest.fixture
def points_head() -> PlayerPointsPMFHead:
    return PlayerPointsPMFHead(d_model=D_MODEL, hidden_dim=64, num_bins=NUM_BINS)


# =====================================================================
# Win Probability Head (legacy)
# =====================================================================


class TestWinProbabilityHead:
    def test_output_shape(
        self, win_head: WinProbabilityHead, random_hidden: torch.Tensor
    ) -> None:
        output = win_head(random_hidden)
        assert output.shape == (BATCH_SIZE, 1)

    def test_output_bounded_zero_one(
        self, win_head: WinProbabilityHead, random_hidden: torch.Tensor
    ) -> None:
        """Win probability must be strictly in (0, 1) by Sigmoid."""
        output = win_head(random_hidden)
        assert (output > 0).all(), f"Found values <= 0: {output.min()}"
        assert (output < 1).all(), f"Found values >= 1: {output.max()}"

    def test_output_bounded_extreme_inputs(self, win_head: WinProbabilityHead) -> None:
        """Even extreme inputs should produce bounded outputs."""
        extreme_high = torch.ones(BATCH_SIZE, D_MODEL) * 1000.0
        extreme_low = torch.ones(BATCH_SIZE, D_MODEL) * -1000.0

        out_high = win_head(extreme_high)
        out_low = win_head(extreme_low)

        assert torch.isfinite(out_high).all()
        assert torch.isfinite(out_low).all()
        assert (out_high >= 0).all() and (out_high <= 1).all()
        assert (out_low >= 0).all() and (out_low <= 1).all()

    def test_accepts_d_model_input(self, win_head: WinProbabilityHead) -> None:
        single = torch.randn(1, D_MODEL)
        output = win_head(single)
        assert output.shape == (1, 1)


# =====================================================================
# Slice-Aware Win Probability Head
# =====================================================================


class TestSliceAwareWinProbabilityHead:
    def test_output_shape(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
        random_hidden_seq: torch.Tensor,
    ) -> None:
        output = slice_aware_win_head(random_hidden_seq)
        assert output.shape == (BATCH_SIZE, 1)

    def test_output_bounded_zero_one(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
        random_hidden_seq: torch.Tensor,
    ) -> None:
        output = slice_aware_win_head(random_hidden_seq)
        assert (output > 0).all(), f"Found values <= 0: {output.min()}"
        assert (output < 1).all(), f"Found values >= 1: {output.max()}"

    def test_with_padding_mask(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
        random_hidden_seq: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> None:
        """Should handle padding masks without errors."""
        output = slice_aware_win_head(random_hidden_seq, padding_mask=padding_mask)
        assert output.shape == (BATCH_SIZE, 1)
        assert (output > 0).all() and (output < 1).all()

    def test_padding_mask_affects_output(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
        random_hidden_seq: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> None:
        """Different padding masks should produce different outputs."""
        slice_aware_win_head.eval()
        with torch.no_grad():
            out_no_mask = slice_aware_win_head(random_hidden_seq)
            out_with_mask = slice_aware_win_head(
                random_hidden_seq, padding_mask=padding_mask
            )
        # With padding, attention distribution changes, so outputs should differ
        assert not torch.allclose(out_no_mask, out_with_mask, atol=1e-6)

    def test_backward_pass(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
        random_hidden_seq: torch.Tensor,
    ) -> None:
        """Gradients should flow through the slice-aware head."""
        output = slice_aware_win_head(random_hidden_seq)
        loss = output.sum()
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in slice_aware_win_head.parameters()
        )
        assert has_grad, "No gradients computed during backward pass"

    def test_single_sequence(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
    ) -> None:
        """Should work with batch size = 1."""
        single = torch.randn(1, SEQ_LEN, D_MODEL)
        output = slice_aware_win_head(single)
        assert output.shape == (1, 1)

    def test_output_finite_with_extreme_input(
        self,
        slice_aware_win_head: SliceAwareWinProbabilityHead,
    ) -> None:
        """Should handle extreme inputs without NaN/Inf."""
        extreme = torch.ones(BATCH_SIZE, SEQ_LEN, D_MODEL) * 1000.0
        output = slice_aware_win_head(extreme)
        assert torch.isfinite(output).all()
        assert (output >= 0).all() and (output <= 1).all()


# =====================================================================
# Player Points PMF Head
# =====================================================================


class TestPlayerPointsPMFHead:
    def test_output_shape(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """forward() returns raw logits, not softmax."""
        output = points_head(random_hidden)
        assert output.shape == (BATCH_SIZE, NUM_BINS)

    def test_predict_returns_pmf(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """predict() should return valid PMF (sums to 1, non-negative)."""
        pmf = points_head.predict(random_hidden)
        sums = pmf.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(BATCH_SIZE), atol=1e-5), (
            f"PMF sums: {sums}"
        )
        assert (pmf >= 0).all()

    def test_forward_is_raw_logits(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """forward() should return raw logits (can be negative)."""
        logits = points_head(random_hidden)
        # Logits can be negative — they're NOT softmaxed
        assert logits.min() < 0 or logits.max() > 1, (
            "Logits look like softmax output — forward() should return raw logits"
        )

    def test_cdf_monotonically_increasing(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """CDF[k] = P(X <= k) must be monotonically non-decreasing."""
        pmf = points_head.predict(random_hidden)
        cdf = points_head.cdf(pmf)

        cdf_diff = cdf[:, 1:] - cdf[:, :-1]
        assert (cdf_diff >= -1e-6).all(), (
            f"CDF is not monotonically increasing: min diff = {cdf_diff.min()}"
        )

    def test_over_probability_monotonically_decreasing(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """P(X > k) must strictly decrease as k increases."""
        pmf = points_head.predict(random_hidden)

        over_probs = []
        for threshold in range(NUM_BINS - 1):
            over_p = points_head.over_probability(pmf, threshold)
            over_probs.append(over_p)

        for k in range(len(over_probs) - 1):
            diff = over_probs[k] - over_probs[k + 1]
            assert (diff >= -1e-6).all(), (
                f"Over probability not decreasing at k={k}: "
                f"P(X>{k})={over_probs[k].mean():.4f} < P(X>{k + 1})={over_probs[k + 1].mean():.4f}"
            )

    def test_over_probability_at_zero(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """P(X > 0) should be close to 1 - P(X = 0) = 1 - pmf[0]."""
        pmf = points_head.predict(random_hidden)
        over_0 = points_head.over_probability(pmf, 0)
        expected = 1.0 - pmf[:, 0]
        assert torch.allclose(over_0, expected, atol=1e-6)

    def test_over_probability_at_max_threshold(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """P(X > 99) should be 0 since 99 is the last bin."""
        pmf = points_head.predict(random_hidden)
        over_max = points_head.over_probability(pmf, NUM_BINS - 1)
        assert torch.allclose(over_max, torch.zeros(BATCH_SIZE), atol=1e-6)

    def test_cross_entropy_on_raw_logits(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """F.cross_entropy should work directly on forward() output."""
        logits = points_head(random_hidden)
        targets = torch.randint(0, NUM_BINS, (BATCH_SIZE,))
        loss = torch.nn.functional.cross_entropy(logits, targets)
        assert torch.isfinite(loss)
        loss.backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in points_head.parameters()
        )
        assert has_grad

    def test_accepts_d_model_input(self, points_head: PlayerPointsPMFHead) -> None:
        single = torch.randn(1, D_MODEL)
        output = points_head(single)
        assert output.shape == (1, NUM_BINS)
