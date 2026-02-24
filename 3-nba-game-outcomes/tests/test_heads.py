"""Tests for the value heads: win probability and player points PMF.

Covers output bounds, PMF normalization, CDF monotonicity, and
correct input/output shapes.
"""

from __future__ import annotations

import pathlib
import sys

import torch
import pytest

HEADS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(HEADS_DIR) not in sys.path:
    sys.path.insert(0, str(HEADS_DIR))

from heads import WinProbabilityHead, PlayerPointsPMFHead


D_MODEL = 64
BATCH_SIZE = 8
NUM_BINS = 100


@pytest.fixture
def random_hidden() -> torch.Tensor:
    """Random hidden states simulating Transformer output."""
    return torch.randn(BATCH_SIZE, D_MODEL)


@pytest.fixture
def win_head() -> WinProbabilityHead:
    return WinProbabilityHead(d_model=D_MODEL, hidden_dim=32)


@pytest.fixture
def points_head() -> PlayerPointsPMFHead:
    return PlayerPointsPMFHead(d_model=D_MODEL, hidden_dim=64, num_bins=NUM_BINS)


# =====================================================================
# Win Probability Head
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
# Player Points PMF Head
# =====================================================================


class TestPlayerPointsPMFHead:
    def test_output_shape(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        output = points_head(random_hidden)
        assert output.shape == (BATCH_SIZE, NUM_BINS)

    def test_pmf_sums_to_one(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """Each PMF vector must sum to 1.0 (within floating-point tolerance)."""
        pmf = points_head(random_hidden)
        sums = pmf.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(BATCH_SIZE), atol=1e-5), (
            f"PMF sums: {sums}"
        )

    def test_pmf_non_negative(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """All PMF values must be >= 0 (Softmax guarantees this)."""
        pmf = points_head(random_hidden)
        assert (pmf >= 0).all()

    def test_cdf_monotonically_increasing(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """CDF[k] = P(X <= k) must be monotonically non-decreasing."""
        pmf = points_head(random_hidden)
        cdf = points_head.cdf(pmf)

        # CDF differences should all be >= 0
        cdf_diff = cdf[:, 1:] - cdf[:, :-1]
        assert (cdf_diff >= -1e-6).all(), (
            f"CDF is not monotonically increasing: min diff = {cdf_diff.min()}"
        )

    def test_over_probability_monotonically_decreasing(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """P(X > k) must strictly decrease as k increases.

        This is the critical test from the spec: the Over probability
        must decrease monotonically with the threshold.
        """
        pmf = points_head(random_hidden)

        over_probs = []
        for threshold in range(NUM_BINS - 1):
            over_p = points_head.over_probability(pmf, threshold)
            over_probs.append(over_p)

        for k in range(len(over_probs) - 1):
            # P(X > k) >= P(X > k+1) for all k (non-strict due to zero bins)
            diff = over_probs[k] - over_probs[k + 1]
            assert (diff >= -1e-6).all(), (
                f"Over probability not decreasing at k={k}: "
                f"P(X>{k})={over_probs[k].mean():.4f} < P(X>{k + 1})={over_probs[k + 1].mean():.4f}"
            )

    def test_over_probability_at_zero(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """P(X > 0) should be close to 1 - P(X = 0) = 1 - pmf[0]."""
        pmf = points_head(random_hidden)
        over_0 = points_head.over_probability(pmf, 0)
        expected = 1.0 - pmf[:, 0]
        assert torch.allclose(over_0, expected, atol=1e-6)

    def test_over_probability_at_max_threshold(
        self, points_head: PlayerPointsPMFHead, random_hidden: torch.Tensor
    ) -> None:
        """P(X > 99) should be 0 since 99 is the last bin."""
        pmf = points_head(random_hidden)
        over_max = points_head.over_probability(pmf, NUM_BINS - 1)
        assert torch.allclose(over_max, torch.zeros(BATCH_SIZE), atol=1e-6)

    def test_accepts_d_model_input(self, points_head: PlayerPointsPMFHead) -> None:
        single = torch.randn(1, D_MODEL)
        output = points_head(single)
        assert output.shape == (1, NUM_BINS)
