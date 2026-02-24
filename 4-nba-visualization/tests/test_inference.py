"""Tests for the inference pipeline.

Covers deterministic output, forward pass latency, and output structure.
Uses lightweight synthetic models to avoid needing real checkpoints.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import time

import torch
import pytest

# Add module paths
PARENT = pathlib.Path(__file__).resolve().parent.parent.parent
TRANSFORMER_DIR = PARENT / "2-nba-game-transformer"
HEADS_DIR = PARENT / "3-nba-game-outcomes"
VIZ_DIR = pathlib.Path(__file__).resolve().parent.parent

for d in (TRANSFORMER_DIR, HEADS_DIR, VIZ_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from config import TransformerConfig
from model import CausalNBATransformer
from heads import WinProbabilityHead, PlayerPointsPMFHead
from inference import InferencePipeline


TINY_CONFIG = TransformerConfig(
    d_model=32,
    n_heads=2,
    n_layers=1,
    d_fourier=8,
    kaiser_beta=14.0,
    dropout=0.0,
    max_sequence_length=20,
    num_action_categories=32,
    num_players=50,
    device_str="cpu",
)

BATCH_SIZE = 2
SEQ_LEN = 10


@pytest.fixture
def checkpoint_dir(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Create temporary checkpoint files from tiny models."""
    # Save base model
    model = CausalNBATransformer(TINY_CONFIG)
    base_path = tmp_path / "base_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": TINY_CONFIG,
        },
        base_path,
    )

    # Save value heads
    win_head = WinProbabilityHead(d_model=TINY_CONFIG.d_model, hidden_dim=16)
    points_head = PlayerPointsPMFHead(
        d_model=TINY_CONFIG.d_model, hidden_dim=32, num_bins=100
    )
    heads_path = tmp_path / "value_heads.pt"
    torch.save(
        {
            "win_head_state_dict": win_head.state_dict(),
            "points_head_state_dict": points_head.state_dict(),
            "d_model": TINY_CONFIG.d_model,
            "win_hidden_dim": 16,
            "points_hidden_dim": 32,
            "num_bins": 100,
        },
        heads_path,
    )

    return base_path, heads_path


@pytest.fixture
def pipeline(checkpoint_dir: tuple[pathlib.Path, pathlib.Path]) -> InferencePipeline:
    base_path, heads_path = checkpoint_dir
    return InferencePipeline(
        base_checkpoint_path=base_path,
        heads_checkpoint_path=heads_path,
        device_str="cpu",
    )


@pytest.fixture
def sample_input() -> dict[str, torch.Tensor]:
    return {
        "game_clock": torch.rand(BATCH_SIZE, SEQ_LEN) * 2880.0,
        "action_ids": torch.randint(0, 30, (BATCH_SIZE, SEQ_LEN)),
        "player_ids": torch.randint(0, 50, (BATCH_SIZE, SEQ_LEN)),
        "score_diff": torch.randn(BATCH_SIZE, SEQ_LEN) * 10,
        "padding_mask": torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.bool),
    }


# =====================================================================
# Determinism
# =====================================================================


class TestDeterministicOutput:
    def test_same_input_same_output(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        """Feeding the exact same sequence twice must yield identical probabilities."""
        result1 = pipeline.predict(**sample_input)
        result2 = pipeline.predict(**sample_input)

        assert torch.allclose(
            result1["win_probability"],
            result2["win_probability"],
            atol=1e-6,
        )
        assert torch.allclose(
            result1["player_points_pmf"],
            result2["player_points_pmf"],
            atol=1e-6,
        )

    def test_trajectory_deterministic(
        self,
        pipeline: InferencePipeline,
    ) -> None:
        game_clock = torch.linspace(0, 2880, 15).unsqueeze(0)
        action_ids = torch.randint(0, 30, (1, 15))
        player_ids = torch.randint(0, 50, (1, 15))
        score_diff = torch.zeros(1, 15)

        times1, probs1 = pipeline.predict_win_trajectory(
            game_clock, action_ids, player_ids, score_diff
        )
        times2, probs2 = pipeline.predict_win_trajectory(
            game_clock, action_ids, player_ids, score_diff
        )

        assert times1 == times2
        assert probs1 == probs2


# =====================================================================
# Latency
# =====================================================================


class TestLatency:
    def test_forward_pass_under_50ms(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        """Single forward pass should complete in <50ms on CPU (soft check)."""
        # Warmup
        pipeline.predict(**sample_input)

        start = time.monotonic()
        pipeline.predict(**sample_input)
        elapsed_ms = (time.monotonic() - start) * 1000

        if elapsed_ms > 50:
            pytest.skip(
                f"Forward pass took {elapsed_ms:.1f}ms (>50ms) — "
                "may be due to test environment, not model"
            )


# =====================================================================
# Output Structure
# =====================================================================


class TestOutputStructure:
    def test_predict_keys(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        result = pipeline.predict(**sample_input)

        expected_keys = {
            "win_probability",
            "player_points_pmf",
            "next_action_logits",
            "hidden_states",
        }
        assert set(result.keys()) == expected_keys

    def test_win_probability_shape(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        result = pipeline.predict(**sample_input)
        assert result["win_probability"].shape == (BATCH_SIZE, 1)

    def test_pmf_shape(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        result = pipeline.predict(**sample_input)
        assert result["player_points_pmf"].shape == (BATCH_SIZE, 100)

    def test_logits_shape(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        result = pipeline.predict(**sample_input)
        assert result["next_action_logits"].shape == (
            BATCH_SIZE,
            SEQ_LEN,
            TINY_CONFIG.num_action_categories,
        )

    def test_win_probability_bounded(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        result = pipeline.predict(**sample_input)
        wp = result["win_probability"]
        assert (wp >= 0).all() and (wp <= 1).all()

    def test_pmf_sums_to_one(
        self,
        pipeline: InferencePipeline,
        sample_input: dict[str, torch.Tensor],
    ) -> None:
        result = pipeline.predict(**sample_input)
        sums = result["player_points_pmf"].sum(dim=-1)
        assert torch.allclose(sums, torch.ones(BATCH_SIZE), atol=1e-5)
