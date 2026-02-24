"""Visualize win probability trajectory for a historical NBA game.

Usage:
    python plot_game.py --game-id 0022400123 \\
        --base-checkpoint ../checkpoints/base_model_final.pt \\
        --heads-checkpoint ../checkpoints/value_heads.pt
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sqlite3
import sys

import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

PARENT_DIR = pathlib.Path(__file__).resolve().parent.parent
TRANSFORMER_DIR = PARENT_DIR / "2-nba-game-transformer"
HEADS_DIR = PARENT_DIR / "3-nba-game-outcomes"
ETL_DIR = PARENT_DIR / "1-nba-data-finding"

for module_dir in (TRANSFORMER_DIR, HEADS_DIR, ETL_DIR):
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from inference import InferencePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _load_game_sequence(
    db_path: pathlib.Path,
    game_id: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Load a full game sequence from the SQLite cache as tensors.

    Returns:
        (game_clock, action_ids, player_ids, score_diff) — each (1, T)
        metadata — dict with team names and scores
    """
    conn = sqlite3.connect(str(db_path))

    # Game metadata
    meta_row = conn.execute(
        "SELECT home_team_abbr, away_team_abbr, home_score_final, away_score_final "
        "FROM games WHERE game_id = ?",
        (game_id,),
    ).fetchone()

    if meta_row is None:
        conn.close()
        raise ValueError(f"Game {game_id} not found in cache at {db_path}")

    metadata = {
        "home_team": meta_row[0],
        "away_team": meta_row[1],
        "home_score": meta_row[2],
        "away_score": meta_row[3],
    }

    # Events
    rows = conn.execute(
        """
        SELECT game_clock_seconds, action_category, player1_id, score_differential
        FROM events WHERE game_id = ? ORDER BY event_number
        """,
        (game_id,),
    ).fetchall()
    conn.close()

    if not rows:
        raise ValueError(f"No events found for game {game_id}")

    game_clock = torch.tensor([r[0] for r in rows], dtype=torch.float32).unsqueeze(0)
    action_ids = torch.tensor([r[1] for r in rows], dtype=torch.long).unsqueeze(0)
    player_ids = torch.tensor([r[2] for r in rows], dtype=torch.long).unsqueeze(0)
    score_diff = torch.tensor(
        [float(r[3]) for r in rows], dtype=torch.float32
    ).unsqueeze(0)

    return game_clock, action_ids, player_ids, score_diff, metadata


def _format_game_time(seconds: float) -> str:
    """Convert cumulative seconds to 'Q1 12:00' style label."""
    if seconds <= 2880:
        quarter = min(int(seconds // 720) + 1, 4)
        elapsed_in_quarter = seconds - (quarter - 1) * 720
        remaining = 720 - elapsed_in_quarter
        minutes = int(remaining // 60)
        secs = int(remaining % 60)
        return f"Q{quarter} {minutes}:{secs:02d}"
    else:
        ot_seconds = seconds - 2880
        ot_period = int(ot_seconds // 300) + 1
        elapsed_in_ot = ot_seconds - (ot_period - 1) * 300
        remaining = 300 - elapsed_in_ot
        minutes = int(remaining // 60)
        secs = int(remaining % 60)
        return f"OT{ot_period} {minutes}:{secs:02d}"


def plot_win_trajectory(
    times: list[float],
    probabilities: list[float],
    metadata: dict,
    game_id: str,
    output_path: pathlib.Path | None = None,
) -> None:
    """Generate a professional win probability trajectory chart."""
    plt.style.use("dark_background")

    fig, ax = plt.subplots(figsize=(14, 6))

    # Fill areas above/below 50%
    ax.fill_between(
        times,
        probabilities,
        0.5,
        where=[p >= 0.5 for p in probabilities],
        alpha=0.3,
        color="#4CAF50",
        interpolate=True,
    )
    ax.fill_between(
        times,
        probabilities,
        0.5,
        where=[p < 0.5 for p in probabilities],
        alpha=0.3,
        color="#F44336",
        interpolate=True,
    )

    # Main line
    ax.plot(times, probabilities, color="#FFFFFF", linewidth=1.5, alpha=0.9)

    # 50% reference line
    ax.axhline(y=0.5, color="#666666", linewidth=0.8, linestyle="--", alpha=0.6)

    # Quarter markers
    for q_time in [720, 1440, 2160]:
        ax.axvline(x=q_time, color="#444444", linewidth=0.5, linestyle=":", alpha=0.5)

    # Halftime marker
    ax.axvline(x=1440, color="#888888", linewidth=1.0, linestyle="--", alpha=0.4)
    ax.text(
        1440,
        0.97,
        "HALF",
        ha="center",
        va="top",
        fontsize=8,
        color="#888888",
        alpha=0.6,
    )

    # Labels
    home = metadata.get("home_team", "HOME")
    away = metadata.get("away_team", "AWAY")
    home_score = metadata.get("home_score", "")
    away_score = metadata.get("away_score", "")

    ax.set_title(
        f"Win Probability: {home} vs {away}  •  Final: {home} {home_score} – {away} {away_score}",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlabel("Game Time", fontsize=11)
    ax.set_ylabel(f"P({home} Win)", fontsize=11)
    ax.set_ylim(-0.02, 1.02)

    # Custom x-axis ticks at quarter boundaries
    quarter_ticks = [0, 720, 1440, 2160, 2880]
    quarter_labels = ["Q1\n12:00", "Q2\n12:00", "Q3\n12:00", "Q4\n12:00", "Final"]
    max_time = max(times) if times else 2880
    if max_time > 2880:
        num_ots = int((max_time - 2880) / 300) + 1
        for ot in range(1, num_ots + 1):
            quarter_ticks.append(2880 + ot * 300)
            quarter_labels.append(f"OT{ot}\nEnd")

    ax.set_xticks(quarter_ticks)
    ax.set_xticklabels(quarter_labels, fontsize=9)

    # Y-axis formatting
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

    # Grid
    ax.grid(axis="y", alpha=0.15)

    # Team name labels on y-axis
    ax.text(
        max_time * 1.01,
        0.85,
        home,
        fontsize=10,
        color="#4CAF50",
        fontweight="bold",
        va="center",
    )
    ax.text(
        max_time * 1.01,
        0.15,
        away,
        fontsize=10,
        color="#F44336",
        fontweight="bold",
        va="center",
    )

    fig.tight_layout()

    if output_path:
        fig.savefig(
            output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
        logger.info("Saved plot to %s", output_path)
    else:
        plt.show()

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot win probability trajectory for a historical NBA game"
    )
    parser.add_argument("--game-id", type=str, required=True)
    parser.add_argument("--base-checkpoint", type=str, required=True)
    parser.add_argument("--heads-checkpoint", type=str, required=True)
    parser.add_argument("--db-path", type=str, default="data/nba_cache.db")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save plot to file instead of displaying",
    )
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    db_path = PARENT_DIR / args.db_path

    # Load game data
    game_clock, action_ids, player_ids, score_diff, metadata = _load_game_sequence(
        db_path, args.game_id
    )
    logger.info(
        "Loaded game %s: %s vs %s (%d events)",
        args.game_id,
        metadata["home_team"],
        metadata["away_team"],
        game_clock.size(1),
    )

    # Load inference pipeline
    pipeline = InferencePipeline(
        base_checkpoint_path=pathlib.Path(args.base_checkpoint),
        heads_checkpoint_path=pathlib.Path(args.heads_checkpoint),
        device_str=args.device,
    )

    # Compute trajectory
    times, probs = pipeline.predict_win_trajectory(
        game_clock, action_ids, player_ids, score_diff
    )

    # Plot
    output_path = pathlib.Path(args.output) if args.output else None
    plot_win_trajectory(times, probs, metadata, args.game_id, output_path)


if __name__ == "__main__":
    main()
