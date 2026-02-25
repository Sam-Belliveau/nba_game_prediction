"""Visualize win probability trajectory for a historical NBA game.

Usage:
    python plot_game.py --game-id 0022400123
    python plot_game.py --game-id 0022400123 --output trajectory.png
    python plot_game.py --game-id 0022400123 --base-checkpoint path/to.pt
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

# Insert in reverse priority order (last insert = first in sys.path)
for module_dir in (ETL_DIR, HEADS_DIR, TRANSFORMER_DIR):
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from inference import InferencePipeline
from dataset import build_player_vocab, build_team_vocab

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _load_game_inputs(
    db_path: pathlib.Path,
    game_id: str,
    player_vocab: dict[int, int],
    team_vocab: dict[int, int],
) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a full game sequence from SQLite and return model-ready tensors.

    Returns:
        (inputs, metadata)
        inputs: dict with all model input keys, each (1, T)
        metadata: dict with team names and final scores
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

    # Events — fetch all 10 input fields
    rows = conn.execute(
        """
        SELECT game_clock_seconds, action_category, player1_id,
               score_differential, period, sub_type_category, team_id,
               x_legacy, y_legacy, points_total
        FROM events WHERE game_id = ? ORDER BY event_number
        """,
        (game_id,),
    ).fetchall()
    conn.close()

    if not rows:
        raise ValueError(f"No events found for game {game_id}")

    # Build tensor lists with vocab mapping
    game_clock = [r[0] for r in rows]
    action_ids = [r[1] for r in rows]
    player_ids = [player_vocab.get(r[2], 0) for r in rows]
    score_diff = [float(r[3]) for r in rows]
    period_ids = [r[4] for r in rows]
    sub_type_ids = [r[5] for r in rows]
    team_ids_mapped = [team_vocab.get(r[6], 0) for r in rows]
    x_legacy = [float(r[7]) for r in rows]
    y_legacy = [float(r[8]) for r in rows]
    points_total = [float(r[9]) for r in rows]

    inputs = {
        "game_clock": torch.tensor(game_clock, dtype=torch.float32).unsqueeze(0),
        "action_ids": torch.tensor(action_ids, dtype=torch.long).unsqueeze(0),
        "player_ids": torch.tensor(player_ids, dtype=torch.long).unsqueeze(0),
        "score_diff": torch.tensor(score_diff, dtype=torch.float32).unsqueeze(0),
        "period_ids": torch.tensor(period_ids, dtype=torch.long).unsqueeze(0),
        "sub_type_ids": torch.tensor(sub_type_ids, dtype=torch.long).unsqueeze(0),
        "team_ids": torch.tensor(team_ids_mapped, dtype=torch.long).unsqueeze(0),
        "x_legacy": torch.tensor(x_legacy, dtype=torch.float32).unsqueeze(0),
        "y_legacy": torch.tensor(y_legacy, dtype=torch.float32).unsqueeze(0),
        "points_total": torch.tensor(points_total, dtype=torch.float32).unsqueeze(0),
    }

    return inputs, metadata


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
    score_diffs: list[float],
    metadata: dict,
    game_id: str,
    output_path: pathlib.Path | None = None,
) -> None:
    """Generate a professional win probability + score differential chart."""
    plt.style.use("dark_background")

    home = metadata.get("home_team", "HOME")
    away = metadata.get("away_team", "AWAY")
    home_score = metadata.get("home_score", "")
    away_score = metadata.get("away_score", "")
    max_time = max(times) if times else 2880

    # Quarter tick setup (shared by both axes)
    quarter_ticks = [0, 720, 1440, 2160, 2880]
    quarter_labels = ["Q1\n12:00", "Q2\n12:00", "Q3\n12:00", "Q4\n12:00", "Final"]
    if max_time > 2880:
        num_ots = int((max_time - 2880) / 300) + 1
        for ot in range(1, num_ots + 1):
            quarter_ticks.append(2880 + ot * 300)
            quarter_labels.append(f"OT{ot}\nEnd")

    fig, (ax_win, ax_diff) = plt.subplots(
        2, 1, figsize=(14, 9), height_ratios=[2, 1], sharex=True
    )
    fig.suptitle(
        f"{home} vs {away}  •  Final: {home} {home_score} – {away} {away_score}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ---- Top: Win Probability ----
    ax_win.fill_between(
        times,
        probabilities,
        0.5,
        where=[p >= 0.5 for p in probabilities],
        alpha=0.3,
        color="#4CAF50",
        interpolate=True,
    )
    ax_win.fill_between(
        times,
        probabilities,
        0.5,
        where=[p < 0.5 for p in probabilities],
        alpha=0.3,
        color="#F44336",
        interpolate=True,
    )
    ax_win.plot(times, probabilities, color="#FFFFFF", linewidth=1.5, alpha=0.9)
    ax_win.axhline(y=0.5, color="#666666", linewidth=0.8, linestyle="--", alpha=0.6)

    for q_time in [720, 1440, 2160]:
        ax_win.axvline(
            x=q_time, color="#444444", linewidth=0.5, linestyle=":", alpha=0.5
        )
    ax_win.axvline(x=1440, color="#888888", linewidth=1.0, linestyle="--", alpha=0.4)
    ax_win.text(
        1440,
        0.97,
        "HALF",
        ha="center",
        va="top",
        fontsize=8,
        color="#888888",
        alpha=0.6,
    )

    ax_win.set_ylabel(f"P({home} Win)", fontsize=11)
    ax_win.set_ylim(-0.02, 1.02)
    ax_win.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
    ax_win.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_win.grid(axis="y", alpha=0.15)
    ax_win.set_title("Win Probability", fontsize=11, loc="left", pad=4)

    ax_win.text(
        max_time * 1.01,
        0.85,
        home,
        fontsize=10,
        color="#4CAF50",
        fontweight="bold",
        va="center",
    )
    ax_win.text(
        max_time * 1.01,
        0.15,
        away,
        fontsize=10,
        color="#F44336",
        fontweight="bold",
        va="center",
    )

    # ---- Bottom: Score Differential ----
    ax_diff.fill_between(
        times,
        score_diffs,
        0,
        where=[d >= 0 for d in score_diffs],
        alpha=0.3,
        color="#4CAF50",
        interpolate=True,
    )
    ax_diff.fill_between(
        times,
        score_diffs,
        0,
        where=[d < 0 for d in score_diffs],
        alpha=0.3,
        color="#F44336",
        interpolate=True,
    )
    ax_diff.plot(times, score_diffs, color="#FFFFFF", linewidth=1.2, alpha=0.9)
    ax_diff.axhline(y=0, color="#666666", linewidth=0.8, linestyle="--", alpha=0.6)

    for q_time in [720, 1440, 2160]:
        ax_diff.axvline(
            x=q_time, color="#444444", linewidth=0.5, linestyle=":", alpha=0.5
        )
    ax_diff.axvline(x=1440, color="#888888", linewidth=1.0, linestyle="--", alpha=0.4)

    ax_diff.set_ylabel("Score Diff (Home − Away)", fontsize=11)
    ax_diff.set_xlabel("Game Time", fontsize=11)
    ax_diff.grid(axis="y", alpha=0.15)
    ax_diff.set_title("Score Differential", fontsize=11, loc="left", pad=4)

    # Symmetric y-axis around 0
    max_abs = max(abs(d) for d in score_diffs) if score_diffs else 10
    margin = max(max_abs * 1.15, 5)
    ax_diff.set_ylim(-margin, margin)

    ax_diff.set_xticks(quarter_ticks)
    ax_diff.set_xticklabels(quarter_labels, fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.96])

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
    parser.add_argument(
        "--base-checkpoint",
        type=str,
        default=None,
        help="Base model checkpoint (auto-discovers latest if omitted)",
    )
    parser.add_argument(
        "--heads-checkpoint",
        type=str,
        default=None,
        help="Value heads checkpoint (auto-discovers if omitted)",
    )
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

    # Build vocabularies (same mapping the model was trained with)
    player_vocab = build_player_vocab(db_path)
    team_vocab = build_team_vocab(db_path)

    # Load game data with all required fields
    inputs, metadata = _load_game_inputs(
        db_path, args.game_id, player_vocab, team_vocab
    )
    logger.info(
        "Loaded game %s: %s vs %s (%d events)",
        args.game_id,
        metadata["home_team"],
        metadata["away_team"],
        inputs["game_clock"].size(1),
    )

    # Load inference pipeline (auto-discovers checkpoints if not specified)
    pipeline = InferencePipeline(
        base_checkpoint_path=args.base_checkpoint,
        heads_checkpoint_path=args.heads_checkpoint,
        device_str=args.device,
    )

    # Compute trajectory
    times, probs = pipeline.predict_win_trajectory(inputs)

    # Extract score differential from inputs (aligned to same time axis)
    score_diffs = inputs["score_diff"].squeeze(0).tolist()

    # Plot
    output_path = pathlib.Path(args.output) if args.output else None
    plot_win_trajectory(times, probs, score_diffs, metadata, args.game_id, output_path)


if __name__ == "__main__":
    main()
