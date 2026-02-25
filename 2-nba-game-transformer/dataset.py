"""PyTorch Dataset for loading play-by-play sequences from the SQLite cache.

All games are preloaded into memory at init time for maximum throughput.
A player vocabulary is built automatically (player_id → compact index).
"""

from __future__ import annotations

import logging
import pathlib
import sqlite3
import sys
from typing import Any

import torch
from torch.utils.data import Dataset

# Add Phase 1 to path for schema imports
ETL_DIR = pathlib.Path(__file__).resolve().parent.parent / "1-nba-data-finding"
if str(ETL_DIR) not in sys.path:
    sys.path.insert(0, str(ETL_DIR))

from schema import ActionCategory, SubTypeCategory, ShotResult, Location

logger = logging.getLogger(__name__)

# Padding values for each feature (must match the PADDING enum values)
_PAD = {
    "action_category": ActionCategory.PADDING.value,  # 31
    "sub_type": SubTypeCategory.PADDING.value,  # 65
    "shot_result": ShotResult.PADDING.value,  # 3
    "location": Location.PADDING.value,  # 3
    "shot_value": 4,  # padding sentinel
    "is_field_goal": 2,  # padding sentinel
    "period": 0,  # 0 = padding
    "player_id": 0,
    "team_id": 0,
    "continuous": 0.0,
}


def build_player_vocab(db_path: pathlib.Path) -> dict[int, int]:
    """Build a player_id → compact_index mapping from the database.

    Index 0 is reserved for the no-player sentinel (player_id == 0).
    Returns a dict mapping raw player IDs to contiguous indices [0, N].
    """
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT DISTINCT player1_id FROM events WHERE player1_id != 0 ORDER BY player1_id"
    ).fetchall()
    conn.close()

    vocab: dict[int, int] = {0: 0}  # sentinel → 0
    for i, (pid,) in enumerate(rows, start=1):
        vocab[pid] = i

    logger.info("Player vocabulary: %d unique players (+ sentinel)", len(rows))
    return vocab


class NBAGameDataset(Dataset):
    """Loads games from the SQLite cache and yields padded tensor sequences.

    All games are preloaded into memory as pre-built tensor dicts at init
    time, so __getitem__ is a zero-cost index lookup.

    Each sample is a single game's event sequence, truncated or padded
    to max_sequence_length. The model predicts ALL features at the next
    timestep (shifted by one position).
    """

    def __init__(
        self,
        db_path: pathlib.Path,
        max_sequence_length: int = 600,
        limit_games: int | None = None,
        player_vocab: dict[int, int] | None = None,
    ) -> None:
        self._db_path = db_path
        self._max_seq_len = max_sequence_length

        # Build or use provided player vocabulary
        if player_vocab is None:
            self._player_vocab = build_player_vocab(db_path)
        else:
            self._player_vocab = player_vocab

        self._num_players = len(self._player_vocab)  # includes sentinel 0

        # Preload all games into memory
        self._samples = self._preload_all(limit_games)

    @property
    def num_players(self) -> int:
        """Number of unique players in the vocabulary (including sentinel)."""
        return self._num_players

    @property
    def player_vocab(self) -> dict[int, int]:
        return self._player_vocab

    def _preload_all(self, limit: int | None) -> list[dict[str, torch.Tensor]]:
        """Load all games from SQLite and build tensor dicts in one pass."""
        conn = sqlite3.connect(str(self._db_path))

        # Get game IDs
        query = "SELECT DISTINCT game_id FROM events ORDER BY game_id"
        if limit is not None:
            query += f" LIMIT {limit}"
        game_ids = [r[0] for r in conn.execute(query).fetchall()]

        samples = []
        vocab = self._player_vocab
        max_len = self._max_seq_len

        for game_id in game_ids:
            rows = conn.execute(
                """
                SELECT game_clock_seconds, action_category, player1_id,
                       score_differential, period, sub_type_category, team_id,
                       shot_result, is_field_goal, shot_value, x_legacy,
                       y_legacy, shot_distance, points_total, location
                FROM events
                WHERE game_id = ?
                ORDER BY event_number
                """,
                (game_id,),
            ).fetchall()

            if len(rows) < 2:
                continue  # need at least 2 events for input/target split

            # Truncate
            rows = rows[:max_len]
            actual_len = len(rows)
            pad_len = max_len - actual_len

            # Pre-allocate lists
            game_clock = []
            action_ids = []
            player_ids = []
            score_diff = []
            periods = []
            sub_types = []
            team_ids = []
            shot_results = []
            is_field_goals = []
            shot_values = []
            x_legacys = []
            y_legacys = []
            shot_distances = []
            points_totals = []
            locations = []

            for r in rows:
                game_clock.append(r[0])
                action_ids.append(r[1])
                # Map player ID through vocabulary (unknown → 0)
                player_ids.append(vocab.get(r[2], 0))
                score_diff.append(float(r[3]))
                periods.append(r[4])
                sub_types.append(r[5])
                team_ids.append(r[6])
                shot_results.append(r[7])
                is_field_goals.append(r[8])
                shot_values.append(r[9])
                x_legacys.append(float(r[10]))
                y_legacys.append(float(r[11]))
                shot_distances.append(float(r[12]))
                points_totals.append(float(r[13]))
                locations.append(r[14])

            # Pad
            game_clock += [_PAD["continuous"]] * pad_len
            action_ids += [_PAD["action_category"]] * pad_len
            player_ids += [_PAD["player_id"]] * pad_len
            score_diff += [_PAD["continuous"]] * pad_len
            periods += [_PAD["period"]] * pad_len
            sub_types += [_PAD["sub_type"]] * pad_len
            team_ids += [_PAD["team_id"]] * pad_len
            shot_results += [_PAD["shot_result"]] * pad_len
            is_field_goals += [_PAD["is_field_goal"]] * pad_len
            shot_values += [_PAD["shot_value"]] * pad_len
            x_legacys += [_PAD["continuous"]] * pad_len
            y_legacys += [_PAD["continuous"]] * pad_len
            shot_distances += [_PAD["continuous"]] * pad_len
            points_totals += [_PAD["continuous"]] * pad_len
            locations += [_PAD["location"]] * pad_len

            # Input: positions 0..T-2, Target: positions 1..T-1
            sl = slice(None, -1)  # [:-1]
            tl = slice(1, None)  # [1:]

            # Padding mask: True for padded positions (positions >= actual_len - 1)
            padding_mask = [False] * min(actual_len - 1, max_len - 1)
            padding_mask += [True] * (max_len - 1 - len(padding_mask))

            sample = {
                # --- Inputs ---
                "game_clock": torch.tensor(game_clock[sl], dtype=torch.float32),
                "action_ids": torch.tensor(action_ids[sl], dtype=torch.long),
                "player_ids": torch.tensor(player_ids[sl], dtype=torch.long),
                "score_diff": torch.tensor(score_diff[sl], dtype=torch.float32),
                "period_ids": torch.tensor(periods[sl], dtype=torch.long),
                "sub_type_ids": torch.tensor(sub_types[sl], dtype=torch.long),
                "team_ids": torch.tensor(team_ids[sl], dtype=torch.long),
                "shot_result_ids": torch.tensor(shot_results[sl], dtype=torch.long),
                "is_field_goal_ids": torch.tensor(is_field_goals[sl], dtype=torch.long),
                "shot_value_ids": torch.tensor(shot_values[sl], dtype=torch.long),
                "x_legacy": torch.tensor(x_legacys[sl], dtype=torch.float32),
                "y_legacy": torch.tensor(y_legacys[sl], dtype=torch.float32),
                "shot_distance": torch.tensor(shot_distances[sl], dtype=torch.float32),
                "points_total": torch.tensor(points_totals[sl], dtype=torch.float32),
                "location_ids": torch.tensor(locations[sl], dtype=torch.long),
                # --- Targets ---
                "target_actions": torch.tensor(action_ids[tl], dtype=torch.long),
                "target_sub_types": torch.tensor(sub_types[tl], dtype=torch.long),
                "target_players": torch.tensor(player_ids[tl], dtype=torch.long),
                "target_teams": torch.tensor(team_ids[tl], dtype=torch.long),
                "target_periods": torch.tensor(periods[tl], dtype=torch.long),
                "target_shot_results": torch.tensor(shot_results[tl], dtype=torch.long),
                "target_locations": torch.tensor(locations[tl], dtype=torch.long),
                "target_is_field_goals": torch.tensor(
                    is_field_goals[tl], dtype=torch.long
                ),
                "target_shot_values": torch.tensor(shot_values[tl], dtype=torch.long),
                "target_game_clock": torch.tensor(game_clock[tl], dtype=torch.float32),
                "target_score_diff": torch.tensor(score_diff[tl], dtype=torch.float32),
                "target_x_legacy": torch.tensor(x_legacys[tl], dtype=torch.float32),
                "target_y_legacy": torch.tensor(y_legacys[tl], dtype=torch.float32),
                "target_shot_distance": torch.tensor(
                    shot_distances[tl], dtype=torch.float32
                ),
                "target_points_total": torch.tensor(
                    points_totals[tl], dtype=torch.float32
                ),
                # --- Mask ---
                "padding_mask": torch.tensor(padding_mask, dtype=torch.bool),
            }
            samples.append(sample)

        conn.close()
        logger.info("Preloaded %d games into memory", len(samples))
        return samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._samples[idx]
