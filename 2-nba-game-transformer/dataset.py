"""PyTorch Dataset for loading play-by-play sequences from the SQLite cache."""

from __future__ import annotations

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


class NBAGameDataset(Dataset):
    """Loads games from the SQLite cache and yields padded tensor sequences.

    Each sample is a single game's event sequence, truncated or padded
    to max_sequence_length. The model predicts ALL features at the next
    timestep (shifted by one position).
    """

    def __init__(
        self,
        db_path: pathlib.Path,
        max_sequence_length: int = 600,
        limit_games: int | None = None,
    ) -> None:
        self._db_path = db_path
        self._max_seq_len = max_sequence_length
        self._game_ids = self._load_game_ids(limit_games)

    def _load_game_ids(self, limit: int | None) -> list[str]:
        conn = sqlite3.connect(str(self._db_path))
        query = "SELECT DISTINCT game_id FROM events ORDER BY game_id"
        if limit is not None:
            query += f" LIMIT {limit}"
        rows = conn.execute(query).fetchall()
        conn.close()
        return [r[0] for r in rows]

    def __len__(self) -> int:
        return len(self._game_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        game_id = self._game_ids[idx]
        conn = sqlite3.connect(str(self._db_path))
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
        conn.close()

        # Extract columns
        game_clock = [r[0] for r in rows]
        action_ids = [r[1] for r in rows]
        player_ids = [r[2] for r in rows]
        score_diff = [float(r[3]) for r in rows]
        periods = [r[4] for r in rows]
        sub_types = [r[5] for r in rows]
        team_ids = [r[6] for r in rows]
        shot_results = [r[7] for r in rows]
        is_field_goals = [r[8] for r in rows]
        shot_values = [r[9] for r in rows]
        x_legacys = [float(r[10]) for r in rows]
        y_legacys = [float(r[11]) for r in rows]
        shot_distances = [float(r[12]) for r in rows]
        points_totals = [float(r[13]) for r in rows]
        locations = [r[14] for r in rows]

        # Truncate to max_seq_len
        max_len = self._max_seq_len
        game_clock = game_clock[:max_len]
        action_ids = action_ids[:max_len]
        player_ids = player_ids[:max_len]
        score_diff = score_diff[:max_len]
        periods = periods[:max_len]
        sub_types = sub_types[:max_len]
        team_ids = team_ids[:max_len]
        shot_results = shot_results[:max_len]
        is_field_goals = is_field_goals[:max_len]
        shot_values = shot_values[:max_len]
        x_legacys = x_legacys[:max_len]
        y_legacys = y_legacys[:max_len]
        shot_distances = shot_distances[:max_len]
        points_totals = points_totals[:max_len]
        locations = locations[:max_len]

        actual_len = len(game_clock)
        pad_len = max_len - actual_len

        # Pad all features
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

        return {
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
            # --- Targets (next-step prediction) ---
            "target_actions": torch.tensor(action_ids[tl], dtype=torch.long),
            "target_sub_types": torch.tensor(sub_types[tl], dtype=torch.long),
            "target_players": torch.tensor(player_ids[tl], dtype=torch.long),
            "target_teams": torch.tensor(team_ids[tl], dtype=torch.long),
            "target_periods": torch.tensor(periods[tl], dtype=torch.long),
            "target_shot_results": torch.tensor(shot_results[tl], dtype=torch.long),
            "target_locations": torch.tensor(locations[tl], dtype=torch.long),
            "target_is_field_goals": torch.tensor(is_field_goals[tl], dtype=torch.long),
            "target_shot_values": torch.tensor(shot_values[tl], dtype=torch.long),
            "target_game_clock": torch.tensor(game_clock[tl], dtype=torch.float32),
            "target_score_diff": torch.tensor(score_diff[tl], dtype=torch.float32),
            "target_x_legacy": torch.tensor(x_legacys[tl], dtype=torch.float32),
            "target_y_legacy": torch.tensor(y_legacys[tl], dtype=torch.float32),
            "target_shot_distance": torch.tensor(
                shot_distances[tl], dtype=torch.float32
            ),
            "target_points_total": torch.tensor(points_totals[tl], dtype=torch.float32),
            # --- Mask ---
            "padding_mask": torch.tensor(padding_mask, dtype=torch.bool),
        }
