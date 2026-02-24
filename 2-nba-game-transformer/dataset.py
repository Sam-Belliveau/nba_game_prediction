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

from schema import ActionCategory


class NBAGameDataset(Dataset):
    """Loads games from the SQLite cache and yields padded tensor sequences.

    Each sample is a single game's event sequence, truncated or padded
    to max_sequence_length. The target is the next action category
    (shifted by one position).
    """

    def __init__(
        self,
        db_path: pathlib.Path,
        max_sequence_length: int = 600,
        limit_games: int | None = None,
    ) -> None:
        self._db_path = db_path
        self._max_seq_len = max_sequence_length
        self._padding_action = ActionCategory.PADDING.value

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
                   score_differential
            FROM events
            WHERE game_id = ?
            ORDER BY event_number
            """,
            (game_id,),
        ).fetchall()
        conn.close()

        game_clock = [r[0] for r in rows]
        action_ids = [r[1] for r in rows]
        player_ids = [r[2] for r in rows]
        score_diff = [float(r[3]) for r in rows]

        # Truncate to max_seq_len (keep room for target shift)
        max_len = self._max_seq_len
        game_clock = game_clock[:max_len]
        action_ids = action_ids[:max_len]
        player_ids = player_ids[:max_len]
        score_diff = score_diff[:max_len]

        actual_len = len(game_clock)
        pad_len = max_len - actual_len

        # Pad
        game_clock += [0.0] * pad_len
        action_ids += [self._padding_action] * pad_len
        player_ids += [0] * pad_len
        score_diff += [0.0] * pad_len

        # Input: positions 0..T-2, Target: positions 1..T-1
        input_clock = game_clock[:-1]
        input_actions = action_ids[:-1]
        input_players = player_ids[:-1]
        input_score = score_diff[:-1]
        target_actions = action_ids[1:]

        # Padding mask: True for padded positions (positions >= actual_len - 1)
        padding_mask = [False] * min(actual_len - 1, max_len - 1)
        padding_mask += [True] * (max_len - 1 - len(padding_mask))

        return {
            "game_clock": torch.tensor(input_clock, dtype=torch.float32),
            "action_ids": torch.tensor(input_actions, dtype=torch.long),
            "player_ids": torch.tensor(input_players, dtype=torch.long),
            "score_diff": torch.tensor(input_score, dtype=torch.float32),
            "target_actions": torch.tensor(target_actions, dtype=torch.long),
            "padding_mask": torch.tensor(padding_mask, dtype=torch.bool),
        }
