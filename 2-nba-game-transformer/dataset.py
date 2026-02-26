"""PyTorch Dataset for loading play-by-play sequences from the SQLite cache.

All games are preloaded into memory at init time for maximum throughput.
Player and team vocabularies are built automatically (raw_id → compact index).

Auxiliary targets for outcome-oriented hidden states:
    - target_next_scorer: which team scores next (home=0, away=1, neither=2)
    - target_score_delta: points_diff change in next 10 events
    - target_final_margin: game's final point differential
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

from schema import ActionCategory

logger = logging.getLogger(__name__)

# Scoring action categories for next_scorer target computation
_SCORING_ACTIONS = frozenset(
    {
        ActionCategory.FIELD_GOAL_MADE.value,
        ActionCategory.THREE_POINTER_MADE.value,
        ActionCategory.FREE_THROW_MADE.value,
    }
)

# Padding values for each feature
_PAD = {
    "action_category": ActionCategory.PADDING.value,  # 31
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


def build_team_vocab(db_path: pathlib.Path) -> dict[int, int]:
    """Build a team_id → compact_index mapping from the database.

    Index 0 is reserved for the no-team sentinel (team_id == 0).
    Returns a dict mapping raw NBA team IDs to contiguous indices [0, N].
    """
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT DISTINCT team_id FROM events WHERE team_id != 0 ORDER BY team_id"
    ).fetchall()
    conn.close()

    vocab: dict[int, int] = {0: 0}  # sentinel → 0
    for i, (tid,) in enumerate(rows, start=1):
        vocab[tid] = i

    logger.info("Team vocabulary: %d unique teams (+ sentinel)", len(rows))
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
        max_sequence_length: int,
        max_points_diff: int,
        max_points_total: int,
        limit_games: int | None = None,
        player_vocab: dict[int, int] | None = None,
        team_vocab: dict[int, int] | None = None,
    ) -> None:
        self._db_path = db_path
        self._max_seq_len = max_sequence_length
        self._max_points_diff = max_points_diff
        self._max_points_total = max_points_total

        # Build or use provided vocabularies
        if player_vocab is None:
            self._player_vocab = build_player_vocab(db_path)
        else:
            self._player_vocab = player_vocab

        if team_vocab is None:
            self._team_vocab = build_team_vocab(db_path)
        else:
            self._team_vocab = team_vocab

        self._num_players = len(self._player_vocab)  # includes sentinel 0
        self._num_teams = len(self._team_vocab)  # includes sentinel 0

        # Preload all games into memory
        self._loaded_game_ids: set[str] = set()
        self._samples = self._preload_all(limit_games)

    @property
    def num_players(self) -> int:
        """Number of unique players in the vocabulary (including sentinel)."""
        return self._num_players

    @property
    def num_teams(self) -> int:
        """Number of unique teams in the vocabulary (including sentinel)."""
        return self._num_teams

    @property
    def player_vocab(self) -> dict[int, int]:
        return self._player_vocab

    @property
    def team_vocab(self) -> dict[int, int]:
        return self._team_vocab

    def _preload_all(self, limit: int | None) -> list[dict[str, torch.Tensor]]:
        """Load all games from SQLite and build tensor dicts in one pass."""
        conn = sqlite3.connect(str(self._db_path))

        # Get game IDs
        query = "SELECT DISTINCT game_id FROM events ORDER BY game_id"
        if limit is not None:
            query += f" LIMIT {limit}"
        game_ids = [r[0] for r in conn.execute(query).fetchall()]
        conn.close()

        samples = self._load_games_by_ids(game_ids)
        self._loaded_game_ids.update(game_ids)
        logger.info("Preloaded %d games into memory", len(samples))
        return samples

    def _load_games_by_ids(self, game_ids: list[str]) -> list[dict[str, torch.Tensor]]:
        """Load specific games from SQLite and build tensor dicts."""
        if not game_ids:
            return []

        conn = sqlite3.connect(str(self._db_path))

        # Build home_team_id lookup from games table
        home_team_lookup: dict[str, int] = {}
        for row in conn.execute("SELECT game_id, home_team_id FROM games").fetchall():
            home_team_lookup[row[0]] = row[1]

        samples = []
        p_vocab = self._player_vocab
        t_vocab = self._team_vocab
        max_len = self._max_seq_len

        for game_id in game_ids:
            rows = conn.execute(
                """
                SELECT game_clock_seconds, action_category, player1_id,
                       score_differential, team_id,
                       x_legacy, y_legacy, points_total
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

            # Determine home team for this game
            home_team_raw = home_team_lookup.get(game_id, 0)

            game_clock = []
            action_ids = []
            player_ids = []
            points_diff_raw = []  # raw float values for auxiliary target computation
            team_ids = []
            x_legacys = []
            y_legacys = []
            points_total_raw = []  # raw float values
            raw_team_ids = []  # un-mapped team IDs for next_scorer computation

            for r in rows:
                game_clock.append(r[0])
                action_ids.append(r[1])
                player_ids.append(p_vocab.get(r[2], 0))
                points_diff_raw.append(float(r[3]))
                team_ids.append(t_vocab.get(r[4], 0))
                x_legacys.append(float(r[5]))
                y_legacys.append(float(r[6]))
                points_total_raw.append(float(r[7]))
                raw_team_ids.append(r[4])

            # --- Compute auxiliary targets before padding ---
            # target_next_scorer: for position i, scan forward from i+1 to find
            # the next scoring event. Map to home=0, away=1, neither=2.
            next_scorer = []
            for i in range(actual_len):
                found = 2  # default: neither/no more scoring
                for j in range(i + 1, actual_len):
                    if action_ids[j] in _SCORING_ACTIONS:
                        if raw_team_ids[j] == home_team_raw and home_team_raw != 0:
                            found = 0  # home scores next
                        else:
                            found = 1  # away scores next
                        break
                next_scorer.append(found)

            # target_score_delta: points_diff[min(i+10, T-1)] - points_diff[i]
            score_delta = []
            for i in range(actual_len):
                future_idx = min(i + 10, actual_len - 1)
                score_delta.append(points_diff_raw[future_idx] - points_diff_raw[i])

            # target_final_margin: the game's final point diff (constant for
            # every position so the model learns to predict eventual outcome)
            final_margin = points_diff_raw[actual_len - 1]
            final_margin_list = [final_margin] * actual_len

            # Convert raw floats to clamped integer indices for nn.Embedding
            max_pd = self._max_points_diff
            max_pt = self._max_points_total
            points_diff_idx = [
                max(0, min(int(v) + max_pd, 2 * max_pd)) for v in points_diff_raw
            ]
            points_total_idx = [max(0, min(int(v), max_pt)) for v in points_total_raw]

            # Pad
            game_clock += [_PAD["continuous"]] * pad_len
            action_ids += [_PAD["action_category"]] * pad_len
            player_ids += [_PAD["player_id"]] * pad_len
            points_diff_idx += [max_pd] * pad_len  # pad to center bin (0 diff)
            team_ids += [_PAD["team_id"]] * pad_len
            x_legacys += [_PAD["continuous"]] * pad_len
            y_legacys += [_PAD["continuous"]] * pad_len
            points_total_idx += [0] * pad_len  # pad to 0
            next_scorer += [255] * pad_len  # pad sentinel (ignored by CE loss)
            score_delta += [0.0] * pad_len
            final_margin_list += [0.0] * pad_len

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
                "points_diff": torch.tensor(points_diff_idx[sl], dtype=torch.long),
                "team_ids": torch.tensor(team_ids[sl], dtype=torch.long),
                "x_legacy": torch.tensor(x_legacys[sl], dtype=torch.float32),
                "y_legacy": torch.tensor(y_legacys[sl], dtype=torch.float32),
                "points_total": torch.tensor(points_total_idx[sl], dtype=torch.long),
                # --- Targets ---
                "target_actions": torch.tensor(action_ids[tl], dtype=torch.long),
                "target_players": torch.tensor(player_ids[tl], dtype=torch.long),
                "target_teams": torch.tensor(team_ids[tl], dtype=torch.long),
                "target_game_clock": torch.tensor(game_clock[tl], dtype=torch.float32),
                "target_points_diff": torch.tensor(
                    points_diff_idx[tl], dtype=torch.long
                ),
                "target_points_total": torch.tensor(
                    points_total_idx[tl], dtype=torch.long
                ),
                # --- Auxiliary outcome targets ---
                "target_next_scorer": torch.tensor(next_scorer[tl], dtype=torch.long),
                "target_score_delta": torch.tensor(
                    score_delta[tl], dtype=torch.float32
                ),
                "target_final_margin": torch.tensor(
                    final_margin_list[tl], dtype=torch.float32
                ),
                # --- Mask ---
                "padding_mask": torch.tensor(padding_mask, dtype=torch.bool),
            }
            samples.append(sample)

        conn.close()
        return samples

    def reload(self) -> tuple[int, int, int]:
        """Check the DB for new games and load them incrementally.

        Rebuilds player/team vocabularies to capture any newly seen
        players or teams. Existing samples are kept as-is (they still
        use the old vocab indices, which remain valid since vocabs only
        grow — new IDs are appended at higher indices).

        Returns:
            (new_game_count, num_players, num_teams)
        """
        # Rebuild vocabs to pick up any new players/teams
        self._player_vocab = build_player_vocab(self._db_path)
        self._team_vocab = build_team_vocab(self._db_path)
        self._num_players = len(self._player_vocab)
        self._num_teams = len(self._team_vocab)

        # Find new game IDs
        conn = sqlite3.connect(str(self._db_path))
        all_game_ids = {
            r[0] for r in conn.execute("SELECT DISTINCT game_id FROM events").fetchall()
        }
        conn.close()

        new_ids = sorted(all_game_ids - self._loaded_game_ids)
        if not new_ids:
            return 0, self._num_players, self._num_teams

        # Load only the new games
        new_samples = self._load_games_by_ids(new_ids)
        self._samples.extend(new_samples)
        self._loaded_game_ids.update(new_ids)

        logger.info(
            "Reloaded dataset: %d new games (%d total), %d players, %d teams",
            len(new_samples),
            len(self._samples),
            self._num_players,
            self._num_teams,
        )
        return len(new_samples), self._num_players, self._num_teams

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._samples[idx]
