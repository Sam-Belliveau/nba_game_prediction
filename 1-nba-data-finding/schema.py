"""Standardized schema for NBA play-by-play events."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class ActionCategory(enum.IntEnum):
    """Canonical action categories mapped from raw NBA event types.

    The NBA API uses ACTIONTYPE integers that vary across endpoint versions.
    This enum normalizes them into a stable, model-friendly vocabulary.
    """

    FIELD_GOAL_MADE = 0
    FIELD_GOAL_MISSED = 1
    THREE_POINTER_MADE = 2
    THREE_POINTER_MISSED = 3
    FREE_THROW_MADE = 4
    FREE_THROW_MISSED = 5
    OFFENSIVE_REBOUND = 6
    DEFENSIVE_REBOUND = 7
    ASSIST = 8
    STEAL = 9
    BLOCK = 10
    TURNOVER = 11
    PERSONAL_FOUL = 12
    SHOOTING_FOUL = 13
    OFFENSIVE_FOUL = 14
    TECHNICAL_FOUL = 15
    FLAGRANT_FOUL = 16
    SUBSTITUTION = 17
    TIMEOUT = 18
    JUMP_BALL = 19
    VIOLATION = 20
    EJECTION = 21
    PERIOD_START = 22
    PERIOD_END = 23
    GAME_END = 24
    INSTANT_REPLAY = 25
    STOPPAGE = 26
    DEADBALL_REBOUND = 27
    DELAY_OF_GAME = 28
    CHALLENGE = 29
    OTHER = 30
    PADDING = 31

    @classmethod
    def from_raw_action_type(cls, action_type: int, sub_type: str | None = None) -> ActionCategory:
        """Map raw NBA API actionType integers to canonical categories.

        The mapping follows the PlayByPlayV3 ACTIONTYPE numbering:
            1 = Made Shot, 2 = Missed Shot, 3 = Free Throw,
            4 = Rebound, 5 = Turnover, 6 = Foul, 7 = Violation,
            8 = Substitution, 9 = Timeout, 10 = Jump Ball,
            12 = Period Start, 13 = Period End, etc.
        """
        sub_type_lower = (sub_type or "").lower()

        mapping: dict[int, ActionCategory] = {
            10: cls.JUMP_BALL,
            12: cls.PERIOD_START,
            13: cls.PERIOD_END,
            7: cls.VIOLATION,
            8: cls.SUBSTITUTION,
            9: cls.TIMEOUT,
            18: cls.INSTANT_REPLAY,
            20: cls.STOPPAGE,
        }

        if action_type in mapping:
            return mapping[action_type]

        if action_type == 1:
            if "3pt" in sub_type_lower:
                return cls.THREE_POINTER_MADE
            return cls.FIELD_GOAL_MADE

        if action_type == 2:
            if "3pt" in sub_type_lower:
                return cls.THREE_POINTER_MISSED
            return cls.FIELD_GOAL_MISSED

        if action_type == 3:
            if "miss" in sub_type_lower:
                return cls.FREE_THROW_MISSED
            return cls.FREE_THROW_MADE

        if action_type == 4:
            if "offensive" in sub_type_lower:
                return cls.OFFENSIVE_REBOUND
            if "deadball" in sub_type_lower or "team" in sub_type_lower:
                return cls.DEADBALL_REBOUND
            return cls.DEFENSIVE_REBOUND

        if action_type == 5:
            return cls.TURNOVER

        if action_type == 6:
            if "offensive" in sub_type_lower:
                return cls.OFFENSIVE_FOUL
            if "shooting" in sub_type_lower or "s.foul" in sub_type_lower:
                return cls.SHOOTING_FOUL
            if "technical" in sub_type_lower:
                return cls.TECHNICAL_FOUL
            if "flagrant" in sub_type_lower:
                return cls.FLAGRANT_FOUL
            return cls.PERSONAL_FOUL

        if action_type == 11:
            return cls.EJECTION

        return cls.OTHER


REGULATION_MAX_SECONDS = 2880.0
OVERTIME_PERIOD_SECONDS = 300.0


@dataclass(frozen=True, slots=True)
class PlayByPlayEvent:
    """A single standardized play-by-play event."""

    game_id: str
    event_number: int
    period: int
    game_clock_seconds: float
    action_category: ActionCategory
    player1_id: int
    player2_id: int
    player3_id: int
    home_score: int
    away_score: int
    score_differential: int
    description: str

    def __post_init__(self) -> None:
        max_allowed = REGULATION_MAX_SECONDS + max(0, self.period - 4) * OVERTIME_PERIOD_SECONDS
        if not (0.0 <= self.game_clock_seconds <= max_allowed):
            object.__setattr__(
                self,
                "game_clock_seconds",
                max(0.0, min(self.game_clock_seconds, max_allowed)),
            )


@dataclass
class GameMetadata:
    """High-level information about a single game."""

    game_id: str
    season: str
    game_date: str
    home_team_id: int
    away_team_id: int
    home_team_abbreviation: str
    away_team_abbreviation: str
    home_score_final: int = 0
    away_score_final: int = 0
