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
    def from_raw_action_type(
        cls,
        action_type: str,
        sub_type: str | None = None,
        description: str | None = None,
    ) -> ActionCategory:
        """Map raw NBA API actionType strings to canonical categories.

        The PlayByPlayV3 endpoint returns actionType as a string such as
        "Made Shot", "Missed Shot", "Foul", "Rebound", etc.  We also
        inspect ``sub_type`` (also a string from the API) for finer
        classification (e.g. 3-pointer vs 2-pointer, offensive vs
        defensive rebound).

        For free throws the subType does not indicate make/miss; the
        ``description`` field is checked instead (misses start with
        'MISS').
        """
        action_lower = (action_type or "").strip().lower()
        sub_type_lower = (sub_type or "").strip().lower()
        desc_lower = (description or "").strip().lower()

        # --- Simple 1-to-1 mappings ---
        simple: dict[str, ActionCategory] = {
            "jump ball": cls.JUMP_BALL,
            "substitution": cls.SUBSTITUTION,
            "timeout": cls.TIMEOUT,
            "violation": cls.VIOLATION,
            "ejection": cls.EJECTION,
            "instant replay": cls.INSTANT_REPLAY,
            "stoppage": cls.STOPPAGE,
        }
        if action_lower in simple:
            return simple[action_lower]

        # --- Period events (actionType="period", subType="start"/"end") ---
        if action_lower == "period":
            if "start" in sub_type_lower:
                return cls.PERIOD_START
            if "end" in sub_type_lower:
                return cls.PERIOD_END
            return cls.PERIOD_START  # fallback

        # --- Shots ---
        if action_lower == "made shot":
            if "3pt" in sub_type_lower:
                return cls.THREE_POINTER_MADE
            return cls.FIELD_GOAL_MADE

        if action_lower == "missed shot":
            if "3pt" in sub_type_lower:
                return cls.THREE_POINTER_MISSED
            return cls.FIELD_GOAL_MISSED

        # --- Free throws (subType never says miss; check description) ---
        if action_lower == "free throw":
            if desc_lower.startswith("miss"):
                return cls.FREE_THROW_MISSED
            return cls.FREE_THROW_MADE

        # --- Rebounds ---
        if action_lower == "rebound":
            if "offensive" in sub_type_lower:
                return cls.OFFENSIVE_REBOUND
            if "deadball" in sub_type_lower or "team" in sub_type_lower:
                return cls.DEADBALL_REBOUND
            return cls.DEFENSIVE_REBOUND

        # --- Turnovers ---
        if action_lower == "turnover":
            return cls.TURNOVER

        # --- Fouls ---
        if action_lower == "foul":
            if "offensive" in sub_type_lower:
                return cls.OFFENSIVE_FOUL
            if "shooting" in sub_type_lower or "s.foul" in sub_type_lower:
                return cls.SHOOTING_FOUL
            if "technical" in sub_type_lower:
                return cls.TECHNICAL_FOUL
            if "flagrant" in sub_type_lower:
                return cls.FLAGRANT_FOUL
            return cls.PERSONAL_FOUL

        # --- Delay of game ---
        if action_lower == "delay" or "delay of game" in action_lower:
            return cls.DELAY_OF_GAME

        # --- Challenge ---
        if action_lower == "challenge":
            return cls.CHALLENGE

        # --- Game end ---
        if action_lower == "game end" or action_lower == "game":
            return cls.GAME_END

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
    player_name: str
    team_tricode: str
    home_score: int
    away_score: int
    score_differential: int
    description: str

    def __post_init__(self) -> None:
        max_allowed = (
            REGULATION_MAX_SECONDS + max(0, self.period - 4) * OVERTIME_PERIOD_SECONDS
        )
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
