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


class SubTypeCategory(enum.IntEnum):
    """Canonical sub-type categories from PlayByPlayV3 subType strings.

    Groups the 50+ raw subType values into a stable vocabulary.
    """

    NONE = 0
    # Shot sub-types
    JUMP_SHOT = 1
    LAYUP = 2
    DRIVING_LAYUP = 3
    DUNK = 4
    DRIVING_DUNK = 5
    HOOK_SHOT = 6
    TIP_SHOT = 7
    FLOATING_JUMP_SHOT = 8
    FADEAWAY = 9
    PULLUP_JUMP_SHOT = 10
    STEP_BACK_JUMP_SHOT = 11
    CUTTING_LAYUP = 12
    CUTTING_DUNK = 13
    PUTBACK_LAYUP = 14
    FINGER_ROLL_LAYUP = 15
    REVERSE_LAYUP = 16
    RUNNING_LAYUP = 17
    RUNNING_DUNK = 18
    RUNNING_JUMP_SHOT = 19
    ALLEY_OOP_DUNK = 20
    ALLEY_OOP_LAYUP = 21
    TURNAROUND_HOOK = 22
    TURNAROUND_FADEAWAY = 23
    TURNAROUND_JUMP_SHOT = 24
    BANK_SHOT = 25
    DRIVING_FLOATING = 26
    DRIVING_FINGER_ROLL = 27
    DRIVING_REVERSE_LAYUP = 28
    RUNNING_FINGER_ROLL = 29
    RUNNING_PULL_UP = 30
    RUNNING_ALLEY_OOP = 31
    # Free throw sub-types
    FREE_THROW_1_OF_1 = 32
    FREE_THROW_1_OF_2 = 33
    FREE_THROW_2_OF_2 = 34
    FREE_THROW_1_OF_3 = 35
    FREE_THROW_2_OF_3 = 36
    FREE_THROW_3_OF_3 = 37
    FREE_THROW_TECHNICAL = 38
    FREE_THROW_FLAGRANT = 39
    # Foul sub-types
    FOUL_PERSONAL = 40
    FOUL_SHOOTING = 41
    FOUL_OFFENSIVE = 42
    FOUL_OFFENSIVE_CHARGE = 43
    FOUL_TECHNICAL = 44
    FOUL_FLAGRANT = 45
    FOUL_LOOSE_BALL = 46
    FOUL_AWAY_FROM_PLAY = 47
    FOUL_CLEAR_PATH = 48
    # Rebound sub-types
    REBOUND_OFFENSIVE = 49
    REBOUND_DEFENSIVE = 50
    REBOUND_TEAM = 51
    REBOUND_NORMAL = 52
    # Turnover sub-types
    TURNOVER_BAD_PASS = 53
    TURNOVER_LOST_BALL = 54
    TURNOVER_TRAVELING = 55
    TURNOVER_OUT_OF_BOUNDS = 56
    TURNOVER_OFFENSIVE_FOUL = 57
    TURNOVER_SHOT_CLOCK = 58
    TURNOVER_OTHER = 59
    # Period sub-types
    PERIOD_START = 60
    PERIOD_END = 61
    # Timeout sub-types
    TIMEOUT_REGULAR = 62
    TIMEOUT_MANDATORY = 63
    # Other
    UNKNOWN = 64
    PADDING = 65

    @classmethod
    def from_raw_sub_type(
        cls, sub_type: str | None, action_type: str | None = None
    ) -> SubTypeCategory:
        """Map a raw PlayByPlayV3 subType string to a canonical category.

        Args:
            sub_type: The raw subType string from the API.
            action_type: Optional actionType string for disambiguation.
        """
        raw = (sub_type or "").strip().lower()
        if not raw:
            return cls.NONE

        action = (action_type or "").strip().lower()

        # --- Context-aware shortcuts ---
        # The API often sends just "Defensive"/"Offensive"/"Team" for rebounds,
        # and "Regular"/"Mandatory" for timeouts.  These single words would
        # otherwise collide with foul or other patterns.
        if action == "rebound":
            if "offensive" in raw:
                return cls.REBOUND_OFFENSIVE
            if "defensive" in raw:
                return cls.REBOUND_DEFENSIVE
            if "team" in raw:
                return cls.REBOUND_TEAM
            return cls.REBOUND_NORMAL

        if action == "timeout":
            if "regular" in raw or "full" in raw:
                return cls.TIMEOUT_REGULAR
            if "mandatory" in raw:
                return cls.TIMEOUT_MANDATORY
            return cls.TIMEOUT_REGULAR  # fallback

        # Lookup table — order matters for substring matches
        _MAP: list[tuple[str, SubTypeCategory]] = [
            # Free throws (check before general shot types)
            ("free throw 1 of 1", cls.FREE_THROW_1_OF_1),
            ("free throw 1 of 2", cls.FREE_THROW_1_OF_2),
            ("free throw 2 of 2", cls.FREE_THROW_2_OF_2),
            ("free throw 1 of 3", cls.FREE_THROW_1_OF_3),
            ("free throw 2 of 3", cls.FREE_THROW_2_OF_3),
            ("free throw 3 of 3", cls.FREE_THROW_3_OF_3),
            ("free throw technical", cls.FREE_THROW_TECHNICAL),
            ("free throw flagrant", cls.FREE_THROW_FLAGRANT),
            # Period
            ("start", cls.PERIOD_START),
            ("end", cls.PERIOD_END),
            # Timeout
            ("regular", cls.TIMEOUT_REGULAR),
            ("mandatory", cls.TIMEOUT_MANDATORY),
            # Rebounds (before fouls so "offensive rebound" matches before "offensive")
            ("offensive rebound", cls.REBOUND_OFFENSIVE),
            ("defensive rebound", cls.REBOUND_DEFENSIVE),
            ("team rebound", cls.REBOUND_TEAM),
            ("normal rebound", cls.REBOUND_NORMAL),
            # Fouls
            ("offensive charge", cls.FOUL_OFFENSIVE_CHARGE),
            ("offensive", cls.FOUL_OFFENSIVE),
            ("shooting", cls.FOUL_SHOOTING),
            ("s.foul", cls.FOUL_SHOOTING),
            ("technical", cls.FOUL_TECHNICAL),
            ("flagrant", cls.FOUL_FLAGRANT),
            ("loose ball", cls.FOUL_LOOSE_BALL),
            ("away from play", cls.FOUL_AWAY_FROM_PLAY),
            ("clear path", cls.FOUL_CLEAR_PATH),
            ("personal", cls.FOUL_PERSONAL),
            # Turnovers
            ("bad pass", cls.TURNOVER_BAD_PASS),
            ("lost ball", cls.TURNOVER_LOST_BALL),
            ("traveling", cls.TURNOVER_TRAVELING),
            ("out of bounds", cls.TURNOVER_OUT_OF_BOUNDS),
            ("offensive foul turnover", cls.TURNOVER_OFFENSIVE_FOUL),
            ("shot clock", cls.TURNOVER_SHOT_CLOCK),
            # Shot types (most specific first)
            ("running alley oop dunk", cls.RUNNING_ALLEY_OOP),
            ("running alley oop layup", cls.RUNNING_ALLEY_OOP),
            ("alley oop dunk", cls.ALLEY_OOP_DUNK),
            ("alley oop layup", cls.ALLEY_OOP_LAYUP),
            ("running finger roll layup", cls.RUNNING_FINGER_ROLL),
            ("running pull-up jump", cls.RUNNING_PULL_UP),
            ("running pullup jump", cls.RUNNING_PULL_UP),
            ("driving floating bank", cls.DRIVING_FLOATING),
            ("driving floating jump", cls.DRIVING_FLOATING),
            ("driving finger roll", cls.DRIVING_FINGER_ROLL),
            ("driving reverse layup", cls.DRIVING_REVERSE_LAYUP),
            ("turnaround fadeaway", cls.TURNAROUND_FADEAWAY),
            ("turnaround hook", cls.TURNAROUND_HOOK),
            ("turnaround jump", cls.TURNAROUND_JUMP_SHOT),
            ("turnaround bank hook", cls.TURNAROUND_HOOK),
            ("step back jump", cls.STEP_BACK_JUMP_SHOT),
            ("step back bank", cls.STEP_BACK_JUMP_SHOT),
            ("pullup jump", cls.PULLUP_JUMP_SHOT),
            ("pullup bank", cls.PULLUP_JUMP_SHOT),
            ("fadeaway jump", cls.FADEAWAY),
            ("fadeaway bank", cls.FADEAWAY),
            ("floating jump", cls.FLOATING_JUMP_SHOT),
            ("floating bank", cls.FLOATING_JUMP_SHOT),
            ("cutting dunk", cls.CUTTING_DUNK),
            ("cutting layup", cls.CUTTING_LAYUP),
            ("putback layup", cls.PUTBACK_LAYUP),
            ("putback dunk", cls.PUTBACK_LAYUP),
            ("running dunk", cls.RUNNING_DUNK),
            ("running layup", cls.RUNNING_LAYUP),
            ("running jump", cls.RUNNING_JUMP_SHOT),
            ("reverse layup", cls.REVERSE_LAYUP),
            ("reverse dunk", cls.REVERSE_LAYUP),
            ("driving layup", cls.DRIVING_LAYUP),
            ("driving dunk", cls.DRIVING_DUNK),
            ("finger roll", cls.FINGER_ROLL_LAYUP),
            ("tip layup", cls.TIP_SHOT),
            ("tip dunk", cls.TIP_SHOT),
            ("tip shot", cls.TIP_SHOT),
            ("hook shot", cls.HOOK_SHOT),
            ("hook bank", cls.HOOK_SHOT),
            ("bank shot", cls.BANK_SHOT),
            ("dunk shot", cls.DUNK),
            ("dunk", cls.DUNK),
            ("layup shot", cls.LAYUP),
            ("layup", cls.LAYUP),
            ("jump shot", cls.JUMP_SHOT),
        ]

        for pattern, category in _MAP:
            if pattern in raw:
                return category

        # Fallback for turnovers
        if "turnover" in raw:
            return cls.TURNOVER_OTHER

        return cls.UNKNOWN


class ShotResult(enum.IntEnum):
    """Shot result classification."""

    NONE = 0
    MADE = 1
    MISSED = 2
    PADDING = 3

    @classmethod
    def from_raw(cls, raw: str | None) -> ShotResult:
        raw_lower = (raw or "").strip().lower()
        if raw_lower == "made":
            return cls.MADE
        if raw_lower == "missed":
            return cls.MISSED
        return cls.NONE


class Location(enum.IntEnum):
    """Event location — whether the acting team is home or away."""

    UNKNOWN = 0
    HOME = 1
    AWAY = 2
    PADDING = 3

    @classmethod
    def from_raw(cls, raw: str | None) -> Location:
        raw_lower = (raw or "").strip().lower()
        if raw_lower in ("h", "home"):
            return cls.HOME
        if raw_lower in ("v", "away"):
            return cls.AWAY
        return cls.UNKNOWN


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
    # --- New PlayByPlayV3 fields ---
    sub_type_category: SubTypeCategory = SubTypeCategory.NONE
    team_id: int = 0
    shot_result: ShotResult = ShotResult.NONE
    is_field_goal: int = 0
    shot_value: int = 0
    x_legacy: int = 0
    y_legacy: int = 0
    shot_distance: int = 0
    points_total: int = 0
    location: Location = Location.UNKNOWN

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
