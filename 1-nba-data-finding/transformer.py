"""Transforms raw NBA API DataFrames into standardized PlayByPlayEvent objects."""

from __future__ import annotations

import logging
import re

import pandas as pd

from schema import (
    ActionCategory,
    GameMetadata,
    Location,
    PlayByPlayEvent,
    REGULATION_MAX_SECONDS,
    OVERTIME_PERIOD_SECONDS,
    ShotResult,
    SubTypeCategory,
)

logger = logging.getLogger(__name__)


def _parse_clock_to_seconds(clock_str: str | None, period: int) -> float:
    """Convert an NBA clock string like 'PT05M32.00S' to cumulative game seconds.

    Cumulative seconds count *up* from tip-off:
        Period 1, 12:00 remaining → 0 seconds elapsed
        Period 1, 0:00 remaining  → 720 seconds elapsed
        Period 4, 0:00 remaining  → 2880 seconds elapsed
    """
    if not clock_str or pd.isna(clock_str):
        period_end = min(period, 4) * 720 + max(0, period - 4) * 300
        return float(period_end)

    match = re.match(r"PT(\d+)M([\d.]+)S", str(clock_str))
    if not match:
        logger.warning("Unparseable clock string: %s", clock_str)
        period_end = min(period, 4) * 720 + max(0, period - 4) * 300
        return float(period_end)

    minutes = int(match.group(1))
    seconds = float(match.group(2))
    remaining_in_period = minutes * 60 + seconds

    if period <= 4:
        period_duration = 720.0
        elapsed_before_period = (period - 1) * 720.0
    else:
        period_duration = 300.0
        elapsed_before_period = REGULATION_MAX_SECONDS + (period - 5) * 300.0

    elapsed_in_period = period_duration - remaining_in_period
    total_elapsed = elapsed_before_period + elapsed_in_period
    return max(0.0, total_elapsed)


def _safe_int(value: object, default: int = 0) -> int:
    """Coerce a possibly-NaN value to int."""
    if pd.isna(value):
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


# NBA full/short team names → (tricode, team_id)
_NBA_TEAMS: dict[str, tuple[str, int]] = {
    "hawks": ("ATL", 1610612737),
    "atlanta": ("ATL", 1610612737),
    "celtics": ("BOS", 1610612738),
    "boston": ("BOS", 1610612738),
    "cavaliers": ("CLE", 1610612739),
    "cavs": ("CLE", 1610612739),
    "cleveland": ("CLE", 1610612739),
    "pelicans": ("NOP", 1610612740),
    "new orleans": ("NOP", 1610612740),
    "bulls": ("CHI", 1610612741),
    "chicago": ("CHI", 1610612741),
    "mavericks": ("DAL", 1610612742),
    "mavs": ("DAL", 1610612742),
    "dallas": ("DAL", 1610612742),
    "nuggets": ("DEN", 1610612743),
    "denver": ("DEN", 1610612743),
    "warriors": ("GSW", 1610612744),
    "golden state": ("GSW", 1610612744),
    "rockets": ("HOU", 1610612745),
    "houston": ("HOU", 1610612745),
    "clippers": ("LAC", 1610612746),
    "la clippers": ("LAC", 1610612746),
    "lakers": ("LAL", 1610612747),
    "los angeles lakers": ("LAL", 1610612747),
    "heat": ("MIA", 1610612748),
    "miami": ("MIA", 1610612748),
    "bucks": ("MIL", 1610612749),
    "milwaukee": ("MIL", 1610612749),
    "timberwolves": ("MIN", 1610612750),
    "wolves": ("MIN", 1610612750),
    "minnesota": ("MIN", 1610612750),
    "nets": ("BKN", 1610612751),
    "brooklyn": ("BKN", 1610612751),
    "knicks": ("NYK", 1610612752),
    "new york": ("NYK", 1610612752),
    "magic": ("ORL", 1610612753),
    "orlando": ("ORL", 1610612753),
    "pacers": ("IND", 1610612754),
    "indiana": ("IND", 1610612754),
    "76ers": ("PHI", 1610612755),
    "sixers": ("PHI", 1610612755),
    "philadelphia": ("PHI", 1610612755),
    "suns": ("PHX", 1610612756),
    "phoenix": ("PHX", 1610612756),
    "trail blazers": ("POR", 1610612757),
    "blazers": ("POR", 1610612757),
    "portland": ("POR", 1610612757),
    "kings": ("SAC", 1610612758),
    "sacramento": ("SAC", 1610612758),
    "raptors": ("TOR", 1610612761),
    "toronto": ("TOR", 1610612761),
    "thunder": ("OKC", 1610612760),
    "oklahoma city": ("OKC", 1610612760),
    "jazz": ("UTA", 1610612762),
    "utah": ("UTA", 1610612762),
    "grizzlies": ("MEM", 1610612763),
    "memphis": ("MEM", 1610612763),
    "wizards": ("WAS", 1610612764),
    "washington": ("WAS", 1610612764),
    "pistons": ("DET", 1610612765),
    "detroit": ("DET", 1610612765),
    "hornets": ("CHA", 1610612766),
    "charlotte": ("CHA", 1610612766),
    "spurs": ("SAS", 1610612759),
    "san antonio": ("SAS", 1610612759),
}


def _extract_team_from_desc(description: str) -> tuple[str, int]:
    """Try to extract team tricode and ID from a description string.

    Handles patterns like "Hawks Rebound", "CELTICS Timeout: Regular ...",
    "Spurs Delay" etc.
    """
    desc_lower = description.strip().lower()
    # Match the first word(s) against known team names
    for name, (tri, tid) in _NBA_TEAMS.items():
        if desc_lower.startswith(name):
            return tri, tid
    return "", 0


class EventTransformer:
    """Converts raw PlayByPlayV3 DataFrames to standardized events."""

    def transform(
        self,
        raw_df: pd.DataFrame,
        game_id: str,
    ) -> list[PlayByPlayEvent]:
        """Parse every row of a raw PBP DataFrame into PlayByPlayEvent objects.

        Rows with unparseable data are logged and skipped rather than
        crashing the pipeline.
        """
        events: list[PlayByPlayEvent] = []
        running_home_score = 0
        running_away_score = 0
        running_points_total = 0

        for idx, row in raw_df.iterrows():
            try:
                period = _safe_int(row.get("period", 1), default=1)
                clock_str = row.get("clock", None)
                game_clock_seconds = _parse_clock_to_seconds(clock_str, period)

                action_type = str(row.get("actionType", "") or "")
                sub_type = str(row.get("subType", "") or "")
                description = str(row.get("description", "") or "")
                action_category = ActionCategory.from_raw_action_type(
                    action_type, sub_type, description
                )

                # New categorical mappings
                sub_type_category = SubTypeCategory.from_raw_sub_type(
                    sub_type, action_type
                )
                shot_result = ShotResult.from_raw(str(row.get("shotResult", "") or ""))
                location = Location.from_raw(str(row.get("location", "") or ""))

                # Infer shot_result for free throws (API doesn't populate shotResult for FTs)
                action_lower = action_type.strip().lower()
                if action_lower == "free throw" and shot_result == ShotResult.NONE:
                    desc_lower = description.strip().lower()
                    if desc_lower.startswith("miss"):
                        shot_result = ShotResult.MISSED
                    else:
                        shot_result = ShotResult.MADE

                # Scores are only present on scoring events; carry forward
                # the last known score for non-scoring rows.
                raw_home = row.get("scoreHome")
                raw_away = row.get("scoreAway")
                if raw_home is not None and str(raw_home).strip():
                    parsed = _safe_int(raw_home)
                    if parsed > 0:
                        running_home_score = parsed
                if raw_away is not None and str(raw_away).strip():
                    parsed = _safe_int(raw_away)
                    if parsed > 0:
                        running_away_score = parsed

                home_score = running_home_score
                away_score = running_away_score

                # pointsTotal: carry forward from last scoring event
                raw_pts = row.get("pointsTotal")
                if raw_pts is not None and str(raw_pts).strip():
                    pts_val = _safe_int(raw_pts)
                    if pts_val > 0:
                        running_points_total = pts_val
                points_total = running_points_total

                # Extract team from raw fields
                team_tricode = str(row.get("teamTricode", "") or "")
                team_id = _safe_int(row.get("teamId", 0))

                # Fallback: extract team from description for events
                # where the API doesn't populate teamTricode/teamId
                # e.g. "Hawks Rebound", "CELTICS Timeout: Regular ..."
                if not team_tricode and team_id == 0 and description:
                    team_tricode, team_id = _extract_team_from_desc(description)

                event = PlayByPlayEvent(
                    game_id=game_id,
                    event_number=_safe_int(row.get("actionNumber", idx)),
                    period=period,
                    game_clock_seconds=game_clock_seconds,
                    action_category=action_category,
                    player1_id=_safe_int(row.get("personId", 0)),
                    player2_id=_safe_int(row.get("assistPersonId", 0)),
                    player3_id=_safe_int(row.get("blockPersonId", 0)),
                    player_name=str(row.get("playerNameI", "") or ""),
                    team_tricode=team_tricode,
                    home_score=home_score,
                    away_score=away_score,
                    score_differential=home_score - away_score,
                    description=description,
                    # New PlayByPlayV3 fields
                    sub_type_category=sub_type_category,
                    team_id=team_id,
                    shot_result=shot_result,
                    is_field_goal=_safe_int(row.get("isFieldGoal", 0)),
                    shot_value=_safe_int(row.get("shotValue", 0)),
                    x_legacy=_safe_int(row.get("xLegacy", 0)),
                    y_legacy=_safe_int(row.get("yLegacy", 0)),
                    shot_distance=_safe_int(row.get("shotDistance", 0)),
                    points_total=points_total,
                    location=location,
                )
                events.append(event)

            except Exception:
                logger.exception("Failed to parse row %s in game %s", idx, game_id)
                continue

        return events

    def extract_metadata(
        self,
        game_finder_row: pd.Series,
        season: str,
    ) -> GameMetadata:
        """Build GameMetadata from a LeagueGameFinder row."""
        matchup = str(game_finder_row.get("MATCHUP", ""))
        is_home = "vs." in matchup

        return GameMetadata(
            game_id=str(game_finder_row["GAME_ID"]),
            season=season,
            game_date=str(game_finder_row.get("GAME_DATE", "")),
            home_team_id=_safe_int(game_finder_row.get("TEAM_ID", 0)) if is_home else 0,
            away_team_id=_safe_int(game_finder_row.get("TEAM_ID", 0))
            if not is_home
            else 0,
            home_team_abbreviation=str(game_finder_row.get("TEAM_ABBREVIATION", ""))
            if is_home
            else "",
            away_team_abbreviation=str(game_finder_row.get("TEAM_ABBREVIATION", ""))
            if not is_home
            else "",
            home_score_final=_safe_int(game_finder_row.get("PTS", 0)) if is_home else 0,
            away_score_final=_safe_int(game_finder_row.get("PTS", 0))
            if not is_home
            else 0,
        )
