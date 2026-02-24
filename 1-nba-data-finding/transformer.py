"""Transforms raw NBA API DataFrames into standardized PlayByPlayEvent objects."""

from __future__ import annotations

import logging
import re

import pandas as pd

from schema import (
    ActionCategory,
    GameMetadata,
    PlayByPlayEvent,
    REGULATION_MAX_SECONDS,
    OVERTIME_PERIOD_SECONDS,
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

                # Scores are only present on scoring events; carry forward
                # the last known score for non-scoring rows.
                raw_home = row.get("scoreHome")
                raw_away = row.get("scoreAway")
                if raw_home is not None and str(raw_home).strip():
                    running_home_score = _safe_int(raw_home)
                if raw_away is not None and str(raw_away).strip():
                    running_away_score = _safe_int(raw_away)

                home_score = running_home_score
                away_score = running_away_score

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
                    team_tricode=str(row.get("teamTricode", "") or ""),
                    home_score=home_score,
                    away_score=away_score,
                    score_differential=home_score - away_score,
                    description=description,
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
