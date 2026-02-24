"""Tests for the NBA ETL pipeline.

Covers caching deduplication, event transformation clock bounds,
rate limiter timing, API retry logic, and action category mapping.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import time

import pandas as pd
import pytest

# Ensure the ETL source directory is on sys.path
ETL_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ETL_DIR) not in sys.path:
    sys.path.insert(0, str(ETL_DIR))

from cache import GameCache
from rate_limiter import RateLimiter
from schema import ActionCategory, GameMetadata, PlayByPlayEvent, REGULATION_MAX_SECONDS
from transformer import EventTransformer, _parse_clock_to_seconds


# =====================================================================
# Fixtures
# =====================================================================


@pytest.fixture
def temp_cache(tmp_path: pathlib.Path) -> GameCache:
    """Create a GameCache backed by a temporary SQLite file."""
    db_path = tmp_path / "test_cache.db"
    cache = GameCache(db_path)
    yield cache
    cache.close()


@pytest.fixture
def sample_metadata() -> GameMetadata:
    return GameMetadata(
        game_id="0022400001",
        season="2024-25",
        game_date="2024-10-22",
        home_team_id=1610612738,
        away_team_id=1610612751,
        home_team_abbreviation="BOS",
        away_team_abbreviation="BKN",
        home_score_final=110,
        away_score_final=105,
    )


@pytest.fixture
def sample_events() -> list[PlayByPlayEvent]:
    return [
        PlayByPlayEvent(
            game_id="0022400001",
            event_number=1,
            period=1,
            game_clock_seconds=0.0,
            action_category=ActionCategory.JUMP_BALL,
            player1_id=12345,
            player2_id=0,
            player3_id=0,
            home_score=0,
            away_score=0,
            score_differential=0,
            description="Jump ball",
        ),
        PlayByPlayEvent(
            game_id="0022400001",
            event_number=2,
            period=1,
            game_clock_seconds=15.5,
            action_category=ActionCategory.FIELD_GOAL_MADE,
            player1_id=12345,
            player2_id=67890,
            player3_id=0,
            home_score=2,
            away_score=0,
            score_differential=2,
            description="Layup",
        ),
    ]


# =====================================================================
# Cache Tests
# =====================================================================


class TestGameCache:
    def test_has_game_returns_false_for_empty_cache(
        self, temp_cache: GameCache
    ) -> None:
        assert temp_cache.has_game("0022400999") is False

    def test_insert_and_retrieve_game(
        self,
        temp_cache: GameCache,
        sample_metadata: GameMetadata,
        sample_events: list[PlayByPlayEvent],
    ) -> None:
        temp_cache.insert_game(sample_metadata, sample_events)
        assert temp_cache.has_game("0022400001") is True

        retrieved = temp_cache.get_events("0022400001")
        assert len(retrieved) == 2
        assert retrieved[0].action_category == ActionCategory.JUMP_BALL
        assert retrieved[1].game_clock_seconds == 15.5

    def test_cache_deduplication(
        self,
        temp_cache: GameCache,
        sample_metadata: GameMetadata,
        sample_events: list[PlayByPlayEvent],
    ) -> None:
        """Inserting the same game twice should not create duplicate rows."""
        temp_cache.insert_game(sample_metadata, sample_events)
        temp_cache.insert_game(sample_metadata, sample_events)

        retrieved = temp_cache.get_events("0022400001")
        assert len(retrieved) == 2

    def test_season_game_ids_cache(self, temp_cache: GameCache) -> None:
        assert temp_cache.has_season_game_ids("2024-25") is False

        game_ids = ["0022400001", "0022400002", "0022400003"]
        temp_cache.insert_season_game_ids("2024-25", game_ids)

        assert temp_cache.has_season_game_ids("2024-25") is True
        retrieved = temp_cache.get_season_game_ids("2024-25")
        assert retrieved == game_ids

    def test_season_game_ids_deduplication(self, temp_cache: GameCache) -> None:
        game_ids = ["0022400001", "0022400002"]
        temp_cache.insert_season_game_ids("2024-25", game_ids)
        temp_cache.insert_season_game_ids("2024-25", game_ids)

        retrieved = temp_cache.get_season_game_ids("2024-25")
        assert len(retrieved) == 2

    def test_get_cached_game_ids(
        self,
        temp_cache: GameCache,
        sample_metadata: GameMetadata,
        sample_events: list[PlayByPlayEvent],
    ) -> None:
        temp_cache.insert_game(sample_metadata, sample_events)
        cached = temp_cache.get_cached_game_ids()
        assert "0022400001" in cached

    def test_get_game_metadata(
        self,
        temp_cache: GameCache,
        sample_metadata: GameMetadata,
        sample_events: list[PlayByPlayEvent],
    ) -> None:
        temp_cache.insert_game(sample_metadata, sample_events)
        meta = temp_cache.get_game_metadata("0022400001")
        assert meta is not None
        assert meta.home_team_abbreviation == "BOS"
        assert meta.away_score_final == 105


# =====================================================================
# Event Transformer Tests
# =====================================================================


class TestEventTransformer:
    def test_clock_parsing_period_1_start(self) -> None:
        """12:00 remaining in period 1 → 0 seconds elapsed."""
        assert _parse_clock_to_seconds("PT12M00.00S", period=1) == 0.0

    def test_clock_parsing_period_1_end(self) -> None:
        """0:00 remaining in period 1 → 720 seconds elapsed."""
        assert _parse_clock_to_seconds("PT00M00.00S", period=1) == 720.0

    def test_clock_parsing_period_4_end(self) -> None:
        """0:00 remaining in period 4 → 2880 seconds elapsed."""
        assert _parse_clock_to_seconds("PT00M00.00S", period=4) == 2880.0

    def test_clock_parsing_overtime(self) -> None:
        """5:00 remaining in OT1 → 2880 seconds elapsed."""
        assert _parse_clock_to_seconds("PT05M00.00S", period=5) == 2880.0

    def test_clock_parsing_overtime_end(self) -> None:
        """0:00 remaining in OT1 → 3180 seconds elapsed."""
        assert _parse_clock_to_seconds("PT00M00.00S", period=5) == 3180.0

    def test_clock_bounds_regulation(self) -> None:
        """All parsed clocks for regulation periods must be in [0, 2880]."""
        event_transformer = EventTransformer()
        raw_data = {
            "clock": ["PT12M00.00S", "PT05M32.00S", "PT00M00.10S"],
            "period": [1, 2, 4],
            "actionType": [10, 1, 1],
            "subType": ["", "", ""],
            "scoreHome": [0, 50, 100],
            "scoreAway": [0, 48, 98],
            "actionNumber": [1, 2, 3],
            "personId": [0, 0, 0],
            "assistPersonId": [0, 0, 0],
            "blockPersonId": [0, 0, 0],
            "description": ["", "", ""],
        }
        raw_df = pd.DataFrame(raw_data)
        events = event_transformer.transform(raw_df, "0022400001")

        for event in events:
            assert 0.0 <= event.game_clock_seconds <= REGULATION_MAX_SECONDS, (
                f"Clock {event.game_clock_seconds} out of regulation bounds"
            )

    def test_transform_handles_nan_values(self) -> None:
        """Transformer should gracefully handle NaN/None fields."""
        event_transformer = EventTransformer()
        raw_data = {
            "clock": [None],
            "period": [1],
            "actionType": [1],
            "subType": [None],
            "scoreHome": [float("nan")],
            "scoreAway": [float("nan")],
            "actionNumber": [1],
            "personId": [float("nan")],
            "assistPersonId": [float("nan")],
            "blockPersonId": [float("nan")],
            "description": [None],
        }
        raw_df = pd.DataFrame(raw_data)
        events = event_transformer.transform(raw_df, "0022400001")
        assert len(events) == 1
        assert events[0].player1_id == 0


# =====================================================================
# Rate Limiter Tests
# =====================================================================


class TestRateLimiter:
    def test_delay_enforced(self) -> None:
        """Two consecutive calls should take at least the configured delay."""
        delay = 0.2
        limiter = RateLimiter(delay_seconds=delay)

        limiter.wait()
        start = time.monotonic()
        limiter.wait()
        elapsed = time.monotonic() - start

        assert elapsed >= delay * 0.9, (
            f"Rate limiter waited only {elapsed:.3f}s, expected >= {delay}s"
        )

    def test_no_delay_on_first_call(self) -> None:
        limiter = RateLimiter(delay_seconds=1.0)
        start = time.monotonic()
        limiter.wait()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1


# =====================================================================
# Action Category Mapping Tests
# =====================================================================


class TestActionCategoryMapping:
    @pytest.mark.parametrize(
        "action_type, sub_type, expected",
        [
            (1, "Layup", ActionCategory.FIELD_GOAL_MADE),
            (1, "3PT Jump Shot", ActionCategory.THREE_POINTER_MADE),
            (2, "Layup", ActionCategory.FIELD_GOAL_MISSED),
            (2, "3PT Jump Shot", ActionCategory.THREE_POINTER_MISSED),
            (3, "Free Throw 1 of 2", ActionCategory.FREE_THROW_MADE),
            (3, "Free Throw 1 of 2 Miss", ActionCategory.FREE_THROW_MISSED),
            (4, "Offensive Rebound", ActionCategory.OFFENSIVE_REBOUND),
            (4, "Defensive Rebound", ActionCategory.DEFENSIVE_REBOUND),
            (4, "Team Rebound", ActionCategory.DEADBALL_REBOUND),
            (5, "Bad Pass", ActionCategory.TURNOVER),
            (6, "P.Foul", ActionCategory.PERSONAL_FOUL),
            (6, "Shooting Foul", ActionCategory.SHOOTING_FOUL),
            (6, "Offensive Foul", ActionCategory.OFFENSIVE_FOUL),
            (6, "Technical Foul", ActionCategory.TECHNICAL_FOUL),
            (6, "Flagrant Foul", ActionCategory.FLAGRANT_FOUL),
            (7, "Kicked Ball", ActionCategory.VIOLATION),
            (8, "", ActionCategory.SUBSTITUTION),
            (9, "", ActionCategory.TIMEOUT),
            (10, "", ActionCategory.JUMP_BALL),
            (12, "", ActionCategory.PERIOD_START),
            (13, "", ActionCategory.PERIOD_END),
            (99, "", ActionCategory.OTHER),
        ],
    )
    def test_mapping(
        self,
        action_type: int,
        sub_type: str,
        expected: ActionCategory,
    ) -> None:
        result = ActionCategory.from_raw_action_type(action_type, sub_type)
        assert result == expected

    def test_all_categories_have_unique_values(self) -> None:
        values = [c.value for c in ActionCategory]
        assert len(values) == len(set(values))

    def test_padding_is_last(self) -> None:
        assert ActionCategory.PADDING.value == 31


# =====================================================================
# Fetcher Retry Tests
# =====================================================================


class TestFetcherRetry:
    def test_retry_on_failure(self, mocker) -> None:
        """Fetcher should retry on exceptions with exponential backoff."""
        from fetcher import NBAFetcher

        limiter = RateLimiter(delay_seconds=0.0)
        fetcher = NBAFetcher(
            rate_limiter=limiter,
            max_retries=2,
            backoff_base_seconds=0.1,
        )

        call_count = 0
        expected_df = pd.DataFrame({"GAME_ID": ["0022400001"]})

        def flaky_call():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Simulated 429")
            return expected_df

        result = fetcher._call_with_retry(flaky_call)
        assert call_count == 3
        assert result.equals(expected_df)

    def test_exhausted_retries_raises(self, mocker) -> None:
        """Fetcher should raise FetchError after exhausting retries."""
        from fetcher import FetchError, NBAFetcher

        limiter = RateLimiter(delay_seconds=0.0)
        fetcher = NBAFetcher(
            rate_limiter=limiter,
            max_retries=1,
            backoff_base_seconds=0.1,
        )

        def always_fails():
            raise ConnectionError("Always fails")

        with pytest.raises(FetchError):
            fetcher._call_with_retry(always_fails)
