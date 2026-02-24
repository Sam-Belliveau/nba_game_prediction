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
            player_name="A. Horford",
            team_tricode="BOS",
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
            player_name="J. Brown",
            team_tricode="BOS",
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
            "actionType": ["Jump Ball", "Made Shot", "Made Shot"],
            "subType": ["", "", ""],
            "scoreHome": ["", "50", "100"],
            "scoreAway": ["", "48", "98"],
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
            "actionType": [None],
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

    def test_score_carry_forward(self) -> None:
        """Non-scoring events should inherit the last known score."""
        event_transformer = EventTransformer()
        raw_data = {
            "clock": ["PT12M00.00S", "PT11M50.00S", "PT11M45.00S", "PT11M30.00S"],
            "period": [1, 1, 1, 1],
            "actionType": ["Jump Ball", "Made Shot", "Rebound", "Made Shot"],
            "subType": ["", "Jump Shot", "Defensive Rebound", "Jump Shot"],
            "scoreHome": ["", "2", "", "4"],
            "scoreAway": ["", "0", "", "0"],
            "actionNumber": [1, 2, 3, 4],
            "personId": [100, 101, 102, 103],
            "assistPersonId": [0, 0, 0, 0],
            "blockPersonId": [0, 0, 0, 0],
            "description": [
                "Jump Ball",
                "Layup (2 PTS)",
                "Smith REBOUND",
                "Dunk (4 PTS)",
            ],
        }
        raw_df = pd.DataFrame(raw_data)
        events = event_transformer.transform(raw_df, "0022400001")

        # Event 0: Jump Ball — score starts at 0-0
        assert events[0].home_score == 0
        assert events[0].away_score == 0

        # Event 1: Made Shot — score goes to 2-0
        assert events[1].home_score == 2
        assert events[1].away_score == 0

        # Event 2: Rebound — no score in API, should carry forward 2-0
        assert events[2].home_score == 2
        assert events[2].away_score == 0

        # Event 3: Made Shot — score goes to 4-0
        assert events[3].home_score == 4
        assert events[3].away_score == 0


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
        "action_type, sub_type, description, expected",
        [
            (
                "Made Shot",
                "Layup",
                "Brown Layup (2 PTS)",
                ActionCategory.FIELD_GOAL_MADE,
            ),
            (
                "Made Shot",
                "3PT Jump Shot",
                "Brown 3PT (3 PTS)",
                ActionCategory.THREE_POINTER_MADE,
            ),
            (
                "Missed Shot",
                "Layup",
                "MISS Brown Layup",
                ActionCategory.FIELD_GOAL_MISSED,
            ),
            (
                "Missed Shot",
                "3PT Jump Shot",
                "MISS Brown 3PT",
                ActionCategory.THREE_POINTER_MISSED,
            ),
            (
                "Free Throw",
                "Free Throw 1 of 2",
                "Brown Free Throw 1 of 2 (6 PTS)",
                ActionCategory.FREE_THROW_MADE,
            ),
            (
                "Free Throw",
                "Free Throw 1 of 2",
                "MISS Brown Free Throw 1 of 2",
                ActionCategory.FREE_THROW_MISSED,
            ),
            ("Rebound", "Offensive Rebound", "", ActionCategory.OFFENSIVE_REBOUND),
            ("Rebound", "Defensive Rebound", "", ActionCategory.DEFENSIVE_REBOUND),
            ("Rebound", "Team Rebound", "", ActionCategory.DEADBALL_REBOUND),
            ("Turnover", "Bad Pass", "", ActionCategory.TURNOVER),
            ("Foul", "P.Foul", "", ActionCategory.PERSONAL_FOUL),
            ("Foul", "Shooting Foul", "", ActionCategory.SHOOTING_FOUL),
            ("Foul", "Offensive Foul", "", ActionCategory.OFFENSIVE_FOUL),
            ("Foul", "Technical Foul", "", ActionCategory.TECHNICAL_FOUL),
            ("Foul", "Flagrant Foul", "", ActionCategory.FLAGRANT_FOUL),
            ("Violation", "Kicked Ball", "", ActionCategory.VIOLATION),
            ("Substitution", "", "", ActionCategory.SUBSTITUTION),
            ("Timeout", "", "", ActionCategory.TIMEOUT),
            ("Jump Ball", "", "", ActionCategory.JUMP_BALL),
            ("period", "start", "", ActionCategory.PERIOD_START),
            ("period", "end", "", ActionCategory.PERIOD_END),
            ("Instant Replay", "", "", ActionCategory.INSTANT_REPLAY),
            ("unknown_type", "", "", ActionCategory.OTHER),
        ],
    )
    def test_mapping(
        self,
        action_type: str,
        sub_type: str,
        description: str,
        expected: ActionCategory,
    ) -> None:
        result = ActionCategory.from_raw_action_type(action_type, sub_type, description)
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
