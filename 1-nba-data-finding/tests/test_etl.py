"""Tests for the NBA ETL pipeline.

Covers caching deduplication, event transformation clock bounds,
rate limiter timing, API retry logic, action category mapping,
PlayByPlayV3 sub-type mapping, team extraction from descriptions,
free throw shot result inference, and points total carry-forward.
"""

from __future__ import annotations

import asyncio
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
from rate_limiter import AsyncRateLimiter
from schema import (
    ActionCategory,
    GameMetadata,
    Location,
    PlayByPlayEvent,
    REGULATION_MAX_SECONDS,
    ShotResult,
    SubTypeCategory,
)
from transformer import (
    EventTransformer,
    _extract_team_from_desc,
    _parse_clock_to_seconds,
)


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

    def test_score_bug_detection_finds_single_score_regression(
        self, temp_cache: GameCache
    ) -> None:
        """Detection should catch games where only one score drops."""
        meta = GameMetadata(
            game_id="BUG001",
            season="2024-25",
            game_date="2024-10-22",
            home_team_id=1,
            away_team_id=2,
            home_team_abbreviation="AAA",
            away_team_abbreviation="BBB",
            home_score_final=10,
            away_score_final=10,
        )
        events = [
            PlayByPlayEvent(
                game_id="BUG001",
                event_number=1,
                period=1,
                game_clock_seconds=0.0,
                action_category=ActionCategory.FIELD_GOAL_MADE,
                player1_id=0,
                player2_id=0,
                player3_id=0,
                player_name="",
                team_tricode="",
                description="",
                home_score=2,
                away_score=0,
                score_differential=2,
            ),
            PlayByPlayEvent(
                game_id="BUG001",
                event_number=2,
                period=1,
                game_clock_seconds=10.0,
                action_category=ActionCategory.DEFENSIVE_REBOUND,
                player1_id=0,
                player2_id=0,
                player3_id=0,
                player_name="",
                team_tricode="",
                description="",
                # home drops to 0 but away stays — old query missed this
                home_score=0,
                away_score=0,
                score_differential=0,
            ),
            PlayByPlayEvent(
                game_id="BUG001",
                event_number=3,
                period=1,
                game_clock_seconds=20.0,
                action_category=ActionCategory.FIELD_GOAL_MADE,
                player1_id=0,
                player2_id=0,
                player3_id=0,
                player_name="",
                team_tricode="",
                description="",
                home_score=4,
                away_score=2,
                score_differential=2,
            ),
        ]
        temp_cache.insert_game(meta, events)
        bug_ids = temp_cache.get_score_bug_game_ids()
        assert "BUG001" in bug_ids

    def test_score_bug_detection_skips_healthy_game(
        self,
        temp_cache: GameCache,
        sample_metadata: GameMetadata,
        sample_events: list[PlayByPlayEvent],
    ) -> None:
        """A monotonically non-decreasing game should not be flagged."""
        temp_cache.insert_game(sample_metadata, sample_events)
        bug_ids = temp_cache.get_score_bug_game_ids()
        assert "0022400001" not in bug_ids

    def test_repair_makes_scores_monotonic(self, temp_cache: GameCache) -> None:
        """After repair, all scores should be monotonically non-decreasing."""
        meta = GameMetadata(
            game_id="BUG002",
            season="2024-25",
            game_date="2024-10-22",
            home_team_id=1,
            away_team_id=2,
            home_team_abbreviation="AAA",
            away_team_abbreviation="BBB",
            home_score_final=10,
            away_score_final=10,
        )
        events = [
            PlayByPlayEvent(
                game_id="BUG002",
                event_number=1,
                period=1,
                game_clock_seconds=0.0,
                action_category=ActionCategory.FIELD_GOAL_MADE,
                player1_id=0,
                player2_id=0,
                player3_id=0,
                player_name="",
                team_tricode="",
                description="",
                home_score=2,
                away_score=3,
                score_differential=-1,
            ),
            PlayByPlayEvent(
                game_id="BUG002",
                event_number=2,
                period=1,
                game_clock_seconds=10.0,
                action_category=ActionCategory.DEFENSIVE_REBOUND,
                player1_id=0,
                player2_id=0,
                player3_id=0,
                player_name="",
                team_tricode="",
                description="",
                home_score=0,
                away_score=0,
                score_differential=0,
            ),
            PlayByPlayEvent(
                game_id="BUG002",
                event_number=3,
                period=1,
                game_clock_seconds=20.0,
                action_category=ActionCategory.FIELD_GOAL_MADE,
                player1_id=0,
                player2_id=0,
                player3_id=0,
                player_name="",
                team_tricode="",
                description="",
                home_score=5,
                away_score=3,
                score_differential=2,
            ),
        ]
        temp_cache.insert_game(meta, events)

        repaired = temp_cache.repair_score_carry_forward(["BUG002"])
        assert repaired == 1

        fixed = temp_cache.get_events("BUG002")
        for i in range(1, len(fixed)):
            assert fixed[i].home_score >= fixed[i - 1].home_score, (
                f"home_score not monotonic at event {fixed[i].event_number}"
            )
            assert fixed[i].away_score >= fixed[i - 1].away_score, (
                f"away_score not monotonic at event {fixed[i].event_number}"
            )

        # Should no longer be flagged
        assert "BUG002" not in temp_cache.get_score_bug_game_ids()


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

    def test_score_carry_forward_with_zero_sentinels(self) -> None:
        """Old API returns 0 instead of empty for non-scoring events.

        Scores must still carry forward, not reset to 0.
        """
        event_transformer = EventTransformer()
        raw_data = {
            "clock": ["PT12M00.00S", "PT11M50.00S", "PT11M45.00S", "PT11M30.00S"],
            "period": [1, 1, 1, 1],
            "actionType": ["Jump Ball", "Made Shot", "Rebound", "Foul"],
            "subType": ["", "Jump Shot", "Defensive Rebound", "Shooting"],
            # Old API: scoring event has real scores, non-scoring has 0
            "scoreHome": [0, 2, 0, 0],
            "scoreAway": [0, 0, 0, 0],
            "actionNumber": [1, 2, 3, 4],
            "personId": [100, 101, 102, 103],
            "assistPersonId": [0, 0, 0, 0],
            "blockPersonId": [0, 0, 0, 0],
            "description": [
                "Jump Ball",
                "Layup (2 PTS)",
                "Smith REBOUND",
                "Shooting Foul",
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

        # Event 2: Rebound — old API sends 0, should still be 2-0
        assert events[2].home_score == 2, "Score should carry forward, not reset to 0"
        assert events[2].away_score == 0

        # Event 3: Foul — old API sends 0, should still be 2-0
        assert events[3].home_score == 2, "Score should carry forward, not reset to 0"
        assert events[3].away_score == 0


# =====================================================================
# Rate Limiter Tests
# =====================================================================


class TestAsyncRateLimiter:
    @pytest.mark.asyncio
    async def test_delay_enforced(self) -> None:
        """Two consecutive calls should take at least the configured delay."""
        delay = 0.2
        limiter = AsyncRateLimiter(
            delay_seconds=delay,
            rate_limit_base_backoff=30.0,
            max_backoff_seconds=600.0,
        )

        await limiter.wait()
        start = time.monotonic()
        await limiter.wait()
        elapsed = time.monotonic() - start

        assert elapsed >= delay * 0.9, (
            f"Rate limiter waited only {elapsed:.3f}s, expected >= {delay}s"
        )

    @pytest.mark.asyncio
    async def test_no_delay_on_first_call(self) -> None:
        limiter = AsyncRateLimiter(
            delay_seconds=1.0,
            rate_limit_base_backoff=30.0,
            max_backoff_seconds=600.0,
        )
        start = time.monotonic()
        await limiter.wait()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1

    @pytest.mark.asyncio
    async def test_rate_limit_pauses_all_waiters(self) -> None:
        """signal_rate_limit should block all concurrent waiters."""
        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.3,
            max_backoff_seconds=600.0,
        )

        # Trigger a rate limit — should pause for ~0.3s
        start = time.monotonic()
        await limiter.signal_rate_limit()
        elapsed = time.monotonic() - start
        assert elapsed >= 0.25, f"Pause was only {elapsed:.3f}s, expected ~0.3s"

    @pytest.mark.asyncio
    async def test_backoff_doubles_on_consecutive_hits(self) -> None:
        """Consecutive rate limits should double the backoff."""
        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.1,
            max_backoff_seconds=600.0,
        )

        # First hit: 0.1s
        start = time.monotonic()
        await limiter.signal_rate_limit()
        first_pause = time.monotonic() - start

        # Second hit: 0.2s
        start = time.monotonic()
        await limiter.signal_rate_limit()
        second_pause = time.monotonic() - start

        assert second_pause >= first_pause * 1.5, (
            f"Second pause ({second_pause:.3f}s) should be ~2x "
            f"first ({first_pause:.3f}s)"
        )

    @pytest.mark.asyncio
    async def test_success_resets_backoff(self) -> None:
        """signal_success should reset the consecutive counter."""
        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.1,
            max_backoff_seconds=600.0,
        )

        # Hit twice to escalate
        await limiter.signal_rate_limit()
        await limiter.signal_rate_limit()
        assert limiter._consecutive_rate_limits == 2

        limiter.signal_success()
        assert limiter._consecutive_rate_limits == 0

    @pytest.mark.asyncio
    async def test_concurrent_callers_all_wait_for_backoff(self) -> None:
        """All concurrent callers of signal_rate_limit must wait the full backoff."""
        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.3,
            max_backoff_seconds=600.0,
        )

        async def call_signal():
            start = time.monotonic()
            await limiter.signal_rate_limit()
            return time.monotonic() - start

        # Launch 4 concurrent callers — all should wait ~0.3s
        results = await asyncio.gather(
            call_signal(), call_signal(), call_signal(), call_signal()
        )
        for elapsed in results:
            assert elapsed >= 0.25, (
                f"Concurrent caller waited only {elapsed:.3f}s, "
                f"expected >= 0.25s (backoff=0.3s)"
            )

    @pytest.mark.asyncio
    async def test_session_reset_callback_called_once(self) -> None:
        """The session reset callback should fire exactly once per rate-limit."""
        call_count = 0

        def mock_reset():
            nonlocal call_count
            call_count += 1

        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.1,
            max_backoff_seconds=600.0,
            session_reset_callback=mock_reset,
        )

        # 4 concurrent callers — callback should fire exactly once
        await asyncio.gather(
            limiter.signal_rate_limit(),
            limiter.signal_rate_limit(),
            limiter.signal_rate_limit(),
            limiter.signal_rate_limit(),
        )
        assert call_count == 1, f"Expected callback to fire once, got {call_count}"

    @pytest.mark.asyncio
    async def test_recovery_mode_active_after_rate_limit(self) -> None:
        """After a rate limit, recovery mode should be active until success."""
        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.05,
            max_backoff_seconds=600.0,
        )

        assert not limiter._recovery_mode
        await limiter.signal_rate_limit()
        assert limiter._recovery_mode

        limiter.signal_success()
        assert not limiter._recovery_mode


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
    @pytest.mark.asyncio
    async def test_retry_on_failure(self) -> None:
        """Fetcher should retry on exceptions with exponential backoff."""
        from fetcher import NBAFetcher

        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.05,
            max_backoff_seconds=600.0,
        )
        fetcher = NBAFetcher(
            rate_limiter=limiter,
            max_retries=2,
            request_timeout=30,
        )

        call_count = 0
        expected_df = pd.DataFrame({"GAME_ID": ["0022400001"]})

        def flaky_call():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Simulated 429")
            return expected_df

        result = await fetcher._call_with_retry(flaky_call)
        assert call_count == 3
        assert result.equals(expected_df)

    @pytest.mark.asyncio
    async def test_exhausted_retries_raises(self) -> None:
        """Fetcher should raise FetchError after exhausting retries."""
        from fetcher import FetchError, NBAFetcher

        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.05,
            max_backoff_seconds=600.0,
        )
        fetcher = NBAFetcher(
            rate_limiter=limiter,
            max_retries=1,
            request_timeout=30,
        )

        def always_fails():
            raise ConnectionError("Always fails")

        with pytest.raises(FetchError):
            await fetcher._call_with_retry(always_fails)

    @pytest.mark.asyncio
    async def test_hanging_call_times_out(self) -> None:
        """A call that hangs forever should be killed by asyncio.wait_for."""
        from fetcher import FetchError, NBAFetcher

        limiter = AsyncRateLimiter(
            delay_seconds=0.0,
            rate_limit_base_backoff=0.05,
            max_backoff_seconds=0.1,
        )
        fetcher = NBAFetcher(
            rate_limiter=limiter,
            max_retries=1,
            request_timeout=1,  # 1s timeout → wait_for fires at 11s
        )

        def hangs_forever():
            import time as _time

            _time.sleep(60)  # simulate a hung HTTP request

        start = time.monotonic()
        with pytest.raises(FetchError):
            await fetcher._call_with_retry(hangs_forever)
        elapsed = time.monotonic() - start

        # Should fail after ~2 attempts × ~11s timeout, not hang for 60s+
        assert elapsed < 30, (
            f"Hanging call took {elapsed:.1f}s — expected < 30s with timeout=1"
        )


# =====================================================================
# SubTypeCategory Mapping Tests
# =====================================================================


class TestSubTypeCategoryMapping:
    """Test context-aware sub-type mapping from PlayByPlayV3 data."""

    @pytest.mark.parametrize(
        "sub_type,action_type,expected",
        [
            # Rebounds — API sends short strings like "Defensive"
            ("Defensive", "Rebound", SubTypeCategory.REBOUND_DEFENSIVE),
            ("Offensive", "Rebound", SubTypeCategory.REBOUND_OFFENSIVE),
            ("Team", "Rebound", SubTypeCategory.REBOUND_TEAM),
            ("Normal", "Rebound", SubTypeCategory.REBOUND_NORMAL),
            # Timeouts — similarly short
            ("Regular", "Timeout", SubTypeCategory.TIMEOUT_REGULAR),
            ("Mandatory", "Timeout", SubTypeCategory.TIMEOUT_MANDATORY),
            # Fouls — "Offensive" without rebound context → foul
            ("Offensive", "Foul", SubTypeCategory.FOUL_OFFENSIVE),
            ("Shooting", "Foul", SubTypeCategory.FOUL_SHOOTING),
            ("Offensive Charge", "Foul", SubTypeCategory.FOUL_OFFENSIVE_CHARGE),
            # Shots — action_type doesn't matter for detailed subType
            ("Jump Shot", None, SubTypeCategory.JUMP_SHOT),
            ("Driving Layup", "Made Shot", SubTypeCategory.DRIVING_LAYUP),
            ("3PT Jump Shot", "Missed Shot", SubTypeCategory.JUMP_SHOT),
            # Free throws
            ("Free Throw 1 of 2", "Free Throw", SubTypeCategory.FREE_THROW_1_OF_2),
            ("Free Throw 3 of 3", "Free Throw", SubTypeCategory.FREE_THROW_3_OF_3),
            # Long rebound strings still work
            ("Offensive Rebound", None, SubTypeCategory.REBOUND_OFFENSIVE),
            ("Defensive Rebound", None, SubTypeCategory.REBOUND_DEFENSIVE),
            # Empty/None
            ("", None, SubTypeCategory.NONE),
            (None, None, SubTypeCategory.NONE),
            # Unknown
            ("some_unknown_thing", None, SubTypeCategory.UNKNOWN),
        ],
    )
    def test_mapping(
        self,
        sub_type: str | None,
        action_type: str | None,
        expected: SubTypeCategory,
    ) -> None:
        result = SubTypeCategory.from_raw_sub_type(sub_type, action_type)
        assert result == expected, (
            f"from_raw_sub_type({sub_type!r}, {action_type!r}) = {result.name}, expected {expected.name}"
        )

    def test_all_sub_types_have_unique_values(self) -> None:
        values = [c.value for c in SubTypeCategory]
        assert len(values) == len(set(values))

    def test_padding_is_last_sub_type(self) -> None:
        assert SubTypeCategory.PADDING.value == 65


# =====================================================================
# Team Extraction from Description Tests
# =====================================================================


class TestTeamExtractionFromDescription:
    """Test extracting team tricode/ID from event description strings."""

    @pytest.mark.parametrize(
        "description,expected_tri,expected_id",
        [
            ("Hawks Rebound", "ATL", 1610612737),
            ("CELTICS Timeout: Regular (Full 1 Short 0)", "BOS", 1610612738),
            ("Spurs Delay", "SAS", 1610612759),
            ("Trail Blazers Rebound", "POR", 1610612757),
            ("76ers Rebound", "PHI", 1610612755),
            ("Lakers Timeout: Mandatory", "LAL", 1610612747),
            ("Knicks Rebound", "NYK", 1610612752),
            ("Thunder Rebound", "OKC", 1610612760),
            # No match
            ("J. Brown REBOUND (Off:0 Def:1)", "", 0),
            ("", "", 0),
            # City names
            ("Golden State Rebound", "GSW", 1610612744),
        ],
    )
    def test_extract_team(
        self,
        description: str,
        expected_tri: str,
        expected_id: int,
    ) -> None:
        tri, tid = _extract_team_from_desc(description)
        assert tri == expected_tri, (
            f"tricode for {description!r}: got {tri!r}, expected {expected_tri!r}"
        )
        assert tid == expected_id, (
            f"team_id for {description!r}: got {tid}, expected {expected_id}"
        )


# =====================================================================
# ShotResult and Location Enum Tests
# =====================================================================


class TestShotResultAndLocation:
    """Test ShotResult and Location enum parsing."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Made", ShotResult.MADE),
            ("Missed", ShotResult.MISSED),
            ("", ShotResult.NONE),
            (None, ShotResult.NONE),
        ],
    )
    def test_shot_result_from_raw(self, raw, expected) -> None:
        result = ShotResult.from_raw(raw or "")
        assert result == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Home", Location.HOME),
            ("Away", Location.AWAY),
            ("", Location.UNKNOWN),
            (None, Location.UNKNOWN),
        ],
    )
    def test_location_from_raw(self, raw, expected) -> None:
        result = Location.from_raw(raw or "")
        assert result == expected


# =====================================================================
# Transformer PlayByPlayV3 Integration Tests
# =====================================================================


class TestTransformerV3Fields:
    """Test EventTransformer extracts V3 fields correctly."""

    @pytest.fixture
    def transformer(self) -> EventTransformer:
        return EventTransformer()

    def _make_df(self, rows: list[dict]) -> pd.DataFrame:
        """Build a DataFrame with defaults matching PlayByPlayV3 structure."""
        defaults = {
            "actionNumber": 1,
            "clock": "PT12M00.00S",
            "period": 1,
            "actionType": "",
            "subType": "",
            "description": "",
            "personId": 0,
            "teamId": 0,
            "teamTricode": "",
            "playerNameI": "",
            "scoreHome": None,
            "scoreAway": None,
            "shotResult": "",
            "isFieldGoal": 0,
            "shotValue": 0,
            "xLegacy": 0,
            "yLegacy": 0,
            "shotDistance": 0,
            "pointsTotal": None,
            "location": "",
        }
        full_rows = [{**defaults, **r} for r in rows]
        return pd.DataFrame(full_rows)

    def test_free_throw_made_inferred(self, transformer) -> None:
        """Free throws should infer MADE when description doesn't start with MISS."""
        df = self._make_df(
            [
                {
                    "actionType": "Free Throw",
                    "subType": "Free Throw 1 of 2",
                    "description": "Brown Free Throw 1 of 2 (6 PTS)",
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert len(events) == 1
        assert events[0].shot_result == ShotResult.MADE

    def test_free_throw_missed_inferred(self, transformer) -> None:
        """Free throws should infer MISSED when description starts with MISS."""
        df = self._make_df(
            [
                {
                    "actionType": "Free Throw",
                    "subType": "Free Throw 1 of 2",
                    "description": "MISS Brown Free Throw 1 of 2",
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert len(events) == 1
        assert events[0].shot_result == ShotResult.MISSED

    def test_field_goal_shot_result_preserved(self, transformer) -> None:
        """Made/missed shots should use the API shotResult field directly."""
        df = self._make_df(
            [
                {
                    "actionType": "Made Shot",
                    "subType": "Jump Shot",
                    "description": "Brown 20' Jump Shot (2 PTS)",
                    "shotResult": "Made",
                    "isFieldGoal": 1,
                    "shotValue": 2,
                    "xLegacy": 50,
                    "yLegacy": 100,
                    "shotDistance": 20,
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].shot_result == ShotResult.MADE
        assert events[0].is_field_goal == 1
        assert events[0].shot_value == 2
        assert events[0].x_legacy == 50
        assert events[0].y_legacy == 100
        assert events[0].shot_distance == 20

    def test_points_total_carry_forward(self, transformer) -> None:
        """pointsTotal should carry forward from the last scoring event."""
        df = self._make_df(
            [
                {
                    "actionNumber": 1,
                    "actionType": "Made Shot",
                    "subType": "Layup",
                    "description": "Brown Layup (2 PTS)",
                    "pointsTotal": 2,
                    "scoreHome": "2",
                    "scoreAway": "0",
                    "shotResult": "Made",
                },
                {
                    "actionNumber": 2,
                    "actionType": "Rebound",
                    "subType": "Defensive",
                    "description": "Hawks Rebound",
                    # pointsTotal is empty for non-scoring events
                },
                {
                    "actionNumber": 3,
                    "actionType": "Made Shot",
                    "subType": "Jump Shot",
                    "description": "Tatum Jump Shot (5 PTS)",
                    "pointsTotal": 5,
                    "scoreHome": "2",
                    "scoreAway": "3",
                    "shotResult": "Made",
                },
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].points_total == 2
        assert events[1].points_total == 2, "Should carry forward from event 1"
        assert events[2].points_total == 5

    def test_team_extracted_from_description(self, transformer) -> None:
        """Team should be extracted from description when API leaves it empty."""
        df = self._make_df(
            [
                {
                    "actionType": "Rebound",
                    "subType": "Team",
                    "description": "Hawks Rebound",
                    "teamTricode": "",
                    "teamId": 0,
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].team_tricode == "ATL"
        assert events[0].team_id == 1610612737

    def test_timeout_team_extracted(self, transformer) -> None:
        """Timeout team should be extracted from description."""
        df = self._make_df(
            [
                {
                    "actionType": "Timeout",
                    "subType": "Regular",
                    "description": "CELTICS Timeout: Regular (Full 1 Short 0)",
                    "teamTricode": "",
                    "teamId": 0,
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].team_tricode == "BOS"
        assert events[0].team_id == 1610612738
        assert events[0].sub_type_category == SubTypeCategory.TIMEOUT_REGULAR

    def test_rebound_subtype_context_aware(self, transformer) -> None:
        """Rebounds with short subType should map correctly."""
        df = self._make_df(
            [
                {
                    "actionNumber": 1,
                    "actionType": "Rebound",
                    "subType": "Defensive",
                    "description": "Brown REBOUND (Off:0 Def:1)",
                    "teamTricode": "BOS",
                    "teamId": 1610612738,
                },
                {
                    "actionNumber": 2,
                    "actionType": "Rebound",
                    "subType": "Offensive",
                    "description": "Brown REBOUND (Off:1 Def:0)",
                    "teamTricode": "BOS",
                    "teamId": 1610612738,
                },
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].sub_type_category == SubTypeCategory.REBOUND_DEFENSIVE
        assert events[1].sub_type_category == SubTypeCategory.REBOUND_OFFENSIVE

    def test_location_parsed(self, transformer) -> None:
        """Location field should be parsed from raw API value."""
        df = self._make_df(
            [
                {
                    "actionType": "Jump Ball",
                    "description": "Jump Ball",
                    "location": "Home",
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].location == Location.HOME

    def test_team_tricode_preserved_when_present(self, transformer) -> None:
        """When API provides teamTricode, don't override it from description."""
        df = self._make_df(
            [
                {
                    "actionType": "Rebound",
                    "subType": "Defensive",
                    "description": "Brown REBOUND (Off:0 Def:1)",
                    "teamTricode": "BOS",
                    "teamId": 1610612738,
                }
            ]
        )
        events = transformer.transform(df, "TEST001")
        assert events[0].team_tricode == "BOS"
        assert events[0].team_id == 1610612738
