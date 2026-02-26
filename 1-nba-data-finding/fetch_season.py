"""CLI entry point: fetch NBA season play-by-play data.

Usage:
    python fetch_season.py --season 2024-25
    python fetch_season.py --season 2024-25 --limit 10
    python fetch_season.py --season 2024-25 --repair
    python fetch_season.py --all-seasons              # fetch every season backwards
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys

from tqdm import tqdm

from cache import GameCache
from config import ETLConfig
from fetcher import FetchError, NBAFetcher
from rate_limiter import AsyncRateLimiter
from transformer import EventTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_INTERRUPTED = False

# NBA play-by-play data is available from 1996-97 onwards.
EARLIEST_SEASON = "1996-97"


def _handle_sigint(signum: int, frame: object) -> None:
    global _INTERRUPTED
    if _INTERRUPTED:
        logger.warning("Force quit")
        sys.exit(1)
    _INTERRUPTED = True
    logger.info("Interrupt received — finishing inflight games then stopping")


def _generate_seasons_backwards(start_season: str) -> list[str]:
    """Generate NBA season strings from start_season backwards to EARLIEST_SEASON."""
    start_year = int(start_season.split("-")[0])
    earliest_year = int(EARLIEST_SEASON.split("-")[0])

    seasons = []
    for year in range(start_year, earliest_year - 1, -1):
        next_year_short = str((year + 1) % 100).zfill(2)
        seasons.append(f"{year}-{next_year_short}")
    return seasons


def _current_nba_season() -> str:
    """Return the current NBA season string based on the date."""
    import datetime

    now = datetime.datetime.now()
    year = now.year if now.month >= 10 else now.year - 1
    next_year_short = str((year + 1) % 100).zfill(2)
    return f"{year}-{next_year_short}"


async def _build_game_metadata_lookup(
    fetcher: NBAFetcher,
    season: str,
) -> dict[str, dict]:
    """Fetch the LeagueGameFinder table and build a lookup keyed by game_id."""
    import pandas as pd

    df = await fetcher.fetch_game_metadata_from_finder(season)
    lookup: dict[str, dict] = {}

    for game_id, group in df.groupby("GAME_ID"):
        game_id_str = str(game_id)
        meta: dict = {"game_id": game_id_str, "season": season}
        for _, row in group.iterrows():
            matchup = str(row.get("MATCHUP", ""))
            is_home = "vs." in matchup
            if is_home:
                meta["game_date"] = str(row.get("GAME_DATE", ""))
                meta["home_team_id"] = int(row.get("TEAM_ID", 0))
                meta["home_team_abbreviation"] = str(row.get("TEAM_ABBREVIATION", ""))
                meta["home_score_final"] = int(row.get("PTS", 0))
            else:
                meta["away_team_id"] = int(row.get("TEAM_ID", 0))
                meta["away_team_abbreviation"] = str(row.get("TEAM_ABBREVIATION", ""))
                meta["away_score_final"] = int(row.get("PTS", 0))
        lookup[game_id_str] = meta
    return lookup


def _is_metadata_complete(meta: dict) -> bool:
    """Check if game metadata has all required fields populated."""
    return bool(
        meta.get("game_date")
        and meta.get("home_team_abbreviation")
        and meta.get("away_team_abbreviation")
        and meta.get("home_team_id")
        and meta.get("away_team_id")
    )


async def _fetch_single_game(
    game_id: str,
    season: str,
    metadata_lookup: dict[str, dict],
    fetcher: NBAFetcher,
    event_transformer: EventTransformer,
    cache: GameCache,
    cache_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    progress: tqdm,
) -> str:
    """Fetch, transform, and cache a single game. Returns status string.

    Returns one of: 'fetched', 'failed', 'skipped'.
    """
    global _INTERRUPTED
    if _INTERRUPTED:
        return "skipped"

    async with semaphore:
        try:
            meta_dict = metadata_lookup.get(game_id, {})

            if not _is_metadata_complete(meta_dict):
                logger.warning(
                    "Skipping game %s — incomplete metadata "
                    "(date=%r, home=%r, away=%r)",
                    game_id,
                    meta_dict.get("game_date", ""),
                    meta_dict.get("home_team_abbreviation", ""),
                    meta_dict.get("away_team_abbreviation", ""),
                )
                progress.update(1)
                return "skipped"

            raw_df = await fetcher.fetch_play_by_play(game_id)

            # Transform is CPU-bound but fast — run in thread to not block
            events = await asyncio.to_thread(
                event_transformer.transform, raw_df, game_id
            )

            from schema import GameMetadata

            metadata = GameMetadata(
                game_id=game_id,
                season=season,
                game_date=meta_dict.get("game_date", ""),
                home_team_id=meta_dict.get("home_team_id", 0),
                away_team_id=meta_dict.get("away_team_id", 0),
                home_team_abbreviation=meta_dict.get("home_team_abbreviation", ""),
                away_team_abbreviation=meta_dict.get("away_team_abbreviation", ""),
                home_score_final=meta_dict.get("home_score_final", 0),
                away_score_final=meta_dict.get("away_score_final", 0),
            )

            # Serialize cache writes
            async with cache_lock:
                cache.insert_game(metadata, events)

            progress.update(1)
            return "fetched"

        except FetchError as exc:
            logger.error("Failed to fetch game %s: %s", game_id, exc)
            progress.update(1)
            return "failed"


async def _fetch_single_season(
    season: str,
    cache: GameCache,
    fetcher: NBAFetcher,
    event_transformer: EventTransformer,
    max_concurrent: int,
    limit: int | None = None,
    repair: bool = False,
) -> dict[str, int]:
    """Fetch all games for a single season concurrently. Returns counts dict."""
    global _INTERRUPTED

    logger.info("=" * 60)
    logger.info("Starting season %s", season)
    logger.info("=" * 60)

    # Step 1: Get game IDs for the season (cached)
    if cache.has_season_game_ids(season):
        game_ids = cache.get_season_game_ids(season)
        logger.info(
            "Loaded %d game IDs for season %s from cache",
            len(game_ids),
            season,
        )
    else:
        game_ids = await fetcher.fetch_season_game_ids(season)
        cache.insert_season_game_ids(season, game_ids)
        logger.info(
            "Cached %d game IDs for season %s",
            len(game_ids),
            season,
        )

    # Step 2: Filter out already-fetched games
    already_cached = cache.get_cached_game_ids()
    remaining_ids = [gid for gid in game_ids if gid not in already_cached]

    # Step 2b: In repair mode, fix score carry-forward bugs in-place
    # and re-fetch games with bad metadata.
    if repair:
        # Fix score bugs in-place (no re-fetch needed)
        score_bug_ids = cache.get_score_bug_game_ids()
        if score_bug_ids:
            logger.info(
                "Repair mode: fixing %d games with score carry-forward bug in-place",
                len(score_bug_ids),
            )
            repaired = cache.repair_score_carry_forward(score_bug_ids)
            logger.info(
                "Repair mode: repaired scores for %d games",
                repaired,
            )

        # Re-fetch games with incomplete metadata (needs API data)
        incomplete_ids = cache.get_incomplete_game_ids()
        if incomplete_ids:
            logger.info(
                "Repair mode: found %d games with incomplete metadata — will re-fetch",
                len(incomplete_ids),
            )
            for gid in incomplete_ids:
                cache.delete_game(gid)
            repair_set = set(incomplete_ids)
            remaining_ids = [
                gid for gid in remaining_ids if gid not in repair_set
            ] + incomplete_ids

        if not score_bug_ids and not incomplete_ids:
            logger.info("Repair mode: no games need repair")

    logger.info(
        "%d/%d games remaining to fetch for season %s",
        len(remaining_ids),
        len(game_ids),
        season,
    )

    if limit is not None:
        remaining_ids = remaining_ids[:limit]

    if not remaining_ids:
        logger.info("Season %s fully cached — skipping", season)
        return {
            "fetched": 0,
            "failed": 0,
            "skipped": 0,
            "total_games": len(game_ids),
        }

    # Step 3: Build metadata lookup
    logger.info("Building game metadata lookup for %s...", season)
    try:
        metadata_lookup = await _build_game_metadata_lookup(fetcher, season)
    except FetchError as exc:
        logger.error(
            "Could not fetch metadata for season %s — skipping: %s",
            season,
            exc,
        )
        return {
            "fetched": 0,
            "failed": len(remaining_ids),
            "skipped": 0,
            "total_games": len(game_ids),
        }

    # Step 4: Fetch all games concurrently
    semaphore = asyncio.Semaphore(max_concurrent)
    cache_lock = asyncio.Lock()

    progress = tqdm(
        total=len(remaining_ids),
        desc=f"Fetching {season}",
        unit="game",
    )

    tasks = [
        _fetch_single_game(
            game_id=game_id,
            season=season,
            metadata_lookup=metadata_lookup,
            fetcher=fetcher,
            event_transformer=event_transformer,
            cache=cache,
            cache_lock=cache_lock,
            semaphore=semaphore,
            progress=progress,
        )
        for game_id in remaining_ids
    ]

    results = await asyncio.gather(*tasks)
    progress.close()

    fetched_count = results.count("fetched")
    failed_count = results.count("failed")
    skipped_count = results.count("skipped")

    logger.info(
        "Season %s done: %d fetched, %d failed, %d skipped",
        season,
        fetched_count,
        failed_count,
        skipped_count,
    )

    return {
        "fetched": fetched_count,
        "failed": failed_count,
        "skipped": skipped_count,
        "total_games": len(game_ids),
    }


async def async_main(args: argparse.Namespace) -> None:
    """Async entry point driven by main()."""
    global _INTERRUPTED

    config = ETLConfig.from_yaml(args.config)
    cache = GameCache(config.resolved_cache_db_path)

    rate_limiter = AsyncRateLimiter(
        delay_seconds=config.request_delay_seconds,
        rate_limit_base_backoff=config.rate_limit_base_backoff_seconds,
        max_backoff_seconds=config.max_backoff_seconds,
    )
    fetcher = NBAFetcher(
        rate_limiter=rate_limiter,
        max_retries=config.max_retries,
        request_timeout=config.request_timeout,
    )
    # Wire session reset so the rate limiter resets the HTTP session
    # exactly once per rate-limit event (before the backoff sleep).
    rate_limiter._session_reset_callback = fetcher._reset_session
    event_transformer = EventTransformer()

    # Build the list of seasons to process
    if args.all_seasons:
        current = _current_nba_season()
        seasons = _generate_seasons_backwards(current)
        logger.info(
            "All-seasons mode: %d seasons from %s to %s",
            len(seasons),
            seasons[0],
            seasons[-1],
        )
    else:
        seasons = [args.season]

    try:
        total_fetched = 0
        total_failed = 0
        total_skipped = 0
        seasons_completed = 0

        for season in seasons:
            if _INTERRUPTED:
                logger.info("Interrupted — stopping before season %s", season)
                break

            result = await _fetch_single_season(
                season=season,
                cache=cache,
                fetcher=fetcher,
                event_transformer=event_transformer,
                max_concurrent=config.max_concurrent_requests,
                limit=args.limit,
                repair=args.repair,
            )
            total_fetched += result["fetched"]
            total_failed += result["failed"]
            total_skipped += result["skipped"]
            seasons_completed += 1

        logger.info("=" * 60)
        logger.info(
            "All done: %d seasons processed, %d games fetched, %d failed, %d skipped",
            seasons_completed,
            total_fetched,
            total_failed,
            total_skipped,
        )
        logger.info("=" * 60)

    finally:
        cache.close()


def main() -> None:
    global _INTERRUPTED
    signal.signal(signal.SIGINT, _handle_sigint)

    parser = argparse.ArgumentParser(
        description="Fetch NBA season play-by-play data into local cache"
    )
    parser.add_argument(
        "--season",
        type=str,
        default=None,
        help='NBA season identifier, e.g. "2024-25"',
    )
    parser.add_argument(
        "--all-seasons",
        action="store_true",
        help="Fetch every season backwards from current to 1996-97",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of games to fetch per season (for testing)",
    )
    parser.add_argument(
        "--repair",
        action="store_true",
        help="Re-fetch games with incomplete metadata or broken scores (old API bug)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (defaults to project root)",
    )
    args = parser.parse_args()

    if not args.all_seasons and not args.season:
        parser.error("either --season or --all-seasons is required")

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
