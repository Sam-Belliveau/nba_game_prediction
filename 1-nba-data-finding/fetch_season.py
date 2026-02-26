"""CLI entry point: fetch NBA season play-by-play data.

Usage:
    python fetch_season.py --season 2024-25
    python fetch_season.py --season 2024-25 --limit 10
    python fetch_season.py --season 2024-25 --repair
    python fetch_season.py --all-seasons              # fetch every season backwards
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time

from tqdm import tqdm

from cache import GameCache
from config import ETLConfig
from fetcher import FetchError, NBAFetcher
from rate_limiter import RateLimiter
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
    logger.info("Interrupt received — finishing current game then stopping")


def _generate_seasons_backwards(start_season: str) -> list[str]:
    """Generate NBA season strings from start_season backwards to EARLIEST_SEASON.

    E.g. "2024-25" → ["2024-25", "2023-24", ..., "1996-97"]
    """
    start_year = int(start_season.split("-")[0])
    earliest_year = int(EARLIEST_SEASON.split("-")[0])

    seasons = []
    for year in range(start_year, earliest_year - 1, -1):
        next_year_short = str((year + 1) % 100).zfill(2)
        seasons.append(f"{year}-{next_year_short}")
    return seasons


def _current_nba_season() -> str:
    """Return the current NBA season string based on the date.

    NBA seasons start in October, so months Oct-Dec belong to the season
    that starts that year; Jan-Sep belong to the season that started last year.
    """
    import datetime

    now = datetime.datetime.now()
    year = now.year if now.month >= 10 else now.year - 1
    next_year_short = str((year + 1) % 100).zfill(2)
    return f"{year}-{next_year_short}"


def _build_game_metadata_lookup(
    fetcher: NBAFetcher,
    season: str,
) -> dict[str, dict]:
    """Fetch the LeagueGameFinder table and build a lookup keyed by game_id.

    Each game appears twice (once per team). We merge the two rows to get
    both home and away info.
    """
    import pandas as pd

    df = fetcher.fetch_game_metadata_from_finder(season)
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


def _fetch_single_season(
    season: str,
    cache: GameCache,
    fetcher: NBAFetcher,
    event_transformer: EventTransformer,
    limit: int | None = None,
    repair: bool = False,
) -> dict[str, int]:
    """Fetch all games for a single season. Returns counts dict.

    Returns:
        {"fetched": N, "failed": N, "skipped": N, "total_games": N}
    """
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
        game_ids = fetcher.fetch_season_game_ids(season)
        cache.insert_season_game_ids(season, game_ids)
        logger.info(
            "Cached %d game IDs for season %s",
            len(game_ids),
            season,
        )

    # Step 2: Filter out already-fetched games
    already_cached = cache.get_cached_game_ids()
    remaining_ids = [gid for gid in game_ids if gid not in already_cached]

    # Step 2b: In repair mode, also re-fetch games with bad metadata
    repair_ids: list[str] = []
    if repair:
        repair_ids = cache.get_incomplete_game_ids()
        if repair_ids:
            logger.info(
                "Repair mode: found %d games with incomplete metadata",
                len(repair_ids),
            )
            for gid in repair_ids:
                cache.delete_game(gid)
            repair_set = set(repair_ids)
            remaining_ids = [
                gid for gid in remaining_ids if gid not in repair_set
            ] + repair_ids
        else:
            logger.info("Repair mode: no games with incomplete metadata found")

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
        metadata_lookup = _build_game_metadata_lookup(fetcher, season)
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

    # Step 4: Fetch each game
    fetched_count = 0
    failed_count = 0
    skipped_count = 0

    for game_id in tqdm(remaining_ids, desc=f"Fetching {season}", unit="game"):
        if _INTERRUPTED:
            logger.info("Stopping after %d games (interrupted)", fetched_count)
            break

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
                skipped_count += 1
                continue

            raw_df = fetcher.fetch_play_by_play(game_id)
            events = event_transformer.transform(raw_df, game_id)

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
            cache.insert_game(metadata, events)
            fetched_count += 1

        except FetchError as exc:
            logger.error("Failed to fetch game %s: %s", game_id, exc)
            failed_count += 1
            continue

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
        help="Re-fetch games with incomplete metadata (missing date, team, or score)",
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

    config = ETLConfig.from_yaml(args.config)
    cache = GameCache(config.resolved_cache_db_path)

    # Use infinite patience for --all-seasons (overnight runs)
    use_patience = args.all_seasons
    rate_limiter = RateLimiter(config.request_delay_seconds)
    fetcher = NBAFetcher(
        rate_limiter=rate_limiter,
        max_retries=config.max_retries,
        backoff_base_seconds=config.backoff_base_seconds,
        infinite_patience=use_patience,
        max_backoff_seconds=config.max_backoff_seconds,
        request_timeout=config.request_timeout,
    )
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

            result = _fetch_single_season(
                season=season,
                cache=cache,
                fetcher=fetcher,
                event_transformer=event_transformer,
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


if __name__ == "__main__":
    main()
