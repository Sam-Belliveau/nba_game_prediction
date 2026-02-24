"""CLI entry point: fetch an entire NBA season's play-by-play data.

Usage:
    python fetch_season.py --season 2024-25
    python fetch_season.py --season 2024-25 --limit 10
    python fetch_season.py --season 2024-25 --repair
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys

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


def _handle_sigint(signum: int, frame: object) -> None:
    global _INTERRUPTED
    if _INTERRUPTED:
        logger.warning("Force quit")
        sys.exit(1)
    _INTERRUPTED = True
    logger.info("Interrupt received — finishing current game then stopping")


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


def main() -> None:
    signal.signal(signal.SIGINT, _handle_sigint)

    parser = argparse.ArgumentParser(
        description="Fetch NBA season play-by-play data into local cache"
    )
    parser.add_argument(
        "--season",
        type=str,
        required=True,
        help='NBA season identifier, e.g. "2024-25"',
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of games to fetch (for testing)",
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

    config = ETLConfig.from_yaml(args.config)
    cache = GameCache(config.resolved_cache_db_path)
    rate_limiter = RateLimiter(config.request_delay_seconds)
    fetcher = NBAFetcher(
        rate_limiter=rate_limiter,
        max_retries=config.max_retries,
        backoff_base_seconds=config.backoff_base_seconds,
    )
    event_transformer = EventTransformer()

    try:
        # Step 1: Get game IDs for the season (cached)
        if cache.has_season_game_ids(args.season):
            game_ids = cache.get_season_game_ids(args.season)
            logger.info(
                "Loaded %d game IDs for season %s from cache",
                len(game_ids),
                args.season,
            )
        else:
            game_ids = fetcher.fetch_season_game_ids(args.season)
            cache.insert_season_game_ids(args.season, game_ids)
            logger.info(
                "Cached %d game IDs for season %s",
                len(game_ids),
                args.season,
            )

        # Step 2: Filter out already-fetched games
        already_cached = cache.get_cached_game_ids()
        remaining_ids = [gid for gid in game_ids if gid not in already_cached]

        # Step 2b: In repair mode, also re-fetch games with bad metadata
        repair_ids: list[str] = []
        if args.repair:
            repair_ids = cache.get_incomplete_game_ids()
            if repair_ids:
                logger.info(
                    "Repair mode: found %d games with incomplete metadata",
                    len(repair_ids),
                )
                # Delete bad games so they get re-fetched cleanly
                for gid in repair_ids:
                    cache.delete_game(gid)
                # Add them to the fetch list if not already there
                repair_set = set(repair_ids)
                remaining_ids = [
                    gid for gid in remaining_ids if gid not in repair_set
                ] + repair_ids
            else:
                logger.info("Repair mode: no games with incomplete metadata found")

        logger.info(
            "%d/%d games remaining to fetch",
            len(remaining_ids),
            len(game_ids),
        )

        if args.limit is not None:
            remaining_ids = remaining_ids[: args.limit]

        if not remaining_ids:
            logger.info("All games already cached — nothing to do")
            return

        # Step 3: Build metadata lookup
        logger.info("Building game metadata lookup...")
        metadata_lookup = _build_game_metadata_lookup(fetcher, args.season)

        # Step 4: Fetch each game
        fetched_count = 0
        failed_count = 0
        skipped_count = 0

        for game_id in tqdm(remaining_ids, desc="Fetching games", unit="game"):
            if _INTERRUPTED:
                logger.info("Stopping after %d games (interrupted)", fetched_count)
                break

            try:
                meta_dict = metadata_lookup.get(game_id, {})

                # Validate metadata before fetching play-by-play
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
                    season=args.season,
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
            "Done: %d fetched, %d failed, %d skipped (bad metadata), %d total cached",
            fetched_count,
            failed_count,
            skipped_count,
            len(already_cached) + fetched_count - len(repair_ids),
        )

    finally:
        cache.close()


if __name__ == "__main__":
    main()
