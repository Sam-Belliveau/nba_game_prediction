"""SQLite caching layer for NBA play-by-play data.

Guarantees that we never re-fetch a game from the API. Also caches
the list of game IDs for each season to avoid redundant LeagueGameFinder calls.
"""

from __future__ import annotations

import sqlite3
import pathlib
from contextlib import contextmanager
from typing import Generator

from schema import (
    ActionCategory,
    Location,
    PlayByPlayEvent,
    GameMetadata,
    ShotResult,
    SubTypeCategory,
)


class GameCache:
    """Persistent cache backed by a single SQLite file."""

    def __init__(self, db_path: pathlib.Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self._db_path))
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._create_tables()
        self._migrate_add_v3_columns()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._connection.close()

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Cursor, None, None]:
        cursor = self._connection.cursor()
        try:
            cursor.execute("BEGIN")
            yield cursor
            self._connection.commit()
        except Exception:
            self._connection.rollback()
            raise

    # ------------------------------------------------------------------
    # Table setup
    # ------------------------------------------------------------------

    def _create_tables(self) -> None:
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS games (
                game_id         TEXT PRIMARY KEY,
                season          TEXT NOT NULL,
                game_date       TEXT NOT NULL,
                home_team_id    INTEGER NOT NULL,
                away_team_id    INTEGER NOT NULL,
                home_team_abbr  TEXT NOT NULL,
                away_team_abbr  TEXT NOT NULL,
                home_score_final INTEGER NOT NULL DEFAULT 0,
                away_score_final INTEGER NOT NULL DEFAULT 0,
                fetched_at      TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS events (
                game_id             TEXT NOT NULL,
                event_number        INTEGER NOT NULL,
                period              INTEGER NOT NULL,
                game_clock_seconds  REAL NOT NULL,
                action_category     INTEGER NOT NULL,
                player1_id          INTEGER NOT NULL DEFAULT 0,
                player2_id          INTEGER NOT NULL DEFAULT 0,
                player3_id          INTEGER NOT NULL DEFAULT 0,
                player_name         TEXT NOT NULL DEFAULT '',
                team_tricode        TEXT NOT NULL DEFAULT '',
                home_score          INTEGER NOT NULL DEFAULT 0,
                away_score          INTEGER NOT NULL DEFAULT 0,
                score_differential  INTEGER NOT NULL DEFAULT 0,
                description         TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (game_id, event_number),
                FOREIGN KEY (game_id) REFERENCES games(game_id)
            );

            CREATE TABLE IF NOT EXISTS season_game_ids (
                season   TEXT NOT NULL,
                game_id  TEXT NOT NULL,
                PRIMARY KEY (season, game_id)
            );
            """
        )

    def _migrate_add_v3_columns(self) -> None:
        """Add PlayByPlayV3 columns if they don't already exist.

        Uses ALTER TABLE ADD COLUMN so existing data is preserved with defaults.
        """
        new_columns = [
            ("sub_type_category", "INTEGER NOT NULL DEFAULT 0"),
            ("team_id", "INTEGER NOT NULL DEFAULT 0"),
            ("shot_result", "INTEGER NOT NULL DEFAULT 0"),
            ("is_field_goal", "INTEGER NOT NULL DEFAULT 0"),
            ("shot_value", "INTEGER NOT NULL DEFAULT 0"),
            ("x_legacy", "INTEGER NOT NULL DEFAULT 0"),
            ("y_legacy", "INTEGER NOT NULL DEFAULT 0"),
            ("shot_distance", "INTEGER NOT NULL DEFAULT 0"),
            ("points_total", "INTEGER NOT NULL DEFAULT 0"),
            ("location", "INTEGER NOT NULL DEFAULT 0"),
        ]
        existing = {
            row[1]
            for row in self._connection.execute("PRAGMA table_info(events)").fetchall()
        }
        for col_name, col_def in new_columns:
            if col_name not in existing:
                self._connection.execute(
                    f"ALTER TABLE events ADD COLUMN {col_name} {col_def}"
                )
        self._connection.commit()

    # ------------------------------------------------------------------
    # Season-level game ID cache
    # ------------------------------------------------------------------

    def has_season_game_ids(self, season: str) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM season_game_ids WHERE season = ? LIMIT 1",
            (season,),
        ).fetchone()
        return row is not None

    def get_season_game_ids(self, season: str) -> list[str]:
        rows = self._connection.execute(
            "SELECT game_id FROM season_game_ids WHERE season = ? ORDER BY game_id",
            (season,),
        ).fetchall()
        return [r[0] for r in rows]

    def insert_season_game_ids(self, season: str, game_ids: list[str]) -> None:
        with self._transaction() as cursor:
            cursor.executemany(
                "INSERT OR IGNORE INTO season_game_ids (season, game_id) VALUES (?, ?)",
                [(season, gid) for gid in game_ids],
            )

    # ------------------------------------------------------------------
    # Game-level cache
    # ------------------------------------------------------------------

    def has_game(self, game_id: str) -> bool:
        row = self._connection.execute(
            "SELECT 1 FROM games WHERE game_id = ?", (game_id,)
        ).fetchone()
        return row is not None

    def insert_game(
        self,
        metadata: GameMetadata,
        events: list[PlayByPlayEvent],
    ) -> None:
        """Atomically insert a game and all its events."""
        with self._transaction() as cursor:
            cursor.execute(
                """
                INSERT OR IGNORE INTO games
                    (game_id, season, game_date, home_team_id, away_team_id,
                     home_team_abbr, away_team_abbr, home_score_final, away_score_final)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.game_id,
                    metadata.season,
                    metadata.game_date,
                    metadata.home_team_id,
                    metadata.away_team_id,
                    metadata.home_team_abbreviation,
                    metadata.away_team_abbreviation,
                    metadata.home_score_final,
                    metadata.away_score_final,
                ),
            )
            cursor.executemany(
                """
                INSERT OR IGNORE INTO events
                    (game_id, event_number, period, game_clock_seconds,
                     action_category, player1_id, player2_id, player3_id,
                     player_name, team_tricode,
                     home_score, away_score, score_differential, description,
                     sub_type_category, team_id, shot_result, is_field_goal,
                     shot_value, x_legacy, y_legacy, shot_distance,
                     points_total, location)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e.game_id,
                        e.event_number,
                        e.period,
                        e.game_clock_seconds,
                        e.action_category.value,
                        e.player1_id,
                        e.player2_id,
                        e.player3_id,
                        e.player_name,
                        e.team_tricode,
                        e.home_score,
                        e.away_score,
                        e.score_differential,
                        e.description,
                        e.sub_type_category.value,
                        e.team_id,
                        e.shot_result.value,
                        e.is_field_goal,
                        e.shot_value,
                        e.x_legacy,
                        e.y_legacy,
                        e.shot_distance,
                        e.points_total,
                        e.location.value,
                    )
                    for e in events
                ],
            )

    def get_cached_game_ids(self) -> set[str]:
        rows = self._connection.execute("SELECT game_id FROM games").fetchall()
        return {r[0] for r in rows}

    def get_events(self, game_id: str) -> list[PlayByPlayEvent]:
        rows = self._connection.execute(
            """
            SELECT game_id, event_number, period, game_clock_seconds,
                   action_category, player1_id, player2_id, player3_id,
                   player_name, team_tricode,
                   home_score, away_score, score_differential, description,
                   sub_type_category, team_id, shot_result, is_field_goal,
                   shot_value, x_legacy, y_legacy, shot_distance,
                   points_total, location
            FROM events
            WHERE game_id = ?
            ORDER BY event_number
            """,
            (game_id,),
        ).fetchall()
        return [
            PlayByPlayEvent(
                game_id=r[0],
                event_number=r[1],
                period=r[2],
                game_clock_seconds=r[3],
                action_category=ActionCategory(r[4]),
                player1_id=r[5],
                player2_id=r[6],
                player3_id=r[7],
                player_name=r[8],
                team_tricode=r[9],
                home_score=r[10],
                away_score=r[11],
                score_differential=r[12],
                description=r[13],
                sub_type_category=SubTypeCategory(r[14]),
                team_id=r[15],
                shot_result=ShotResult(r[16]),
                is_field_goal=r[17],
                shot_value=r[18],
                x_legacy=r[19],
                y_legacy=r[20],
                shot_distance=r[21],
                points_total=r[22],
                location=Location(r[23]),
            )
            for r in rows
        ]

    def get_game_metadata(self, game_id: str) -> GameMetadata | None:
        row = self._connection.execute(
            """
            SELECT game_id, season, game_date, home_team_id, away_team_id,
                   home_team_abbr, away_team_abbr, home_score_final, away_score_final
            FROM games WHERE game_id = ?
            """,
            (game_id,),
        ).fetchone()
        if row is None:
            return None
        return GameMetadata(
            game_id=row[0],
            season=row[1],
            game_date=row[2],
            home_team_id=row[3],
            away_team_id=row[4],
            home_team_abbreviation=row[5],
            away_team_abbreviation=row[6],
            home_score_final=row[7],
            away_score_final=row[8],
        )

    def get_incomplete_game_ids(self) -> list[str]:
        """Return game IDs that have missing/incomplete metadata.

        A game is considered incomplete if it has an empty date, empty
        home or away team abbreviation, or zero home_team_id.
        """
        rows = self._connection.execute(
            """
            SELECT game_id FROM games
            WHERE game_date = ''
               OR home_team_abbr = ''
               OR away_team_abbr = ''
               OR home_team_id = 0
            """
        ).fetchall()
        return [r[0] for r in rows]

    def get_score_bug_game_ids(self) -> list[str]:
        """Return game IDs where scores are not monotonically non-decreasing.

        Detects any game where ``home_score`` or ``away_score`` ever
        decreases between consecutive events (ordered by event_number).
        This catches the old-API bug (scores resetting to 0) as well as
        any other score regression.
        """
        rows = self._connection.execute(
            """
            SELECT DISTINCT game_id
            FROM (
                SELECT game_id,
                       home_score,
                       away_score,
                       LAG(home_score) OVER (
                           PARTITION BY game_id ORDER BY event_number
                       ) AS prev_home,
                       LAG(away_score) OVER (
                           PARTITION BY game_id ORDER BY event_number
                       ) AS prev_away
                FROM events
            )
            WHERE prev_home IS NOT NULL
              AND (home_score < prev_home OR away_score < prev_away)
            """
        ).fetchall()
        return [r[0] for r in rows]

    def repair_score_carry_forward(self, game_ids: list[str]) -> int:
        """Fix score carry-forward in-place for the given games.

        Recomputes ``home_score``, ``away_score``, and
        ``score_differential`` by walking each game's events in order
        and carrying forward the last non-zero score.  No API re-fetch
        is needed — the scoring events already have correct values.

        Returns the number of games repaired.
        """
        repaired = 0
        for game_id in game_ids:
            rows = self._connection.execute(
                """
                SELECT event_number, home_score, away_score
                FROM events
                WHERE game_id = ?
                ORDER BY event_number
                """,
                (game_id,),
            ).fetchall()

            if not rows:
                continue

            running_home = 0
            running_away = 0
            updates: list[tuple[int, int, int, str, int]] = []

            for event_number, home_score, away_score in rows:
                # Only accept a score if it's higher than what we've
                # seen (scores are monotonically non-decreasing).
                if home_score > running_home:
                    running_home = home_score
                if away_score > running_away:
                    running_away = away_score

                if home_score != running_home or away_score != running_away:
                    updates.append(
                        (
                            running_home,
                            running_away,
                            running_home - running_away,
                            game_id,
                            event_number,
                        )
                    )

            if updates:
                with self._transaction() as cursor:
                    cursor.executemany(
                        """
                        UPDATE events
                        SET home_score = ?,
                            away_score = ?,
                            score_differential = ?
                        WHERE game_id = ? AND event_number = ?
                        """,
                        updates,
                    )
                repaired += 1

        return repaired

    def delete_game(self, game_id: str) -> None:
        """Delete a game and all its events from the cache.

        Used by --repair to allow re-fetching games with bad metadata.
        """
        with self._transaction() as conn:
            conn.execute("DELETE FROM events WHERE game_id = ?", (game_id,))
            conn.execute("DELETE FROM games WHERE game_id = ?", (game_id,))
