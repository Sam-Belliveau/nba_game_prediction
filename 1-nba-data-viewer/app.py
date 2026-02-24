"""NBA Data Viewer — lightweight Flask app for browsing the SQLite cache.

Launch:
    cd 1-nba-data-viewer && python app.py

Then open http://127.0.0.1:5050 in your browser.
"""

from __future__ import annotations

import pathlib
import sqlite3

from flask import Flask, jsonify, render_template, request

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DB_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "nba_cache.db"
PORT = 5050

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Database helpers (read-only)
# ---------------------------------------------------------------------------


def _get_db() -> sqlite3.Connection:
    """Open the database in read-only mode so we never interfere with the fetcher."""
    uri = f"file:{DB_PATH}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Page route
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------


@app.route("/api/overview")
def api_overview():
    db = _get_db()
    try:
        total_games = db.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        total_events = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        seasons = db.execute(
            "SELECT DISTINCT season FROM games ORDER BY season"
        ).fetchall()
        season_list = [r[0] for r in seasons]

        # Per-season breakdown
        season_stats = []
        for s in season_list:
            g = db.execute(
                "SELECT COUNT(*) FROM games WHERE season = ?", (s,)
            ).fetchone()[0]
            season_stats.append({"season": s, "games": g})

        return jsonify(
            {
                "total_games": total_games,
                "total_events": total_events,
                "total_seasons": len(season_list),
                "seasons": season_list,
                "season_stats": season_stats,
            }
        )
    finally:
        db.close()


@app.route("/api/seasons")
def api_seasons():
    db = _get_db()
    try:
        rows = db.execute(
            "SELECT DISTINCT season FROM games ORDER BY season"
        ).fetchall()
        return jsonify([r[0] for r in rows])
    finally:
        db.close()


@app.route("/api/seasons/<season>/games")
def api_season_games(season: str):
    db = _get_db()
    try:
        rows = db.execute(
            """
            SELECT game_id, game_date, home_team_abbr, away_team_abbr,
                   home_score_final, away_score_final
            FROM games
            WHERE season = ?
            ORDER BY game_date, game_id
            """,
            (season,),
        ).fetchall()
        games = [
            {
                "game_id": r["game_id"],
                "game_date": r["game_date"],
                "home_team": r["home_team_abbr"],
                "away_team": r["away_team_abbr"],
                "home_score": r["home_score_final"],
                "away_score": r["away_score_final"],
            }
            for r in rows
        ]
        return jsonify({"season": season, "count": len(games), "games": games})
    finally:
        db.close()


@app.route("/api/games/<game_id>")
def api_game_detail(game_id: str):
    db = _get_db()
    try:
        meta = db.execute(
            """
            SELECT game_id, season, game_date,
                   home_team_abbr, away_team_abbr,
                   home_team_id, away_team_id,
                   home_score_final, away_score_final
            FROM games WHERE game_id = ?
            """,
            (game_id,),
        ).fetchone()
        if meta is None:
            return jsonify({"error": "Game not found"}), 404

        event_count = db.execute(
            "SELECT COUNT(*) FROM events WHERE game_id = ?", (game_id,)
        ).fetchone()[0]

        return jsonify(
            {
                "game_id": meta["game_id"],
                "season": meta["season"],
                "game_date": meta["game_date"],
                "home_team": meta["home_team_abbr"],
                "away_team": meta["away_team_abbr"],
                "home_team_id": meta["home_team_id"],
                "away_team_id": meta["away_team_id"],
                "home_score": meta["home_score_final"],
                "away_score": meta["away_score_final"],
                "event_count": event_count,
            }
        )
    finally:
        db.close()


@app.route("/api/games/<game_id>/events")
def api_game_events(game_id: str):
    page = request.args.get("page", 1, type=int)
    per_page = request.args.get("per_page", 50, type=int)
    per_page = min(per_page, 200)  # cap
    offset = (page - 1) * per_page

    db = _get_db()
    try:
        total = db.execute(
            "SELECT COUNT(*) FROM events WHERE game_id = ?", (game_id,)
        ).fetchone()[0]

        rows = db.execute(
            """
            SELECT event_number, period, game_clock_seconds,
                   action_category, player1_id, player2_id, player3_id,
                   player_name, team_tricode,
                   home_score, away_score, score_differential, description,
                   sub_type_category, team_id, shot_result, is_field_goal,
                   shot_value, x_legacy, y_legacy, shot_distance,
                   points_total, location
            FROM events
            WHERE game_id = ?
            ORDER BY event_number
            LIMIT ? OFFSET ?
            """,
            (game_id, per_page, offset),
        ).fetchall()

        events = [
            {
                "event_number": r["event_number"],
                "period": r["period"],
                "clock": r["game_clock_seconds"],
                "action": r["action_category"],
                "player1_id": r["player1_id"],
                "player2_id": r["player2_id"],
                "player3_id": r["player3_id"],
                "player_name": r["player_name"],
                "team": r["team_tricode"],
                "home_score": r["home_score"],
                "away_score": r["away_score"],
                "diff": r["score_differential"],
                "description": r["description"],
                "sub_type": r["sub_type_category"],
                "team_id": r["team_id"],
                "shot_result": r["shot_result"],
                "is_field_goal": r["is_field_goal"],
                "shot_value": r["shot_value"],
                "x": r["x_legacy"],
                "y": r["y_legacy"],
                "shot_distance": r["shot_distance"],
                "points_total": r["points_total"],
                "location": r["location"],
            }
            for r in rows
        ]

        return jsonify(
            {
                "game_id": game_id,
                "page": page,
                "per_page": per_page,
                "total": total,
                "total_pages": (total + per_page - 1) // per_page,
                "events": events,
            }
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not DB_PATH.exists():
        print(f"ERROR: database not found at {DB_PATH}")
        print(
            "Run the fetcher first:  python 1-nba-data-finding/fetch_season.py --season 2024-25"
        )
        raise SystemExit(1)
    print(f"Opening database: {DB_PATH}")
    print(f"Starting server at http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=True)
