"""The daily job: refresh results, predict today's games before they start, grade past predictions.

Usage:
    python -m nhlpred.daily              # the real run: appends to live/predictions.csv
    python -m nhlpred.daily --dry-run    # show what would be predicted, store nothing

What one run does:
    1. Refreshes the season in progress (everything since 2015-16 if the database is new).
    2. Rebuilds the ratings from every finished game. It takes well under a second, so
       nothing is saved between runs and there is no saved state to go stale.
    3. Predicts each of today's games (Eastern date) that starts at least 10 minutes from
       now. A game that has started is skipped and reported, never predicted. A game is
       also held while either team's game from the day before has no final score, so
       a back-to-back is never predicted from ratings missing last night's result.
    4. Appends the new predictions to the log. A game that already has a prediction from
       a model is left alone, so the job can run several times a day.
    5. Grades stored predictions against finished games and writes the running record.

There is deliberately no option to set the date or the time. The clock is the only
thing that says a prediction came before the game, so the command line cannot move it.
Tests pass a fake clock to run() instead.

GitHub Actions is the only place that should run this without --dry-run. Two writers
would produce two different logs.
"""

import argparse
import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from nhlpred import DB_PATH, RAW_DIR
from nhlpred.clock import EASTERN, eastern_date, format_utc, parse_utc, utc_now
from nhlpred.db import connect, load_completed_games
from nhlpred.elo import model_version, run_elo
from nhlpred.evaluate import evaluate, format_results, is_scored
from nhlpred.games import ScheduleSource, season_id
from nhlpred.ingest import DEFAULT_FIRST_SEASON, current_season_start_year, pull_season
from nhlpred.nhl_api import NHLClient
from nhlpred.predictions import (
    PREDICTIONS_PATH, TRACK_RECORD_PATH, append_predictions, read_predictions,
)

# A game must be at least this far away to be predicted. The job then has time to finish
# and push its commit before puck drop, and that commit is the public proof of timing.
MIN_LEAD = timedelta(minutes=10)

# The live record started in this season. Its baseline constant comes from the seasons before.
LIVE_FIRST_SEASON = 20262027

DEFAULT_MODELS = ("elo",)
HEADLINE_MODEL = "elo"      # the model the web page shows first
RECENT_GAMES = 15           # how many graded predictions the page lists


# --- step 1: results ----------------------------------------------------------------

def refresh_games(
    conn: sqlite3.Connection, client: ScheduleSource, today: date,
    first_season: int = DEFAULT_FIRST_SEASON,
) -> int:
    """Pull the season in progress, or every season if the history is not there yet.

    Elo needs the whole history. A database holding only this season would still give
    ratings and probabilities, just wrong ones, so the history is checked, not assumed.
    """
    current = current_season_start_year(today)
    earliest = conn.execute("SELECT MIN(season) FROM completed_games").fetchone()[0]
    has_history = earliest == season_id(first_season)
    start = current if has_history else first_season

    saved = 0
    for start_year in range(start, current + 1):
        saved += len(pull_season(conn, client, start_year, today))
    return saved


# --- step 3: which games may be predicted -------------------------------------------

def todays_games(conn: sqlite3.Connection, game_date: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM games WHERE game_date = ? ORDER BY start_time_utc, game_id", (game_date,)
    ).fetchall()


def teams_waiting_on_yesterday(conn: sqlite3.Connection, game_date: str) -> set[str]:
    """Teams whose game on the previous Eastern date is scheduled but has no final score yet.

    A team on a back-to-back must not be predicted before last night's result is in.
    The first stored prediction stands for good, so one made from stale ratings would
    be locked into the live record. A delayed run at 1 am Eastern can easily land while
    a West Coast game is still in its third period.

    Only yesterday counts. A game still not final a day later is a data problem, and
    holding that team's games until it clears could cost every one of them for the rest
    of the season. Postponed and cancelled games never get a score, so they are left out.
    """
    yesterday = (date.fromisoformat(game_date) - timedelta(days=1)).isoformat()
    rows = conn.execute(
        """
        SELECT home_team, away_team FROM games
        WHERE game_date = ? AND schedule_state = 'OK'
          AND game_id NOT IN (SELECT game_id FROM completed_games)
        """,
        (yesterday,),
    ).fetchall()
    return {team for row in rows for team in (row["home_team"], row["away_team"])}


def reason_to_skip(game, now: datetime, waiting: set[str] = frozenset()) -> str | None:
    """Why a game must not be predicted now, or None if it may be.

    The clock is the rule: a game is predicted only while its start is still ahead.
    The league's own state is a second check, in case a start time was moved.
    `waiting` holds teams whose previous game is not final yet. Their games are held,
    not lost: a later run predicts them once that result is in.
    """
    if game["start_time_utc"] is None:
        return "no start time"
    if parse_utc(game["start_time_utc"]) <= now:
        return "already started"
    if parse_utc(game["start_time_utc"]) - now < MIN_LEAD:
        return "starts in under 10 minutes"
    if game["schedule_state"] != "OK":
        return f"schedule state is {game['schedule_state']}"
    if game["game_state"] not in ("FUT", "PRE"):
        return f"game state is {game['game_state']}"
    for team in (game["home_team"], game["away_team"]):
        if team in waiting:
            return f"waiting for {team}'s previous game to finish"
    return None


def split_by_start(
    games: list, now: datetime, waiting: set[str] = frozenset(),
) -> tuple[list, list[tuple]]:
    """(games that may be predicted, [(game, reason)] for the ones that may not)."""
    upcoming, skipped = [], []
    for game in games:
        reason = reason_to_skip(game, now, waiting)
        if reason is None:
            upcoming.append(game)
        else:
            skipped.append((game, reason))
    return upcoming, skipped


# --- step 3: the models --------------------------------------------------------------

def predict_with_elo(completed: list, upcoming: list) -> tuple[str, dict[int, float]]:
    """(model version, {game_id: p_home}) for the upcoming games.

    The upcoming games are appended to the finished ones with home_win = None and the
    whole list goes through run_elo, the same function the backtest uses. There is no
    second copy of the rating rules that could drift away from the first.
    """
    unplayed = [{**dict(game), "home_win": None} for game in upcoming]
    predictions, _ = run_elo(list(completed) + unplayed)
    wanted = {game["game_id"] for game in upcoming}
    p_by_game = {p["game_id"]: p["p_home"] for p in predictions if p["game_id"] in wanted}
    return model_version(), p_by_game


def predict(model: str, completed: list, upcoming: list) -> tuple[str, dict[int, float]]:
    if model == "elo":
        return predict_with_elo(completed, upcoming)
    if model == "logreg":
        # Imported here so that an Elo-only run does not need pandas or scikit-learn.
        from nhlpred.models import predict_with_logreg
        return predict_with_logreg(completed, upcoming)
    raise ValueError(f"unknown model: {model}")


def build_rows(model: str, version: str, p_by_game: dict[int, float], upcoming: list, now: datetime) -> list[dict]:
    return [
        {
            "game_id": game["game_id"],
            "model": model,
            "model_version": version,
            "p_home": round(p_by_game[game["game_id"]], 6),
            "home_team": game["home_team"],
            "away_team": game["away_team"],
            "game_date": game["game_date"],
            "start_time_utc": game["start_time_utc"],
            "created_at": format_utc(now),
        }
        for game in upcoming
    ]


# --- step 5: grading -----------------------------------------------------------------

def live_record(stored: list[dict], completed: list, model: str) -> dict:
    """One model's live record so far: counts, scores, and the baseline on the same games.

    Grading is a join. Stored predictions are matched to finished games by game_id
    inside evaluate(); the prediction rows themselves are never touched.

    The headline scores follow the same rule as the backtest: regular-season games at
    the home team's rink. Predictions for playoff or neutral-site games are counted
    under `outside_headline`, so nothing the job predicted goes unreported.
    """
    rows = [row for row in stored if row["model"] == model]
    predicted = {row["game_id"] for row in rows}
    final = {game["game_id"] for game in completed}
    latest_season = max(completed[-1]["season"], LIVE_FIRST_SEASON)
    result = evaluate(rows, completed, LIVE_FIRST_SEASON, latest_season)

    since = min((row["game_date"] for row in rows), default=None)
    # Games played since the first prediction that the job did not predict in time.
    missed = 0
    if since is not None:
        missed = sum(
            game["game_date"] >= since and game["game_id"] not in predicted for game in completed
        )
    graded = len(predicted & final)
    return {
        "model": model,
        "model_versions": sorted({row["model_version"] for row in rows}),
        "since": since,
        "predictions": len(rows),
        "graded": graded,
        "pending": len(rows) - graded,
        "outside_headline": graded - result["games"],
        "missed": missed,
        "result": result,
    }


def recent_graded(stored: list[dict], completed: list, model: str, limit: int = RECENT_GAMES) -> list[dict]:
    """The latest graded predictions of one model, newest first, for the web page."""
    game_by_id = {game["game_id"]: game for game in completed}
    graded = []
    for row in stored:
        game = game_by_id.get(row["game_id"])
        if row["model"] != model or game is None:
            continue
        graded.append({
            "game_id": row["game_id"],
            "game_date": game["game_date"],
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "p_home": row["p_home"],
            "home_score": game["home_score"],
            "away_score": game["away_score"],
            "home_win": game["home_win"],
            "in_headline": is_scored(game),
        })
    graded.sort(key=lambda item: (item["game_date"], item["game_id"]), reverse=True)
    return graded[:limit]


def build_track_record(stored: list[dict], completed: list) -> dict:
    """Everything the web page shows about live predictions, as one JSON-ready dict.

    There is no timestamp in it on purpose: the content only changes when a prediction
    is added or a game finishes, so the file only changes then.
    """
    models = sorted({row["model"] for row in stored})
    _, ratings = run_elo(completed)
    return {
        "label": "Live predictions. Each one was stored before its game started. Not a backtest.",
        "headline_model": HEADLINE_MODEL,
        "records": {model: live_record(stored, completed, model) for model in models},
        "recent": recent_graded(stored, completed, HEADLINE_MODEL),
        "ratings": [
            {"team": team, "rating": round(rating, 1)}
            for team, rating in sorted(ratings.items(), key=lambda item: item[1], reverse=True)
        ],
    }


def write_track_record(path: Path, record: dict) -> None:
    """Overwrite the summary file. It is derived from the log and can always be rebuilt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


# --- the whole job ---------------------------------------------------------------------

def run(
    conn: sqlite3.Connection,
    client: ScheduleSource,
    clock: Callable[[], datetime],
    predictions_path: Path,
    track_record_path: Path,
    models: tuple[str, ...] = DEFAULT_MODELS,
    dry_run: bool = False,
    first_season: int = DEFAULT_FIRST_SEASON,
) -> dict:
    """One run of the job. Everything it depends on is passed in, so tests can fake it."""
    refreshed = refresh_games(conn, client, eastern_date(clock()), first_season)
    completed = load_completed_games(conn)

    # Read the clock again, after the refresh: this is the moment the predictions are made.
    now = clock()
    game_date = eastern_date(now).isoformat()
    waiting = teams_waiting_on_yesterday(conn, game_date)
    upcoming, skipped = split_by_start(todays_games(conn, game_date), now, waiting)

    new_rows = []
    for model in models:
        version, p_by_game = predict(model, completed, upcoming)
        new_rows += build_rows(model, version, p_by_game, upcoming, now)

    written = [] if dry_run else append_predictions(predictions_path, new_rows)

    track_record = build_track_record(read_predictions(predictions_path), completed)
    if not dry_run:
        write_track_record(track_record_path, track_record)

    return {
        "game_date": game_date, "refreshed": refreshed, "upcoming": upcoming, "skipped": skipped,
        "new_rows": new_rows, "written": written, "track_record": track_record,
    }


def print_summary(summary: dict, dry_run: bool) -> None:
    print(f"Refreshed {summary['refreshed']:,} games.")
    games_today = len(summary["upcoming"]) + len(summary["skipped"])
    print(f"Today is {summary['game_date']} (Eastern): {games_today} games scheduled.")

    for row in summary["new_rows"]:
        start = parse_utc(row["start_time_utc"]).astimezone(EASTERN).strftime("%H:%M ET")
        print(f"  {row['model']:<8}{row['away_team']} at {row['home_team']}  {start}  "
              f"p_home = {row['p_home']:.3f}")
    for game, reason in summary["skipped"]:
        print(f"  SKIPPED {game['away_team']} at {game['home_team']}: {reason}")

    if dry_run:
        print("Dry run: nothing was stored.")
    else:
        already = len(summary["new_rows"]) - len(summary["written"])
        print(f"Stored {len(summary['written'])} new predictions ({already} were already stored).")

    for model, record in summary["track_record"]["records"].items():
        print(f"\nLive record for {model}, since {record['since']}: "
              f"{record['predictions']} predictions, {record['graded']} graded, "
              f"{record['pending']} pending, {record['missed']} games missed.")
        if record["result"]["games"]:
            print(format_results("Live", {model: record["result"]}))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH,
                        help="the append-only prediction log")
    parser.add_argument("--track-record", type=Path, default=TRACK_RECORD_PATH,
                        help="the summary file the web API serves")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="comma-separated: elo, logreg")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the predictions without storing anything")
    args = parser.parse_args(argv)

    conn = connect(args.db)
    try:
        summary = run(
            conn, NHLClient(cache_dir=RAW_DIR), utc_now, args.predictions, args.track_record,
            models=tuple(args.models.split(",")), dry_run=args.dry_run,
        )
    finally:
        conn.close()
    print_summary(summary, args.dry_run)


if __name__ == "__main__":
    main()
