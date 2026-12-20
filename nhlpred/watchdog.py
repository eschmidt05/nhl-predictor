"""Missed-run alarm: fail loudly if yesterday's games went by without a live prediction.

Usage:
    python -m nhlpred.watchdog                       # checks the daily job's default models
    python -m nhlpred.watchdog --models elo,logreg

The daily job already tells you when it crashes: a failed run sends an email. What it
cannot tell you is that it never ran, or ran and found nothing to do. GitHub can skip a
scheduled run or start it hours late, and a run that starts after every game has begun
ends green with zero predictions. Either way a game went unpredicted, and a missed game
is missed for good: the record cannot be filled in afterwards.

This command is the second pair of eyes. It runs in its own workflow early each
morning, reads the committed prediction log and the league schedule, and exits with an
error if any game scheduled yesterday (Eastern) has no prediction from a required
model. The failed workflow is what makes GitHub send the email.

It only reads. It never writes to the log and never predicts anything. A late
prediction would be worse than a gap.
"""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

from nhlpred.clock import eastern_date, utc_now
from nhlpred.daily import DEFAULT_MODELS
from nhlpred.games import Game, ScheduleSource, parse_game
from nhlpred.nhl_api import NHLClient
from nhlpred.predictions import PREDICTIONS_PATH, read_predictions


def games_scheduled_on(client: ScheduleSource, day: date) -> list[Game]:
    """The games the league lists for `day` that were actually due to be played.

    A postponed or cancelled game is left out: nobody could have predicted its result
    that day. The schedule is asked fresh, so a game postponed during the day is
    already marked.
    """
    payload = client.schedule_week(day)
    games = []
    for listed in payload.get("gameWeek") or []:
        if listed["date"] != day.isoformat():
            continue
        for raw in listed.get("games") or []:
            game = parse_game(raw, listed["date"])
            if game is not None and game.schedule_state == "OK":
                games.append(game)
    return games


def check(
    client: ScheduleSource, clock: Callable[[], datetime], predictions_path: Path, models: tuple[str, ...]
) -> dict:
    """Compare yesterday's schedule with the log. Returns what was found; decides nothing.

    "Yesterday" is the Eastern calendar day before the current one, the same calendar
    the daily job uses. A model is only held to days on or after its first stored
    prediction, so adding a model to the list does not raise an alarm for the days
    before it started.
    """
    day = eastern_date(clock()) - timedelta(days=1)
    scheduled = games_scheduled_on(client, day)
    stored = read_predictions(predictions_path)

    predicted = {(row["game_id"], row["model"]) for row in stored}
    first_day = {
        model: min((row["game_date"] for row in stored if row["model"] == model), default=None)
        for model in models
    }

    missed, not_started = [], []
    for model in models:
        if first_day[model] is None or first_day[model] > day.isoformat():
            not_started.append(model)
            continue
        missed += [(game, model) for game in scheduled if (game.game_id, model) not in predicted]

    return {"day": day.isoformat(), "scheduled": scheduled, "missed": missed, "not_started": not_started}


def format_report(report: dict, models: tuple[str, ...]) -> str:
    lines = [f"{report['day']} (Eastern): {len(report['scheduled'])} games were scheduled."]
    for model in report["not_started"]:
        lines.append(f"  {model}: no live predictions on or before that day yet, so nothing was expected.")
    for game, model in report["missed"]:
        lines.append(f"  MISSED by {model}: {game.away_team} at {game.home_team} "
                     f"(game {game.game_id}, start {game.start_time_utc})")

    checked = [model for model in models if model not in report["not_started"]]
    if report["missed"]:
        lines.append(f"{len(report['missed'])} predictions are missing. They cannot be added now. "
                     "Check the Actions tab: did the daily workflow run, and when?")
    elif checked and report["scheduled"]:
        lines.append(f"Every game has a prediction from: {', '.join(checked)}.")
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    client: ScheduleSource | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> None:
    # `client` and `clock` can be passed in so tests never touch the network or the real time.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_PATH,
                        help="the append-only prediction log")
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS),
                        help="comma-separated models that must have predicted every game")
    args = parser.parse_args(argv)
    models = tuple(args.models.split(","))

    # No cache directory: yesterday's week is not settled, and the answer must be fresh.
    report = check(client or NHLClient(), clock, args.predictions, models)
    print(format_report(report, models))
    if report["missed"]:
        raise SystemExit(1)     # a non-zero exit fails the workflow, and GitHub emails you


if __name__ == "__main__":
    main()
