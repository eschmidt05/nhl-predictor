"""Backtest every model on the same past games and save the results for the web page.

Usage:
    python -m nhlpred.backtest      # prints the tables, writes reports/backtest.json

A backtest replays history: each model predicts every past game using only what was
known before that game. It shows how the method would have done. It is not a track
record, because none of these predictions was published before its game. Live
predictions are kept in a different folder (live/) and are never mixed with these.

The output only covers complete seasons, so re-running it gives the same file until a
model changes. Commit reports/ yourself when it does.
"""

import argparse
import json
from pathlib import Path

from nhlpred import DB_PATH, PROJECT_ROOT
from nhlpred.db import connect, load_completed_games
from nhlpred.elo import run_elo
from nhlpred.evaluate import (
    TEST_SEASONS, VALIDATION_SEASONS, calibration_table, evaluate, format_calibration, format_results,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
BACKTEST_PATH = REPORTS_DIR / "backtest.json"

# (key, title, note shown on the page, seasons). The test seasons come first because
# they are the number to believe.
SPLITS = (
    ("test", "Test", "Scored once, after every setting was frozen. This is the honest estimate.",
     TEST_SEASONS),
    ("validation", "Validation", "Settings were chosen on these seasons, so these numbers flatter the models.",
     VALIDATION_SEASONS),
)


def model_predictions(games: list) -> dict[str, list[dict]]:
    """Every model's predictions, by model name. Each prediction has game_id and p_home.

    Only Elo for now. When nhlpred/models.py exists, add its backtest predictions here
    and every table and the calibration chart pick them up without other changes.
    """
    return {"elo": run_elo(games)[0]}


def build_backtest(games: list) -> dict:
    """Score every model on the validation and test seasons, plus test-season calibration."""
    by_model = model_predictions(games)

    splits = {}
    for key, title, note, (first_season, last_season) in SPLITS:
        results = {}
        for name, predictions in by_model.items():
            result = evaluate(predictions, games, first_season, last_season)
            if result["unpredicted"]:
                # Every model must be scored on the same games, or the table is not a comparison.
                raise ValueError(f"{name} has no prediction for {result['unpredicted']} {title} games")
            results[name] = result
        splits[key] = {"title": title, "note": note, "results": results}

    return {
        "label": "Backtest: models replayed over past seasons. These are not live predictions.",
        "splits": splits,
        "calibration": {
            name: calibration_table(predictions, games, *TEST_SEASONS)
            for name, predictions in by_model.items()
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=REPORTS_DIR, help="folder for the JSON")
    args = parser.parse_args(argv)

    conn = connect(args.db)
    try:
        games = load_completed_games(conn)
    finally:
        conn.close()

    backtest = build_backtest(games)
    for split in backtest["splits"].values():
        print(format_results(split["title"], split["results"]))
        print()
    for name, table in backtest["calibration"].items():
        print(f"Calibration of {name} on the test seasons:")
        print(format_calibration(table))
        print()

    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "backtest.json"
    json_path.write_text(json.dumps(backtest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
