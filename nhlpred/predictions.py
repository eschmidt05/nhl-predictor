"""The live prediction log: an append-only CSV file, one row per (game, model).

This file is the track record, so the rules are strict and enforced here, not left to
the caller:

- Rows are only ever appended. Nothing in this module rewrites or deletes a line.
- One prediction per (game_id, model). The first one stands; a second is ignored.
- A prediction stamped at or after the game's start time is refused.

Grading never touches this file. A prediction is graded by joining it to the finished
games on game_id (see nhlpred/evaluate.py), so the log holds exactly what was said
before the game and nothing that was learned after it.

Usage:
    from nhlpred.predictions import PREDICTIONS_PATH, append_predictions, read_predictions

    written = append_predictions(PREDICTIONS_PATH, rows)
    everything = read_predictions(PREDICTIONS_PATH)
"""

import csv
from pathlib import Path

from nhlpred import PROJECT_ROOT
from nhlpred.clock import parse_utc

# Unlike data/, this folder is committed: it is the public record.
LIVE_DIR = PROJECT_ROOT / "live"
PREDICTIONS_PATH = LIVE_DIR / "predictions.csv"
TRACK_RECORD_PATH = LIVE_DIR / "track_record.json"

FIELDS = (
    "game_id", "model", "model_version", "p_home", "home_team", "away_team",
    "game_date", "start_time_utc", "created_at",
)


def read_predictions(path: Path) -> list[dict]:
    """Every stored prediction, in the order it was written. A missing file means none."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    seen = set()
    for row in rows:
        row["game_id"] = int(row["game_id"])   # the csv module reads everything as text
        row["p_home"] = float(row["p_home"])
        key = (row["game_id"], row["model"])
        if key in seen:
            # Should be impossible. If the file was edited by hand, stop instead of guessing.
            raise ValueError(f"{path} has two predictions for game {key[0]} by {key[1]}")
        seen.add(key)
    return rows


def append_predictions(path: Path, new_rows: list[dict]) -> list[dict]:
    """Add predictions to the log and return the rows that were actually written.

    A row whose (game_id, model) is already stored is skipped, so running the job twice
    in a day changes nothing: no duplicate, and no revised probability.
    """
    stored = {(row["game_id"], row["model"]) for row in read_predictions(path)}

    to_write = []
    for row in new_rows:
        key = (row["game_id"], row["model"])
        if key in stored:
            continue
        if parse_utc(row["created_at"]) >= parse_utc(row["start_time_utc"]):
            # The caller filters these out already. This is the second lock on the door.
            raise ValueError(f"game {row['game_id']} has started; refusing to store a prediction")
        stored.add(key)
        to_write.append({field: row[field] for field in FIELDS})

    if not to_write:
        return []

    is_new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    # "a" is append mode: the existing bytes of the file cannot be changed through it.
    # lineterminator keeps the file identical on Windows and Linux.
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        if is_new_file:
            writer.writeheader()
        writer.writerows(to_write)
    return to_write
