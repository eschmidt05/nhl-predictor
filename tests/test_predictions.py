from datetime import datetime, timezone

import pytest

from nhlpred.clock import eastern_date, format_utc, parse_utc
from nhlpred.predictions import FIELDS, append_predictions, read_predictions


def row(game_id=2026020100, model="elo", p_home=0.531, created_at="2026-11-16T14:00:00Z",
        start_time_utc="2026-11-17T00:00:00Z"):
    return {
        "game_id": game_id, "model": model, "model_version": "k=12", "p_home": p_home,
        "home_team": "TOR", "away_team": "MTL", "game_date": "2026-11-16",
        "start_time_utc": start_time_utc, "created_at": created_at,
    }


def test_first_append_creates_the_file_with_a_header(tmp_path):
    path = tmp_path / "live" / "predictions.csv"
    written = append_predictions(path, [row()])

    assert len(written) == 1
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(FIELDS)


def test_values_come_back_with_their_types(tmp_path):
    path = tmp_path / "predictions.csv"
    append_predictions(path, [row()])
    (stored,) = read_predictions(path)

    assert stored["game_id"] == 2026020100      # an int again, not text
    assert stored["p_home"] == 0.531
    assert stored["created_at"] == "2026-11-16T14:00:00Z"


def test_a_missing_file_means_no_predictions(tmp_path):
    assert read_predictions(tmp_path / "nothing.csv") == []


def test_a_second_prediction_for_the_same_game_and_model_is_ignored(tmp_path):
    path = tmp_path / "predictions.csv"
    append_predictions(path, [row(p_home=0.531)])
    before = path.read_bytes()

    written = append_predictions(path, [row(p_home=0.999, created_at="2026-11-16T20:00:00Z")])

    assert written == []
    assert path.read_bytes() == before          # not one byte of the file changed
    assert read_predictions(path)[0]["p_home"] == 0.531


def test_a_different_model_may_predict_the_same_game(tmp_path):
    path = tmp_path / "predictions.csv"
    append_predictions(path, [row(model="elo")])
    append_predictions(path, [row(model="logreg")])
    assert [stored["model"] for stored in read_predictions(path)] == ["elo", "logreg"]


def test_appending_never_changes_the_lines_already_there(tmp_path):
    path = tmp_path / "predictions.csv"
    append_predictions(path, [row(game_id=1)])
    before = path.read_bytes()

    append_predictions(path, [row(game_id=2), row(game_id=3)])

    after = path.read_bytes()
    assert after.startswith(before)             # the old content is an untouched prefix
    assert len(read_predictions(path)) == 3


def test_the_same_game_twice_in_one_batch_is_stored_once(tmp_path):
    path = tmp_path / "predictions.csv"
    written = append_predictions(path, [row(p_home=0.6), row(p_home=0.7)])
    assert [stored["p_home"] for stored in written] == [0.6]


@pytest.mark.parametrize("created_at", ["2026-11-17T00:00:00Z", "2026-11-17T00:00:01Z"])
def test_a_prediction_stamped_at_or_after_the_start_is_refused(tmp_path, created_at):
    path = tmp_path / "predictions.csv"
    with pytest.raises(ValueError, match="has started"):
        append_predictions(path, [row(created_at=created_at)])
    assert not path.exists()


def test_a_hand_edited_file_with_a_duplicate_is_an_error(tmp_path):
    path = tmp_path / "predictions.csv"
    append_predictions(path, [row()])
    with path.open("a", encoding="utf-8") as file:   # simulate someone pasting a second line
        file.write(path.read_text(encoding="utf-8").splitlines()[1] + "\n")

    with pytest.raises(ValueError, match="two predictions"):
        read_predictions(path)


def test_utc_text_round_trips():
    moment = datetime(2026, 11, 17, 0, 30, tzinfo=timezone.utc)
    assert format_utc(moment) == "2026-11-17T00:30:00Z"
    assert parse_utc("2026-11-17T00:30:00Z") == moment


def test_the_eastern_date_lags_utc_in_the_evening():
    # 00:30 UTC on Nov 17 is 7:30 pm on Nov 16 in New York.
    assert eastern_date(datetime(2026, 11, 17, 0, 30, tzinfo=timezone.utc)).isoformat() == "2026-11-16"
    # In July, daylight saving makes the gap four hours instead of five.
    assert eastern_date(datetime(2026, 7, 1, 3, 59, tzinfo=timezone.utc)).isoformat() == "2026-06-30"
    assert eastern_date(datetime(2026, 7, 1, 4, 0, tzinfo=timezone.utc)).isoformat() == "2026-07-01"
