from datetime import date

import pytest

from fakes import FakeSchedule, fixed_clock, raw_game
from nhlpred.predictions import append_predictions
from nhlpred.watchdog import check, format_report, games_scheduled_on, main

SEASON = 20262027
NOV_15, NOV_16 = date(2026, 11, 15), date(2026, 11, 16)

# Three games on Sunday Nov 15 (Eastern). The last starts at 02:00 UTC on the 16th.
SUNDAY = [
    raw_game(2026020326, SEASON, "2026-11-16T00:30:00Z", "PHI", "EDM"),
    raw_game(2026020327, SEASON, "2026-11-16T01:00:00Z", "DAL", "FLA"),
    raw_game(2026020329, SEASON, "2026-11-16T02:00:00Z", "VGK", "VAN"),
]
MONDAY = [raw_game(2026020331, SEASON, "2026-11-17T00:30:00Z", "NYR", "MTL")]

# The watchdog runs early on Monday morning: 08:07 UTC is 3:07 am Eastern.
MONDAY_MORNING = fixed_clock(2026, 11, 16, 8, 7)


def schedule(sunday=SUNDAY):
    return FakeSchedule({NOV_15: sunday, NOV_16: MONDAY})


def prediction(game_id, model="elo", game_date="2026-11-15", start="2026-11-16T00:30:00Z"):
    return {
        "game_id": game_id, "model": model, "model_version": "v", "p_home": 0.55,
        "home_team": "AAA", "away_team": "BBB", "game_date": game_date,
        "start_time_utc": start, "created_at": "2026-11-15T09:20:00Z",
    }


def log_with(tmp_path, rows):
    path = tmp_path / "predictions.csv"
    append_predictions(path, rows)
    return path


def test_every_game_predicted_is_a_clean_report(tmp_path):
    path = log_with(tmp_path, [prediction(g["id"]) for g in SUNDAY])
    report = check(schedule(), MONDAY_MORNING, path, ("elo",))

    assert report["day"] == "2026-11-15"
    assert len(report["scheduled"]) == 3
    assert report["missed"] == [] and report["not_started"] == []


def test_a_game_without_a_prediction_is_reported_with_the_model_that_missed_it(tmp_path):
    path = log_with(tmp_path, [prediction(2026020326), prediction(2026020327)])
    report = check(schedule(), MONDAY_MORNING, path, ("elo",))

    assert [(game.game_id, model) for game, model in report["missed"]] == [(2026020329, "elo")]
    assert "MISSED by elo: VAN at VGK" in format_report(report, ("elo",))


def test_a_day_with_no_predictions_at_all_reports_every_game(tmp_path):
    # The log exists and the model was live before Sunday, but Sunday has nothing.
    path = log_with(tmp_path, [prediction(2026020300, game_date="2026-11-12")])
    report = check(schedule(), MONDAY_MORNING, path, ("elo",))
    assert len(report["missed"]) == 3


def test_each_required_model_is_checked_separately(tmp_path):
    rows = [prediction(g["id"]) for g in SUNDAY] + [prediction(2026020326, model="logreg")]
    report = check(schedule(), MONDAY_MORNING, log_with(tmp_path, rows), ("elo", "logreg"))

    assert sorted((game.game_id, model) for game, model in report["missed"]) == [
        (2026020327, "logreg"), (2026020329, "logreg")]


def test_a_postponed_game_is_not_expected(tmp_path):
    sunday = SUNDAY[:2] + [raw_game(2026020329, SEASON, "2026-11-16T02:00:00Z", "VGK", "VAN", schedule_state="PPD")]
    path = log_with(tmp_path, [prediction(2026020326), prediction(2026020327)])

    report = check(schedule(sunday), MONDAY_MORNING, path, ("elo",))
    assert len(report["scheduled"]) == 2 and report["missed"] == []


def test_a_day_without_games_is_fine(tmp_path):
    path = log_with(tmp_path, [prediction(2026020300, game_date="2026-11-12")])
    report = check(FakeSchedule({NOV_16: MONDAY}), MONDAY_MORNING, path, ("elo",))
    assert report["scheduled"] == [] and report["missed"] == []


def test_a_model_is_not_held_to_days_before_its_first_prediction(tmp_path):
    # logreg's first prediction is for Monday's game, so Sunday was before it went live.
    rows = [prediction(g["id"]) for g in SUNDAY] + [
        prediction(2026020331, model="logreg", game_date="2026-11-16", start="2026-11-17T00:30:00Z")]
    report = check(schedule(), MONDAY_MORNING, log_with(tmp_path, rows), ("elo", "logreg"))

    assert report["missed"] == [] and report["not_started"] == ["logreg"]


def test_an_empty_log_raises_no_alarm_because_nothing_is_live_yet(tmp_path):
    report = check(schedule(), MONDAY_MORNING, tmp_path / "predictions.csv", ("elo",))
    assert report["missed"] == [] and report["not_started"] == ["elo"]


def test_yesterday_follows_the_eastern_calendar_not_utc(tmp_path):
    # 03:30 UTC on Tuesday Nov 17 is still Monday evening in New York, so "yesterday" is Sunday.
    late_monday_evening = fixed_clock(2026, 11, 17, 3, 30)
    report = check(schedule(), late_monday_evening, tmp_path / "predictions.csv", ("elo",))
    assert report["day"] == "2026-11-15"


def test_only_the_requested_day_is_read_from_the_week(tmp_path):
    games = games_scheduled_on(schedule(), NOV_15)
    assert [game.game_id for game in games] == [2026020326, 2026020327, 2026020329]


def test_the_command_exits_with_an_error_when_a_game_was_missed(tmp_path, capsys):
    path = log_with(tmp_path, [prediction(2026020326)])
    with pytest.raises(SystemExit) as stopped:
        main(["--predictions", str(path)], client=schedule(), clock=MONDAY_MORNING)

    assert stopped.value.code == 1
    assert "2 predictions are missing" in capsys.readouterr().out


def test_the_command_exits_cleanly_when_nothing_was_missed_and_never_writes(tmp_path, capsys):
    path = log_with(tmp_path, [prediction(g["id"]) for g in SUNDAY])
    before = path.read_bytes()

    main(["--predictions", str(path)], client=schedule(), clock=MONDAY_MORNING)     # no SystemExit

    assert "Every game has a prediction from: elo." in capsys.readouterr().out
    assert path.read_bytes() == before
