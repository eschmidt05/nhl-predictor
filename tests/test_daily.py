import json
import math
from datetime import date

import pytest

from fakes import FakeSchedule, fixed_clock, raw_game
from nhlpred.daily import run
from nhlpred.db import connect
from nhlpred.elo import home_win_probability, model_version
from nhlpred.predictions import read_predictions

LAST_SEASON, THIS_SEASON = 20252026, 20262027

# Two teams with no history are both rated 1500, so their game's probability is known
# exactly. Stored predictions are rounded to six decimals, so the expected value is too.
P_EVEN = round(home_win_probability(1500, 1500), 6)

TOR_MTL, VAN_SEA = 2026020100, 2026020101


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def paths(tmp_path):
    return tmp_path / "live" / "predictions.csv", tmp_path / "live" / "track_record.json"


def last_season():
    """Four finished games; the home team won three. That 0.75 is the live baseline constant."""
    return {
        date(2025, 10, 10): [raw_game(2025020001, LAST_SEASON, "2025-10-10T23:00:00Z", "AAA", "BBB", "OFF", (3, 1))],
        date(2025, 10, 11): [raw_game(2025020002, LAST_SEASON, "2025-10-11T23:00:00Z", "CCC", "DDD", "OFF", (2, 1))],
        date(2025, 10, 12): [raw_game(2025020003, LAST_SEASON, "2025-10-12T23:00:00Z", "AAA", "CCC", "OFF", (4, 0))],
        date(2025, 10, 13): [raw_game(2025020004, LAST_SEASON, "2025-10-13T23:00:00Z", "BBB", "DDD", "OFF", (1, 2))],
    }


def nov_16(tor=None, van=None):
    """Monday Nov 16: TOR v MTL at 7 pm Eastern, VAN v SEA at 10 pm. Pass overrides per game."""
    tor = {"state": "FUT", **(tor or {})}
    van = {"state": "FUT", **(van or {})}
    return {date(2026, 11, 16): [
        raw_game(TOR_MTL, THIS_SEASON, "2026-11-17T00:00:00Z", "TOR", "MTL", **tor),
        raw_game(VAN_SEA, THIS_SEASON, "2026-11-17T03:00:00Z", "VAN", "SEA", **van),
    ]}


def run_job(conn, paths, calendar, clock, **options):
    return run(conn, FakeSchedule(calendar), clock, paths[0], paths[1], first_season=2025, **options)


MORNING = fixed_clock(2026, 11, 16, 14)       # 9 am Eastern on Nov 16


# --- predicting ------------------------------------------------------------------------

def test_games_that_have_not_started_are_predicted_and_stored(conn, paths):
    run_job(conn, paths, {**last_season(), **nov_16()}, MORNING)
    stored = read_predictions(paths[0])

    assert [(row["game_id"], row["model"], row["p_home"]) for row in stored] == [
        (TOR_MTL, "elo", P_EVEN), (VAN_SEA, "elo", P_EVEN),
    ]
    assert stored[0]["created_at"] == "2026-11-16T14:00:00Z"
    assert stored[0]["start_time_utc"] == "2026-11-17T00:00:00Z"
    assert stored[0]["model_version"] == model_version()


def test_a_game_that_has_started_is_never_predicted(conn, paths):
    # 7:30 pm Eastern: TOR v MTL started half an hour ago, VAN v SEA has not.
    summary = run_job(conn, paths, {**last_season(), **nov_16()}, fixed_clock(2026, 11, 17, 0, 30))

    assert [row["game_id"] for row in read_predictions(paths[0])] == [VAN_SEA]
    assert [(game["game_id"], reason) for game, reason in summary["skipped"]] == [
        (TOR_MTL, "already started"),
    ]


def test_a_game_about_to_start_is_not_predicted(conn, paths):
    # 6:55 pm Eastern: five minutes to puck drop is too late for the commit to land first.
    summary = run_job(conn, paths, {**last_season(), **nov_16()}, fixed_clock(2026, 11, 16, 23, 55))

    assert [row["game_id"] for row in read_predictions(paths[0])] == [VAN_SEA]
    assert summary["skipped"][0][1] == "starts in under 10 minutes"


def test_the_leagues_own_state_is_a_second_check(conn, paths):
    # The start time says tonight, but the league already lists the game as live.
    calendar = {**last_season(), **nov_16(tor={"state": "LIVE"})}
    summary = run_job(conn, paths, calendar, MORNING)

    assert [row["game_id"] for row in read_predictions(paths[0])] == [VAN_SEA]
    assert summary["skipped"][0][1] == "game state is LIVE"


def test_a_postponed_game_is_not_predicted(conn, paths):
    calendar = {**last_season(), **nov_16(van={"schedule_state": "PPD"})}
    summary = run_job(conn, paths, calendar, MORNING)

    assert [row["game_id"] for row in read_predictions(paths[0])] == [TOR_MTL]
    assert summary["skipped"][0][1] == "schedule state is PPD"


def sunday(state="LIVE", score=None, schedule_state="OK", day=15):
    """Toronto at Edmonton the night before Nov 16 (or `day`), 10 pm Eastern."""
    start = f"2026-11-{day + 1}T03:00:00Z"
    return {date(2026, 11, day): [raw_game(2026020090, THIS_SEASON, start, "EDM", "TOR", state,
                                           score, schedule_state=schedule_state)]}


def test_a_back_to_back_waits_for_last_nights_result(conn, paths):
    # 1 am Eastern: Toronto's game in Edmonton is still going. Predicting TOR v MTL now
    # would lock in a prediction made without that result.
    calendar = {**last_season(), **sunday("LIVE"), **nov_16()}
    summary = run_job(conn, paths, calendar, fixed_clock(2026, 11, 16, 6))

    assert [row["game_id"] for row in read_predictions(paths[0])] == [VAN_SEA]
    assert [(game["game_id"], reason) for game, reason in summary["skipped"]] == [
        (TOR_MTL, "waiting for TOR's previous game to finish"),
    ]


def test_a_held_game_is_predicted_once_last_nights_game_is_final(conn, paths):
    run_job(conn, paths, {**last_season(), **sunday("LIVE"), **nov_16()}, fixed_clock(2026, 11, 16, 6))

    # 9 am Eastern: Edmonton won 5-0, and the next run picks up TOR v MTL with that loss in it.
    calendar = {**last_season(), **sunday("OFF", (5, 0)), **nov_16()}
    summary = run_job(conn, paths, calendar, MORNING)

    assert [row["game_id"] for row in summary["written"]] == [TOR_MTL]
    assert summary["skipped"] == []
    assert summary["written"][0]["p_home"] < P_EVEN


def test_a_postponed_game_last_night_does_not_hold_anything(conn, paths):
    # A postponed game never gets a score, so waiting on it would wait forever.
    calendar = {**last_season(), **sunday("FUT", schedule_state="PPD"), **nov_16()}
    run_job(conn, paths, calendar, MORNING)

    assert [row["game_id"] for row in read_predictions(paths[0])] == [TOR_MTL, VAN_SEA]


def test_only_yesterdays_game_can_hold_a_prediction(conn, paths):
    # A game from two days ago still listed as live is stale data. Holding Toronto until
    # it clears could miss every Toronto game from now on, so it is not waited for.
    calendar = {**last_season(), **sunday("LIVE", day=14), **nov_16()}
    run_job(conn, paths, calendar, MORNING)

    assert [row["game_id"] for row in read_predictions(paths[0])] == [TOR_MTL, VAN_SEA]


def test_today_means_the_eastern_date_not_the_utc_date(conn, paths):
    # 02:30 UTC on Nov 17 is 9:30 pm Eastern on Nov 16. Tonight's late game is still
    # "today"; the game listed under Nov 17 is tomorrow and must wait for its own day.
    calendar = {
        **last_season(), **nov_16(),
        date(2026, 11, 17): [raw_game(2026020110, THIS_SEASON, "2026-11-18T00:00:00Z", "BOS", "OTT")],
    }
    summary = run_job(conn, paths, calendar, fixed_clock(2026, 11, 17, 2, 30))

    assert summary["game_date"] == "2026-11-16"
    assert [row["game_id"] for row in read_predictions(paths[0])] == [VAN_SEA]


def test_a_neutral_site_game_gets_no_home_advantage(conn, paths):
    calendar = {**last_season(), **nov_16(tor={"neutral": True})}
    run_job(conn, paths, calendar, MORNING)
    assert read_predictions(paths[0])[0]["p_home"] == 0.5


def test_a_dry_run_stores_nothing(conn, paths):
    summary = run_job(conn, paths, {**last_season(), **nov_16()}, MORNING, dry_run=True)

    assert len(summary["new_rows"]) == 2        # it still shows what it would predict
    assert not paths[0].exists() and not paths[1].exists()


# --- running again ----------------------------------------------------------------------

def test_running_twice_does_not_duplicate_predictions(conn, paths):
    calendar = {**last_season(), **nov_16()}
    run_job(conn, paths, calendar, MORNING)
    before = paths[0].read_bytes()

    summary = run_job(conn, paths, calendar, fixed_clock(2026, 11, 16, 20))

    assert summary["written"] == []
    assert paths[0].read_bytes() == before


def test_a_stored_prediction_is_not_revised_when_new_results_would_change_it(conn, paths):
    # Morning: the schedule does not list Toronto's game from two days earlier yet, so
    # it has taught the ratings nothing and Toronto is rated 1500.
    run_job(conn, paths, {**last_season(), **nov_16()}, MORNING)
    before = paths[0].read_bytes()

    # Afternoon: that game now appears, final, and Toronto lost, so a fresh prediction
    # for TOR v MTL would be lower. The stored one must stand exactly as written.
    saturday_final = {date(2026, 11, 14): [
        raw_game(2026020090, THIS_SEASON, "2026-11-15T00:00:00Z", "BOS", "TOR", "OFF", (5, 0))]}
    summary = run_job(conn, paths, {**last_season(), **saturday_final, **nov_16()},
                      fixed_clock(2026, 11, 16, 20))

    fresh = next(row for row in summary["new_rows"] if row["game_id"] == TOR_MTL)
    assert fresh["p_home"] < P_EVEN             # the job really would say something else now
    assert paths[0].read_bytes() == before
    assert read_predictions(paths[0])[0]["p_home"] == P_EVEN


# --- grading ------------------------------------------------------------------------------

def test_only_final_games_are_graded(conn, paths):
    run_job(conn, paths, {**last_season(), **nov_16()}, MORNING)

    # Next morning: TOR v MTL is final (home win). VAN v SEA is still listed as live.
    tuesday = {**last_season(), **nov_16(tor={"state": "OFF", "score": (4, 2)}, van={"state": "LIVE"})}
    summary = run_job(conn, paths, tuesday, fixed_clock(2026, 11, 17, 14))
    record = summary["track_record"]["records"]["elo"]

    assert (record["predictions"], record["graded"], record["pending"]) == (2, 1, 1)
    assert record["result"]["games"] == 1
    assert record["result"]["model"]["accuracy"] == 1.0


def test_the_live_record_matches_hand_computed_numbers(conn, paths):
    run_job(conn, paths, {**last_season(), **nov_16()}, MORNING)

    # Both games final: Toronto won at home, Vancouver lost at home.
    finished = {**last_season(), **nov_16(tor={"state": "OFF", "score": (4, 2)},
                                          van={"state": "OFF", "score": (1, 3)})}
    summary = run_job(conn, paths, finished, fixed_clock(2026, 11, 17, 14))
    record = summary["track_record"]["records"]["elo"]
    model, baseline = record["result"]["model"], record["result"]["baseline"]

    assert record["since"] == "2026-11-16"
    assert (record["predictions"], record["graded"], record["pending"], record["missed"]) == (2, 2, 0, 0)
    # Both predictions were P_EVEN, just above 0.5, so both picked the home team: one right.
    assert model["accuracy"] == 0.5
    assert model["log_loss"] == pytest.approx(-(math.log(P_EVEN) + math.log(1 - P_EVEN)) / 2)
    assert model["brier"] == pytest.approx(((P_EVEN - 1) ** 2 + P_EVEN ** 2) / 2)
    # The baseline always says 0.75: last season's home teams won 3 of 4.
    assert baseline["p_home"] == 0.75
    assert baseline["accuracy"] == 0.5
    assert baseline["log_loss"] == pytest.approx(-(math.log(0.75) + math.log(0.25)) / 2)
    assert baseline["brier"] == pytest.approx((0.25 ** 2 + 0.75 ** 2) / 2)


def test_grading_never_rewrites_the_prediction_log(conn, paths):
    run_job(conn, paths, {**last_season(), **nov_16()}, MORNING)
    before = paths[0].read_bytes()

    finished = {**last_season(), **nov_16(tor={"state": "OFF", "score": (4, 2)},
                                          van={"state": "OFF", "score": (1, 3)})}
    run_job(conn, paths, finished, fixed_clock(2026, 11, 17, 14))

    assert paths[0].read_bytes() == before


def test_a_game_the_job_was_too_late_for_is_counted_as_missed(conn, paths):
    # The only run that day came after TOR v MTL had started.
    run_job(conn, paths, {**last_season(), **nov_16()}, fixed_clock(2026, 11, 17, 0, 30))

    finished = {**last_season(), **nov_16(tor={"state": "OFF", "score": (4, 2)},
                                          van={"state": "OFF", "score": (1, 3)})}
    summary = run_job(conn, paths, finished, fixed_clock(2026, 11, 17, 14))
    record = summary["track_record"]["records"]["elo"]

    assert (record["predictions"], record["graded"], record["missed"]) == (1, 1, 1)


def test_a_neutral_site_prediction_is_reported_but_kept_out_of_the_headline(conn, paths):
    run_job(conn, paths, {**last_season(), **nov_16(tor={"neutral": True})}, MORNING)

    finished = {**last_season(), **nov_16(tor={"neutral": True, "state": "OFF", "score": (4, 2)},
                                          van={"state": "OFF", "score": (1, 3)})}
    summary = run_job(conn, paths, finished, fixed_clock(2026, 11, 17, 14))
    record = summary["track_record"]["records"]["elo"]

    assert (record["graded"], record["outside_headline"], record["result"]["games"]) == (2, 1, 1)
    recent = summary["track_record"]["recent"]
    assert [(item["game_id"], item["in_headline"]) for item in recent] == [(VAN_SEA, True), (TOR_MTL, False)]


def test_the_track_record_file_is_written_as_json(conn, paths):
    run_job(conn, paths, {**last_season(), **nov_16()}, MORNING)
    record = json.loads(paths[1].read_text(encoding="utf-8"))

    assert record["headline_model"] == "elo"
    assert "Not a backtest" in record["label"]
    ratings = [item["rating"] for item in record["ratings"]]
    assert ratings == sorted(ratings, reverse=True)


# --- two models side by side ----------------------------------------------------------------

def test_each_model_stores_its_own_prediction_under_its_own_label(conn, paths):
    pytest.importorskip("nhlpred.models")     # skipped until the feature models exist
    calendar = {**last_season(), **nov_16()}
    run_job(conn, paths, calendar, MORNING, models=("elo", "logreg"))
    run_job(conn, paths, calendar, fixed_clock(2026, 11, 16, 20), models=("elo", "logreg"))   # a second run

    stored = read_predictions(paths[0])
    assert sorted((row["game_id"], row["model"]) for row in stored) == [
        (TOR_MTL, "elo"), (TOR_MTL, "logreg"), (VAN_SEA, "elo"), (VAN_SEA, "logreg"),
    ]
    assert all(0 < row["p_home"] < 1 for row in stored)


def test_a_model_added_later_starts_its_own_record_without_touching_the_first(conn, paths):
    pytest.importorskip("nhlpred.models")
    calendar = {**last_season(), **nov_16()}
    run_job(conn, paths, calendar, MORNING)                                    # Elo only
    before = paths[0].read_bytes()

    summary = run_job(conn, paths, calendar, fixed_clock(2026, 11, 16, 20), models=("elo", "logreg"))

    assert [row["model"] for row in summary["written"]] == ["logreg", "logreg"]
    assert paths[0].read_bytes().startswith(before)
    assert set(summary["track_record"]["records"]) == {"elo", "logreg"}


# --- refreshing ---------------------------------------------------------------------------

def test_a_new_database_gets_the_whole_history_and_later_runs_only_the_current_season(conn, paths):
    calendar = {**last_season(), **nov_16()}
    first = FakeSchedule(calendar)
    run(conn, first, MORNING, paths[0], paths[1], first_season=2025)
    assert min(first.requested) == date(2025, 9, 1)

    second = FakeSchedule(calendar)
    run(conn, second, MORNING, paths[0], paths[1], first_season=2025)
    assert min(second.requested) == date(2026, 9, 1)


def test_a_season_with_no_games_stops_the_job(conn, paths):
    # The API answers, but with nothing for this season: fail loudly instead of
    # concluding "no games today".
    with pytest.raises(RuntimeError, match="no games"):
        run_job(conn, paths, last_season(), MORNING)
    assert not paths[0].exists()
