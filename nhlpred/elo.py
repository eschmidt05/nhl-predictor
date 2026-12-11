"""Elo ratings: a pre-game home win probability for every game, using only past results.

Usage:
    python -m nhlpred.elo           # validation and test results next to the baseline
    python -m nhlpred.elo --plot reports/calibration_elo.png
"""

import argparse
from pathlib import Path

from nhlpred import DB_PATH
from nhlpred.db import connect, load_completed_games
from nhlpred.evaluate import (
    TEST_SEASONS, VALIDATION_SEASONS, calibration_table, evaluate, format_calibration, format_results,
)

START_RATING = 1500
# Frozen settings chosen by tune_elo
K = 11
HOME_ADV = 25
CARRY_OVER = 0.8
TEAM_ALIASES = {"ARI": "UTA"}


def home_win_probability(home_rating: float, away_rating: float, home_adv=HOME_ADV) -> float:
    """Chance the home team wins, before the game. No home bonus at neutral sites."""
    diff = home_rating + home_adv - away_rating
    # 400 is a constant representing the elo difference to achieve 10 to 1 win odds
    # K and HOME_ADV tuned relative to 400 (constant)
    p = 1 / (1 + 10 ** (-diff / 400))
    return p


def run_elo(games: list, k=K, carry_over=CARRY_OVER, home_adv=HOME_ADV
            ) -> tuple[list[dict], dict[str, float]]:
    """Walk games in date order. For each, record the pre-game ratings and
    probability, then update the ratings. Regress towards 1500 at each new season.

    A game whose home_win is None has not been played. It gets a prediction like any
    other game but teaches the ratings nothing. That is how the daily job predicts
    tonight's games with the exact code the backtest uses, so the two cannot drift apart."""
    games = sorted(games, key=lambda game: (game["game_date"], game["game_id"]))
    ratings: dict[str, float] = {}
    predictions = []
    prev_season = None

    for game in games:
        home = TEAM_ALIASES.get(game["home_team"], game["home_team"])
        away = TEAM_ALIASES.get(game["away_team"], game["away_team"])

        # Season check, regress ratings
        if game["season"] != prev_season and prev_season is not None:
            for team in ratings:
                ratings[team] = carry_over * (ratings[team] - START_RATING) + START_RATING
        prev_season = game["season"]

        home_rating = ratings.get(home, START_RATING)
        away_rating = ratings.get(away, START_RATING)

        p = home_win_probability(home_rating, away_rating, 0 if game["neutral_site"] else home_adv)
        predictions.append({
            "game_id": game["game_id"],
            "season": game["season"],
            "game_type": game["game_type"],
            "game_date": game["game_date"],
            "home_team": game["home_team"],
            "away_team": game["away_team"],
            "neutral_site": game["neutral_site"],
            "home_rating": home_rating,
            "away_rating": away_rating,
            "p_home": p,
            "home_win": game["home_win"],
        })

        if game["home_win"] is None:
            continue  # not played yet: predicted above, nothing to learn from

        change = k * (game["home_win"] - p)
        ratings[home] = home_rating + change
        ratings[away] = away_rating - change

    return predictions, ratings


def model_version(k: float = K, carry_over: float = CARRY_OVER, home_adv: float = HOME_ADV) -> str:
    """The prediction settings stored as text next to every live prediction."""
    return f"k={k:g};home_adv={home_adv:g};carry_over={carry_over:.3f}"


def main(argv: list[str] | None = None) -> None:
    """Load completed_games, run Elo, print Elo vs. the home baseline."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--plot", type=Path, default=None,
                        help="also save a calibration chart of the test seasons to this PNG")
    args = parser.parse_args(argv)

    conn = connect(args.db)
    try:
        games = load_completed_games(conn)
    finally:
        conn.close()
    if not games:
        print("No completed games yet. Run 'python -m nhlpred.ingest' first.")
        return

    predictions, _ = run_elo(games)
    print(f"Elo with {model_version()}\n")
    print(format_results("Validation", {"elo": evaluate(predictions, games, *VALIDATION_SEASONS)}))
    print()
    print(format_results("Test", {"elo": evaluate(predictions, games, *TEST_SEASONS)}))
    latest_season = games[-1]["season"]
    if latest_season > TEST_SEASONS[1]:
        print()
        print(format_results("Season in progress (backtest, not live)",
              {"elo": evaluate(predictions, games, latest_season, latest_season)}))

    table = calibration_table(predictions, games, *TEST_SEASONS)
    print("\nCalibration on the test seasons (predicted vs. actual home win rate):")
    print(format_calibration(table))


if __name__ == "__main__":
    main()