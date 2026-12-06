"""Choose Elo's three settings on the validation seasons, then score the test seasons once.

Usage:
    python -m nhlpred.tune_elo
    
Why not use test seasons for tuning: settings can fit noise. Want to test how well elo can
predict games it has never seen. 

Settings are graded by log loss rather than accuracy since accuracy only changes when a 
prediction crosses 50%, barely reacts to setting changes.

Grid is intentially coarse with settings since neighbouring settings score almost the same,
so a finer search would only chase noise.
"""

import argparse
from pathlib import Path

from nhlpred import DB_PATH
from nhlpred.db import connect, load_completed_games
from nhlpred.elo import model_version, run_elo
from nhlpred.evaluate import TEST_SEASONS, VALIDATION_SEASONS, evaluate, format_results

K_GRID = (4, 5, 6, 7, 8, 9, 10, 11, 12)
HOME_ADV_GRID = (15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
CARRY_OVER_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)


def grid_search(games: list) -> list[dict]:
    """Validation scores for every combination in the grid, best log loss first."""
    rows = []
    for k in K_GRID:
        for home_adv in HOME_ADV_GRID:
            for carry_over in CARRY_OVER_GRID:
                predictions, _ = run_elo(games, k=k, carry_over=carry_over, home_adv=home_adv)
                scores = evaluate(predictions, games, *VALIDATION_SEASONS)["model"]
                rows.append({
                    "k": k, "home_adv": home_adv, "carry_over": carry_over,
                    "log_loss": scores["log_loss"], "accuracy": scores["accuracy"],
                })
    return sorted(rows, key=lambda row: row["log_loss"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DB_PATH)
    args = parser.parse_args(argv)

    conn = connect(args.db)
    try:
        games = load_completed_games(conn)
    finally:
        conn.close()

    rows = grid_search(games)
    print(f"Tried {len(rows)} settings, ranked by validation log loss (2021-22 and 2022-23):\n")
    print(f"  {'rank':>4}{'k':>5}{'home_adv':>10}{'carry_over':>12}{'log_loss':>10}{'accuracy':>10}")
    for rank, row in enumerate(rows[:10], start=1):
        print(f"  {rank:>4}{row['k']:>5}{row['home_adv']:>10}{row['carry_over']:>12}"
              f"{row['log_loss']:>10.4f}{row['accuracy']:>10.1%}")
    worst = rows[-1]
    print(f"  worst of the grid: k={worst['k']}, home_adv={worst['home_adv']}, "
          f"carry_over={worst['carry_over']}: {worst['log_loss']:.4f}")

    current, _ = run_elo(games)
    current_scores = evaluate(current, games, *VALIDATION_SEASONS)["model"]
    print(f"\nSettings now in elo.py ({model_version()}): {current_scores['log_loss']:.4f}")

    best = rows[0]
    print(f"\nFrozen: k={best['k']}, home_adv={best['home_adv']}, carry_over={best['carry_over']}")
    print("Put these in elo.py if they differ, then leave them alone.\n")

    # The one look at the test seasons using the frozen settings
    predictions, _ = run_elo(games, k=best["k"], carry_over=best["carry_over"], home_adv=best["home_adv"])
    print(format_results("Validation", {"elo": evaluate(predictions, games, *VALIDATION_SEASONS)}))
    print()
    print(format_results("Test (scored once)", {"elo": evaluate(predictions, games, *TEST_SEASONS)}))

if __name__ == "__main__":
    main()