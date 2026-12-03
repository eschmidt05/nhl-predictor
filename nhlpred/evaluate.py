"""Score win probabilities against real results, next to the always pick home baseline.

Usage:
    from nhlpred.evaluate import VALIDATION_SEASONS, evaluate, format_results
    
    result = evaluate(predictions, games, *VALIDATION_SEASONS)
    print(format_results("Validation", {"elo": result}))
"""

import math
from nhlpred.games import REGULAR_SEASON, season_label

VALIDATION_SEASONS = (20212022, 20222023) # settings chosen on these seasons
TEST_SEASONS = (20232024, 20252026)       # settings are frozen and season is scored once

# Probabilities are kept this far away from 0 and 1, so log(0) can never happen.
EPSILON = 1e-15


def is_scored(game) -> bool:
    """Leave out playoff and neutral site games since home baseline is not a fair comparison"""
    return game["game_type"] == REGULAR_SEASON and not game["neutral_site"]


def in_seasons(game, first_season: int, last_season: int) -> bool:
    return first_season <= game["season"] <= last_season


def scored_pairs(predictions: list[dict], games: list, first_season: int, last_season: int
                 ) -> list[tuple[float, int]]:
    """(p_home, home_win) for every scored game in the season range that was predicted.
       p_home comes from a model and home_win (result) comes from games.
    """
    p_by_game: dict[int, float] = {}
    for prediction in predictions:
        if prediction["game_id"] in p_by_game:
            raise ValueError(f"more than one prediction for game {prediction['game_id']}")
        p_by_game[prediction["game_id"]] = prediction["p_home"]

    pairs = []
    for game in games:
        if not (in_seasons(game, first_season, last_season) and is_scored(game)):
            continue
        if game["game_id"] in p_by_game:
            pairs.append((p_by_game[game["game_id"]], game["home_win"]))
    return pairs


def home_win_rate_before(games: list, season: int) -> tuple[float, int]:
    """Home win rate over scored games in previous seasons.

    Returns the constant probability the baseline predicts using earlier seasons.
    """
    wins = [game["home_win"] for game in games if game["season"] < season and is_scored(game)]
    if not wins:
        raise ValueError(f"no scored games before {season} to take the baseline from")
    return sum(wins) / len(wins), len(wins)


def metrics(pairs: list[tuple[float, int]]) -> dict:
    """Accuracy, log loss and Brier score for (probability, outcome) pairs.
    
    Accuracy asks whether the favourite won. Log loss and Brier score also ask
    whether the probability was right, lower is better for both.
    Log loss punishes confident misses the hardest; a coin flip scores ln 2 = 0.6931
    on log loss and 0.25 on Brier.
    """
    if not pairs:
        return {"accuracy": None, "log_loss": None, "brier": None}

    correct = 0
    log_loss_sum = 0.0
    brier_sum = 0.0
    for p_home, home_win in pairs:
        p_home = min(max(p_home, EPSILON), 1 - EPSILON)
        picked_home = p_home > 0.5
        if picked_home == (home_win == 1):
            correct += 1
        # The probability the model gave to what actually happened.
        p_of_result = p_home if home_win == 1 else 1 - p_home
        log_loss_sum += -math.log(p_of_result)
        brier_sum += (p_home - home_win) ** 2

    n = len(pairs)
    return {"accuracy": correct / n, "log_loss": log_loss_sum / n, "brier": brier_sum / n}


def evaluate(predictions: list[dict], games: list, first_season: int, last_season: int) -> dict:
    """Score predictions on the given seasons.
    The baseline is scored on exactly the same games as the model.
    Unpredicted counts scored games in the range that had no prediction. A backtest should have none.
    """
    pairs = scored_pairs(predictions, games, first_season, last_season)
    eligible = sum(in_seasons(game, first_season, last_season) and is_scored(game) for game in games)
    baseline_p, baseline_games = home_win_rate_before(games, first_season)
    baseline = metrics([(baseline_p, home_win) for _, home_win in pairs]) #
    baseline["p_home"] = baseline_p
    baseline["from_games"] = baseline_games

    return {
        "first_season": first_season,
        "last_season": last_season,
        "games": len(pairs),
        "unpredicted": eligible - len(pairs),
        "model": metrics(pairs),
        "baseline": baseline,
    }


def calibration_table(
        predictions: list[dict], games: list, first_season: int, last_season: int, width: float = 0.05
) -> list[dict]:
    """Group predictions into probability buckets and compare predicted with actual.
    
    A calibrated model's 60% predictions come true about 60% of the time. Each row has
    the bucket's bounds, the number of games, the mean predicted probability and the
    actual home win rate. Empty buckets are left out.
    """
    last_bucket = round(1 / width) - 1
    buckets: dict[int, list[tuple[float, int]]] = {}
    for p_home, home_win in scored_pairs(predictions, games, first_season, last_season):
        index = min(int(p_home / width + 1e-9), last_bucket)
        buckets.setdefault(index, []).append((p_home, home_win))

    table = []
    for index in sorted(buckets):
        pairs = buckets[index]
        table.append({
            "low": round(index * width, 4),
            "high": round((index + 1) * width, 4),
            "games": len(pairs),
            "predicted": sum(p_home for p_home, _ in pairs) / len(pairs),
            "actual": sum(home_win for _, home_win in pairs) / len(pairs),
        })
    return table


# --- printing ----------------------------------------------------------------------

def format_results(title: str, results: dict[str, dict]) -> str:
    """A small table: one line per model, then the baseline on the same games.

    `results` maps a model name to what evaluate() returned for it. Refuses to print models
    scored on different seasons or games, because the table would look fair when it is not.
    """
    first = next(iter(results.values()))
    for name, result in results.items():
        same_range = (result["first_season"], result["last_season"]) == (
            first["first_season"], first["last_season"])
        if not same_range or result["games"] != first["games"]:
            raise ValueError(f"{name} was scored on different games from the other models")

    seasons = season_label(first["first_season"])
    if first["last_season"] != first["first_season"]:
        seasons += f" to {season_label(first['last_season'])}"
    lines = [f"{title}, {seasons}: {first['games']:,} regular-season games"]
    if first["games"] == 0:
        return lines[0]

    lines.append(f"  {'':<14}{'accuracy':>9}{'log loss':>10}{'Brier':>9}")
    for name, result in results.items():
        lines.append(_format_row(name, result["model"]))
    baseline = first["baseline"]
    lines.append(
        _format_row("always home", baseline)
        + f"   constant p_home = {baseline['p_home']:.3f}, from {baseline['from_games']:,} earlier games"
    )
    return "\n".join(lines)


def _format_row(name: str, scores: dict) -> str:
    return f"  {name:<14}{scores['accuracy']:>9.1%}{scores['log_loss']:>10.4f}{scores['brier']:>9.4f}"


def format_calibration(table: list[dict]) -> str:
    lines = [f"  {'predicted':<13}{'games':>7}{'mean p':>9}{'actual':>9}"]
    for row in table:
        bucket = f"{row['low']:.2f}-{row['high']:.2f}"
        lines.append(f"  {bucket:<13}{row['games']:>7,}{row['predicted']:>9.3f}{row['actual']:>9.3f}")
    return "\n".join(lines)