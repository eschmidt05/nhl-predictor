# Design

How the pipeline and the evaluation are built, and why. For the data itself, see [DATA.md](DATA.md).

## Pipeline

```
NHL web API  ──>  nhl_api.py  ──>  data/raw/*.json   (cached raw responses)
(api-web.nhle.com)    │
                      v
                  games.py     parse + filter (regular season & playoffs only)
                      │
                      v
                   db.py       SQLite: `games` table + `completed_games` view
                      │
           ┌──────────┴──────────┐
           v                     v
      report.py               elo.py       pre-game ratings and home win probabilities
   data checks,                  │
   home baseline                 v
                            evaluate.py    accuracy, log loss, Brier, calibration vs. baseline
```

- **Raw data is kept separately from clean data.** Every finished week's API response is saved untouched in `data/raw/`. If parsing logic changes, the database can be rebuilt without downloading anything again.
- **Only settled weeks are cached.** A week is cached once its last day is 3+ days old. Anything more recent is fetched again, because scores and postponements can still change.
- **Malformed responses fail loudly.** A response without a `gameWeek` key raises an error and is never cached, so a broken reply can't pass as an empty week. A season that comes back with no games at all is also an error.
- **Writes are upserts keyed on game id.** Running the pull again never duplicates games. A game stored as `FUT` gets its score filled in once it's final.
- **Scores are only stored for final games.** Live games have partial scores, and storing them would risk training on unfinished results. A listing without a final score can never overwrite one with a final score, both while a season is walked and in the database upsert.
- **Game date is the league's (Eastern) calendar date,** not the UTC start time. A 10pm ET game is already the next day in UTC, which would break rest-day features.
- **The season walk never skips a day.** The schedule endpoint returns about a week at a time. The next request starts the day after the last listed date. It only jumps ahead (to `nextStartDate`) over weeks with no games.

## Elo

Every team starts at 1500. Before each game, the rating gap (plus a home bonus, except at neutral sites) becomes a home win probability:

```
p_home = 1 / (1 + 10 ** (-(home_rating + home_adv - away_rating) / 400))
```

After the game, both ratings move by `k × (result − p_home)`, so upsets move ratings more than expected results. At each new season, every rating is pulled part of the way back toward 1500 (`carry_over`), because rosters change over the summer. Arizona's rating carries over to Utah.

The three settings were chosen by a grid search (`tune_elo.py`, 450 combinations) on the validation seasons, ranked by log loss, then frozen: `k=11`, `home_adv=25`, `carry_over=0.8`.

## Evaluation

- **No lookahead.** Elo walks games in date order and records each game's probability *before* updating on its result.
- **Time-based splits.** Settings are chosen on the validation seasons (2021-22 and 2022-23). The test seasons (2023-24 through 2025-26) are scored once, with the settings frozen. Tuning while watching test scores would fit the model to those seasons.
- **Graded on probabilities, not just picks.**
  - *Accuracy:* did the favourite win?
  - *Log loss:* `−ln(probability given to what happened)`. Punishes confident misses hardest. A coin flip scores 0.6931.
  - *Brier score:* `(p_home − result)²`. A coin flip scores 0.25.

  Tuning uses log loss, because accuracy only changes when a prediction crosses 50% and barely reacts to the settings.
- **Same games as the baseline.** "Always pick home" predicts a constant home win rate taken from earlier seasons only, and is scored on exactly the games the model is scored on. Playoff and neutral-site games are left out, since there's no fair home-team baseline for them.
- **Results come from the database, not from the model.** Predictions only need `game_id` and `p_home`. Outcomes are joined in from `completed_games`, so any model (including live predictions made before a game) is scored the same way, and games a model failed to predict are counted.
- **Calibration is checked.** Predictions are grouped into 5% buckets to see whether, say, 60% predictions come true about 60% of the time.
