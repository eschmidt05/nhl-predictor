# NHL Predictor

**Pre-game win probabilities for every NHL game, tested honestly against simple baselines.**

An Elo rating model, built from every game since 2015-16, picks the winner **57.4%** of the time on three seasons it never saw while being tuned. Always picking the home team gets 54.2%. Single-game hockey is close to a coin flip, and good models top out around 60-62%, so the goal is careful evaluation more than big numbers. Since December 10, 2026 the same model has also been making **live** predictions, each one committed to this repository before puck drop.

## Results

| Seasons | Games | Model | Accuracy | Log loss | Brier |
|---|---|---|---|---|---|
| Validation: 2021-22 to 2022-23 | 2,615 | Elo | 60.7% | 0.6568 | 0.2323 |
| | | Always home | 53.0% | 0.6917 | 0.2493 |
| **Test: 2023-24 to 2025-26** | **3,918** | **Elo** | **57.4%** | **0.6750** | **0.2411** |
| | | Always home | 54.2% | 0.6897 | 0.2483 |

Lower is better for log loss and Brier; a coin flip scores 0.6931 and 0.25. Elo's settings were chosen on the validation seasons and then frozen, so the test seasons are the honest score. Elo beats the baseline on every metric in both periods. On the test seasons its probabilities are well calibrated between roughly 40% and 70%. The rarer, more lopsided predictions are noisier and lean slightly overconfident.

## Live predictions

A backtest can be quietly tuned after the fact. A live record can't. A scheduled GitHub Actions job predicts each day's games and commits them to [`live/predictions.csv`](live/predictions.csv) before they start. The commit history is the timestamp, and each row stores the model settings that made it. Rows are only ever appended. A prediction is never revised once stored, even if newer results would change it. Graded results are rebuilt on every run in [`live/track_record.json`](live/track_record.json).

| Since | Games graded | Model | Accuracy | Log loss | Brier |
|---|---|---|---|---|---|
| 2026-12-10 | 100 | Elo | 53.0% | 0.6941 | 0.2506 |
| | | Always home | 56.0% | 0.6867 | 0.2468 |

*Snapshot as of 2026-12-27.* Elo is behind the baseline so far, but 100 games is far too few to judge. The standard error on accuracy is about ±5 points, and the gap in log loss is smaller than its own standard error. The backtest of all 613 games this season through the same date gives Elo 58.2% and always home 53.0%. The numbers are reported as they come, good or bad. The job has missed 15 games: 13 in its first two days, and one each on December 20 and 21, when no scheduled run finished before an early game. They can't be filled in afterwards, so they are counted as missed.

## How it's evaluated

- **No lookahead.** Every prediction uses only games played before it.
- **Time-based splits.** Tune on earlier seasons, score later seasons once. No random splits.
- **Probabilities, not just picks.** Log loss and Brier score check whether a 60% prediction is really worth 60%, and calibration is checked directly.
- **Fair baseline.** "Always pick home" uses the home win rate from earlier seasons, scored on exactly the same games.

More in [docs/DESIGN.md](docs/DESIGN.md).

## Quickstart

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m nhlpred.ingest           # pull 2015-16 through the current season (~5 min the first time)
python -m nhlpred.elo              # the results above, a backtest of the current season, calibration
pytest                             # run the tests (no network needed)
```

| Command | What it does |
|---|---|
| `python -m nhlpred.ingest --current` | Refresh only the season in progress |
| `python -m nhlpred.report` | Per-season data checks and the home-team baseline |
| `python -m nhlpred.tune_elo` | Re-run the grid search that chose Elo's settings |
| `python -m nhlpred.backtest` | Rebuild `reports/backtest.json`, the backtest tables the web page shows |
| `python -m nhlpred.daily --dry-run` | Show today's predictions without storing anything (only the scheduled job writes the live log) |

## How it works

```
NHL web API ──> nhl_api.py ──> games.py ──> db.py (SQLite) ──> elo.py ──> evaluate.py
                cached JSON    clean games   one row per game    ratings    scores vs. baseline
```

```
nhlpred/nhl_api.py       HTTP client: retries, timeouts, polite delay, disk cache for finished weeks
nhlpred/games.py         walks a season week by week, turns raw JSON into Game records
nhlpred/db.py            SQLite schema, upserts, the completed_games view used for results
nhlpred/ingest.py        command line entry point for pulling seasons
nhlpred/report.py        per-season data checks and the home-team baseline
nhlpred/elo.py           Elo ratings: a pre-game probability for every game, then an update
nhlpred/evaluate.py      accuracy, log loss, Brier and calibration for any model's predictions
nhlpred/tune_elo.py      grid search for Elo's settings on the validation seasons
nhlpred/backtest.py      scores every model on the validation and test seasons, saved for the web page
nhlpred/clock.py         UTC timestamps, and "today" as the league's Eastern date
nhlpred/predictions.py   the append-only live log: one prediction per game, never after puck drop
nhlpred/daily.py         the daily job: refresh results, predict today's games, grade the live record
nhlpred/watchdog.py      morning check that fails, and so emails, if any game yesterday went unpredicted
.github/workflows/       tests on every push; the daily job eleven times a day; the watchdog each morning
live/                    the live predictions and track record, written only by the daily job
tests/                   unit tests with recorded API responses and fake clients
docs/                    design notes and data quirks
```

## Data

Schedules and results come from the NHL's public web API (`api-web.nhle.com`). Requests are polite: a descriptive user agent, a short pause between calls, retries with backoff, and finished weeks cached so they are never fetched twice. Raw data stays local and is not committed. Seasons like 2019-20 (COVID) and the Arizona-to-Utah move need special handling; see [docs/DATA.md](docs/DATA.md).

This project is not affiliated with or endorsed by the NHL or any team.

## Roadmap

- [x] Schedule and results ingestion, tests, CI
- [x] Elo rating baseline: updated strictly in date order, tuned on validation, scored once on test
- [ ] Rolling team features: goal differential, shots, rest days, back-to-backs
- [ ] Logistic regression → LightGBM with time-based validation
- [x] Daily job: predict today's games before puck drop, grade yesterday's (live since 2026-12-10)
- [ ] API + React front end, deployed
