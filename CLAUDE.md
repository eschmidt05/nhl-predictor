# NHL Predictor

Pre-game NHL win probabilities, tested against simple baselines, plus a live record that a GitHub Actions job commits before each game. Results, commands and the file list are in `README.md`, design decisions in `docs/DESIGN.md`, and data quirks in `docs/DATA.md`.

## Commands

Windows, PowerShell, from the project root. Call the virtual environment's Python by path: activating it doesn't carry over between Claude's shell calls, and the system `python` has no pytest.

- All tests: `.venv\Scripts\python.exe -m pytest`
- One test file: `.venv\Scripts\python.exe -m pytest tests/test_elo.py`
- Any module: `.venv\Scripts\python.exe -m nhlpred.<module>`

Run all the tests before saying a code change is done.

## Rules that keep results honest

These matter more than anything else in the project. Flag any code that breaks them.

- **No lookahead.** Features for a game may only use games played on earlier dates. Ratings like Elo must record the pre-game probability *before* updating on that game's result.
- **Time-based splits only.** Train on earlier seasons and test on later ones. Never use random train/test splits or shuffled k-fold on games.
- **Test seasons are scored once, after settings are frozen.** While a model is still changing, score it on `VALIDATION_SEASONS` only. `nhlpred.elo`, `nhlpred.tune_elo` and `nhlpred.backtest` all print test scores, so don't add an unfinished model to them.
- **Elo settings are frozen** at k=11, home_adv=25, carry_over=0.8, chosen on validation by `tune_elo.py`. Don't change them in response to test scores or the live record, which is still a small, noisy sample.
- **Always compare to baselines.** Report results next to "always pick home team" and Elo, through `evaluate.py`. Use log loss and Brier score along with accuracy, and check calibration. Single-game NHL prediction tops out around 62% accuracy, so be skeptical of anything above that.
- **Trust only final scores.** `games` stores scores only when `game_state` is `OFF`/`FINAL`. Use `completed_games` for training labels.

## Live record

Only GitHub Actions writes `live/predictions.csv` and `live/track_record.json`. Their commit history is the proof that each prediction came before its game, and a second writer or a hand edit would break it.

- Run the daily job locally only as `nhlpred.daily --dry-run`. Without the flag it writes to `live/`.
- The bot pushes to `main` every day, so a local checkout is usually behind. Fetch before quoting live numbers.

## Data rules for code

- `game_date` is the league's Eastern calendar date (from the schedule), not the UTC start time.
- Key teams by abbreviation, not numeric id. Arizona (ARI) became Utah (UTA).
- The NHL API is unofficial. If a field is missing or renamed, fix the parser and add a fixture-based test for that case.

## Conventions

- Python 3.10+, type hints. Docstrings should explain *why*, not restate the code.
- Tests must not hit the network: use fixtures or fake clients (see `tests/fakes.py`).
- Add dependencies to `requirements.txt` only when code actually uses them.
- Keep the README's roadmap checkboxes, file list and results tables up to date as steps finish.
