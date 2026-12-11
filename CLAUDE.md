# NHL Predictor

Project overview, results, layout and commands: @README.md
Design decisions and data quirks: `docs/DESIGN.md`, `docs/DATA.md`.

## Status

- Elo settings are frozen at k=11, home_adv=25, carry_over=0.8 (chosen on validation by `tune_elo.py`). Don't retune them while looking at test scores.
- Keep the README roadmap checkboxes and Results table up to date as steps finish.

## Environment

Windows, PowerShell. Activate with `.venv\Scripts\Activate.ps1`. Run modules from the project root with `python -m nhlpred.<module>`.

## Rules that keep results honest

These matter more than anything else in the project. Flag any code that breaks them.

- **No lookahead.** Features for a game may only use games played on earlier dates. Ratings like Elo must record the pre-game probability *before* updating on that game's result.
- **Time-based splits only.** Train on earlier seasons and test on later ones. Never use random train/test splits or shuffled k-fold on games. Test seasons are scored once, after settings are frozen.
- **Always compare to baselines.** Report results next to "always pick home team" and Elo, through `evaluate.py`. Use log loss and Brier score along with accuracy, and check calibration. Single-game NHL prediction tops out around 62% accuracy, so be skeptical of anything above that.
- **Trust only final scores.** `games` stores scores only when `game_state` is `OFF`/`FINAL`. Use `completed_games` for training labels.

## Data rules for code

- `game_date` is the league's Eastern calendar date (from the schedule), not the UTC start time.
- Key teams by abbreviation, not numeric id. Arizona (ARI) became Utah (UTA).
- The NHL API is unofficial. If a field is missing or renamed, fix the parser and add a fixture-based test for that case.

## Conventions

- Python 3.10+, type hints, small functions. Docstrings should explain *why*, not restate the code.
- Tests must not hit the network: use fixtures or fake clients (see `tests/fakes.py`).
- Add dependencies to `requirements.txt` only when code actually uses them.
- Run `pytest` before saying a change is done.
- `CLAUDE.local.md` holds personal notes and must stay out of git. If it isn't listed in `.gitignore`, add it.
