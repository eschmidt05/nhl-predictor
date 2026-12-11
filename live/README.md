# live/

The live track record. The scheduled GitHub Actions workflow writes these files; nobody edits them by hand.

| File | What it is |
|---|---|
| `predictions.csv` | The prediction log. One row per game and model, written before the game starts. Rows are only ever added. |
| `track_record.json` | A summary rebuilt from the log and the final scores on every run: the running record, the latest graded games and the current ratings. |

Each row of `predictions.csv` was committed by the workflow before its game began, so the commit history shows when every prediction was made.

Backtest results are a different thing and live in `reports/`.
