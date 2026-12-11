# Data

## Source

Schedules and results come from the NHL's public web API, `https://api-web.nhle.com/v1/schedule/{date}`, which returns about a week of games per request. It is free but unofficial and undocumented, so it could change without notice. The tests pin down the response format this code expects, using fixtures modelled on real responses.

Seasons from 2015-16 onward are pulled. Only regular-season and playoff games are kept; preseason games are dropped.

## Quirks worth knowing

- **2019-20** was cut short by COVID, so teams played different numbers of games, and the playoffs ran into September.
- **2020-21** started in January, had 56-game seasons and used temporary divisions. The season walk starts on September 1 and filters by season id, so it handles a January start.
- **2026-27** is the first 84-game season.
- **Arizona → Utah:** the Coyotes (ARI) stopped playing after 2023-24, and Utah (UTA) started in 2024-25. Utah's numeric team id changed again with its 2025-26 rename, so teams are keyed by abbreviation.
- **Expansion teams:** Vegas (VGK) joined in 2017-18 and Seattle (SEA) in 2021-22. New teams start Elo at the league average.
- **Shootout scoring:** the shootout winner is credited one goal in the final score, so `home_score > away_score` always identifies the winner.
- **Postponed games** appear twice in the schedule, under the original date and again under the new one. The later listing is kept, unless only the earlier one has a final score.
- **Game states:** only `FINAL` and `OFF` mean a game is finished. Anything else (`FUT`, `PRE`, `LIVE`, `CRIT`) has no trusted score, so its score is stored as empty.
