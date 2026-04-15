# game-state_prediction

This is my local NBA props project for forecasting both:

- full game stats
- second half stats

for:

- points
- assists
- rebounds

The six current targets are:

- `full_game_points`
- `full_game_assists`
- `full_game_rebounds`
- `second_half_points`
- `second_half_assists`
- `second_half_rebounds`

## What this app does

At a high level:

1. pull/normalize game data
2. engineer target-specific features
3. train multiple model families
4. evaluate model quality
5. run a Streamlit UI for live projections + line comparison
6. log prediction snapshots for CLV/ROI backtesting

The pipeline is target-aware end to end. It does **not** force one generic model for everything.

## Data + modeling notes

- Full-game and second-half targets are trained separately.
- Second-half training only uses rows with real split data (`split_quality == actual`).
- Invalid training rows (DNP / zero-minute / duplicate / flagged invalid) are excluded.
- Current model families:
  - `random_forest`
  - `xgboost`
  - `poisson`
  - `auto` (uses the best MAE model per target)

## Odds behavior

`src/odds_service.py` maps markets by target:

- `full_game_points` -> `player_points`
- `full_game_assists` -> `player_assists`
- `full_game_rebounds` -> `player_rebounds`
- second-half targets -> second-half candidate markets only

I intentionally avoid silently falling back from second-half selections to full-game markets.

## Providers

- `nba_api`
  - live scoreboard
  - live boxscore
  - play-by-play when available (used for better split context)
- `BallDontLie`
  - historical stats and player lookup
  - fallback recent history
- `The Odds API`
  - line + price data used in the app comparison

Provider capability configuration is in `src/config.py`.

## Environment vars

Required:

- `BALLDONTLIE_API_KEY`
- `ODDS_API_KEY`

## Common workflow

### 1) Rebuild real data/features

```bash
cd "/Users/wchoudhury/Desktop/Personal Projects/game-state_prediction"
./.venv/bin/python src/ingest.py --mode real --start-date 2025-11-01 --end-date 2026-03-31
./.venv/bin/python src/features.py --source real
```

### 2) Train all targets

```bash
for target in second_half_points full_game_points second_half_assists full_game_assists second_half_rebounds full_game_rebounds; do
  ./.venv/bin/python src/train.py --prediction-target "$target" --model-type all --training-source real
done
```

### 3) Evaluate all targets

```bash
for target in second_half_points full_game_points second_half_assists full_game_assists second_half_rebounds full_game_rebounds; do
  ./.venv/bin/python src/evaluate.py --prediction-target "$target" --model-type all --training-source real
done
```

### 4) Run app

```bash
./.venv/bin/python -m streamlit run app/streamlit_app.py
```

## Market backtesting loop (new)

The app now logs each prediction snapshot with line/price context to:

- `outputs/prediction_log.csv`

Then you can backtest edge quality:

```bash
./.venv/bin/python src/market_backtest.py --min-edge 0.75 --default-odds -110
```

Outputs:

- `outputs/market_backtest_details.csv`
- `outputs/market_backtest_summary.csv`

Backtest summary includes:

- hit rate
- push rate
- average edge
- average CLV proxy (entry line vs latest logged line)
- ROI
- total units

## Useful outputs

- `outputs/model_metrics_<target>.csv`
- `outputs/evaluation_metrics_<target>.csv`
- `outputs/predictions_vs_actual_<target>_<model>.csv`
- `outputs/evaluation_by_player_<target>_<model>.csv`
- `outputs/feature_importance_<target>_<model>.csv`
- `outputs/prediction_log.csv`
- `outputs/market_backtest_summary.csv`

## Current limitations

- Real second-half quality still depends heavily on play-by-play availability.
- NBA player-prop market structure can change quickly across books/providers.
- Backtest CLV is based on logged snapshots; it gets better as logging history gets longer.
