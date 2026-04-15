# Fake Or Sample Dependency Report

This report lists code paths that still use sample, mock, fallback, or estimated halftime data.

| File | Function | What is fake or estimated | Affects |
| --- | --- | --- | --- |
| `src/ingest.py` | `generate_sample_raw_data` | Synthetic sample historical games, halftime splits, and box-score features. | training, evaluation, UI |
| `src/ingest.py` | `estimate_first_half_bundle` | Proportional first-half points, assists, rebounds, FGA, FTA, and halftime margin estimates derived from full-game box scores. | training, evaluation, UI |
| `src/ingest.py` | `estimate_first_half_minutes` | Estimated first-half minutes derived as 52% of full-game minutes. | training, evaluation, UI |
| `src/ingest.py` | `normalize_real_stat_row` | Falls back from actual play-by-play halftime context to estimated first-half bundle when true split data is unavailable. | training, evaluation, UI |
| `src/features.py` | `build_training_datasets` | Supports `sample` source and persists sample-derived feature/training frames. | training, evaluation |
| `src/train.py` | `load_training_frame / train_models` | Supports `training_source=sample`, allowing synthetic model training. | training, evaluation |
| `src/data_service.py` | `NBADataService.__init__ / _get_sample_*` | Sample-mode app data path for games, players, context, and recent history. | UI |
| `src/data_service.py` | `_normalize_history_row_from_balldontlie` | Estimated first-half bundle and second-half splits for recent-history fallback rows returned from BallDontLie stats. | UI |
| `src/data_service.py` | `_get_local_recent_history` | Derives second-half stats as full-game minus stored first-half values, which are estimated on non-actual historical rows. | UI |
| `app/streamlit_app.py` | `sidebar Data Mode / _build_prediction_payload` | UI exposes `sample` mode and previously default-filled missing second-half context with zeros; now blocked for real-only 2H use. | UI |
| `src/config.py` | `RAW_SAMPLE_DATA_PATH / FEATURE_FRAME_SAMPLE_PATH` | Dedicated sample-data storage paths that can feed training and UI flows. | training, evaluation, UI |
