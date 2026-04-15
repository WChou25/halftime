"""Training workflow for all supported NBA prop prediction targets."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_PREDICTION_TARGET,
    FEATURE_COLUMN_MAP,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN_MAP,
    model_path,
    training_data_path,
)
from src.targets import PREDICTION_TARGETS
from src.utils import ensure_directories, load_csv, log, save_csv, save_json, save_model

MODEL_TYPES = ('random_forest', 'xgboost', 'poisson')
TRAIN_OPTIONS = (*MODEL_TYPES, 'all')
TRAINING_SOURCES = ('sample', 'real')


def build_model(model_type: str) -> Any:
    if model_type == 'random_forest':
        return RandomForestRegressor(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if model_type == 'xgboost':
        return XGBRegressor(
            n_estimators=550,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective='count:poisson',
            random_state=RANDOM_STATE,
            reg_alpha=0.1,
            reg_lambda=1.5,
        )
    if model_type == 'poisson':
        return make_pipeline(
            StandardScaler(),
            PoissonRegressor(alpha=0.001, max_iter=5000),
        )
    raise ValueError(f'Unsupported model_type: {model_type}')


def load_training_frame(prediction_target: str, training_source: str) -> pd.DataFrame:
    path = training_data_path(prediction_target, training_source)
    if not path.exists():
        raise FileNotFoundError(
            f'Training dataset not found: {path}. '
            'Build it first with `python src/features.py --source sample|real`.'
        )
    return load_csv(path)


def split_training_data(
    df: pd.DataFrame,
    prediction_target: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    feature_columns = FEATURE_COLUMN_MAP[prediction_target]
    target_column = TARGET_COLUMN_MAP[prediction_target]
    ordered = df.sort_values(['game_date', 'player_name']).reset_index(drop=True)
    if len(ordered) < 10:
        raise ValueError(f'Not enough rows to train {prediction_target}: {len(ordered)}')
    test_size = max(int(len(ordered) * 0.2), 1)
    train_df = ordered.iloc[:-test_size].copy()
    test_df = ordered.iloc[-test_size:].copy()
    return train_df[feature_columns], test_df[feature_columns], train_df[target_column], test_df[target_column], train_df, test_df


def build_sample_weights(y_train: pd.Series, train_df: pd.DataFrame, prediction_target: str) -> np.ndarray:
    median_target = float(np.median(np.maximum(y_train.to_numpy(dtype=float), 0.0))) if len(y_train) else 1.0
    baseline = max(median_target, 1.0)
    weights = 1.0 + np.clip(y_train.to_numpy(dtype=float) / baseline, 0.0, 3.0)

    # Recency weighting to better capture rotation/role shifts.
    game_dates = pd.to_datetime(train_df['game_date'], errors='coerce')
    max_date = game_dates.max()
    if pd.notna(max_date):
        days_ago = (max_date - game_dates).dt.days.fillna(30).clip(lower=0)
        recency_multiplier = np.exp(-days_ago.to_numpy(dtype=float) / 45.0)
        weights *= (0.75 + 0.5 * recency_multiplier)

    # Downweight low-minute samples that often represent unstable roles.
    minutes = pd.to_numeric(train_df.get('full_game_minutes'), errors='coerce').fillna(0.0).to_numpy(dtype=float)
    low_minutes_multiplier = np.where(minutes < 14.0, 0.65, np.where(minutes < 20.0, 0.85, 1.0))
    weights *= low_minutes_multiplier

    # Slight boost for late-season/play-in/playoff style environments.
    leverage = pd.to_numeric(train_df.get('high_leverage_phase_flag', 0.0), errors='coerce').fillna(0.0).to_numpy(dtype=float)
    weights *= (1.0 + 0.12 * leverage)
    return weights


def fit_post_calibration(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    y = y_true.to_numpy(dtype=float)
    x = np.asarray(predictions, dtype=float)
    if len(y) < 2 or np.std(x) < 1e-8:
        return {'slope': 1.0, 'intercept': 0.0}
    slope, intercept = np.polyfit(x, y, 1)
    bounded_slope = float(np.clip(slope, 0.7, 1.3))
    return {'slope': bounded_slope, 'intercept': float(intercept)}


def apply_post_calibration(predictions: np.ndarray, calibration: dict[str, float] | None) -> np.ndarray:
    if not calibration:
        return np.asarray(predictions, dtype=float)
    slope = float(calibration.get('slope', 1.0))
    intercept = float(calibration.get('intercept', 0.0))
    return np.asarray(predictions, dtype=float) * slope + intercept


def build_player_residual_adjustments(
    train_df: pd.DataFrame,
    y_train: pd.Series,
    predictions: np.ndarray,
) -> dict[str, float]:
    residual_df = pd.DataFrame(
        {
            'player_name': train_df['player_name'].astype(str).to_numpy(),
            'residual': y_train.to_numpy(dtype=float) - np.asarray(predictions, dtype=float),
        }
    )
    grouped = residual_df.groupby('player_name').agg(mean_residual=('residual', 'mean'), games=('residual', 'size')).reset_index()
    adjustment_map: dict[str, float] = {}
    shrinkage_k = 8.0
    for row in grouped.itertuples(index=False):
        games = float(row.games)
        if games < 3:
            continue
        shrink = games / (games + shrinkage_k)
        adjustment_map[str(row.player_name)] = float(row.mean_residual) * shrink
    return adjustment_map


def apply_player_residual_adjustments(
    predictions: np.ndarray,
    context_df: pd.DataFrame,
    adjustments: dict[str, float] | None,
) -> np.ndarray:
    if not adjustments:
        return np.asarray(predictions, dtype=float)
    player_names = context_df['player_name'].astype(str).tolist()
    adjusted = np.asarray(predictions, dtype=float).copy()
    for idx, player_name in enumerate(player_names):
        adjusted[idx] += float(adjustments.get(player_name, 0.0))
    return adjusted


def fit_model(model: Any, model_type: str, x_train: pd.DataFrame, y_train: pd.Series, sample_weight: np.ndarray) -> Any:
    if model_type == 'poisson':
        model.fit(x_train, y_train, poissonregressor__sample_weight=sample_weight)
        return model
    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model


def evaluate_predictions(predictions: np.ndarray, y_test: pd.Series) -> dict[str, float]:
    residuals = y_test.to_numpy(dtype=float) - predictions
    return {
        'mae': float(mean_absolute_error(y_test, predictions)),
        'rmse': float(np.sqrt(mean_squared_error(y_test, predictions))),
        'mean_prediction': float(np.mean(predictions)),
        'mean_actual': float(np.mean(y_test)),
        'residual_mean': float(np.mean(residuals)),
        'residual_std': float(np.std(residuals)),
        'residual_median': float(np.median(residuals)),
        'residual_p10': float(np.quantile(residuals, 0.10)),
        'residual_p90': float(np.quantile(residuals, 0.90)),
    }


def save_feature_importance(model: Any, prediction_target: str, model_type: str) -> None:
    if not hasattr(model, 'feature_importances_'):
        return
    importance_df = pd.DataFrame(
        {
            'feature': FEATURE_COLUMN_MAP[prediction_target],
            'importance': model.feature_importances_,
        }
    ).sort_values('importance', ascending=False)
    save_csv(importance_df, OUTPUTS_DIR / f'feature_importance_{prediction_target}_{model_type}.csv')


def build_training_metadata(
    df: pd.DataFrame,
    prediction_target: str,
    model_type: str,
    training_source: str,
) -> dict[str, Any]:
    return {
        'prediction_target': prediction_target,
        'model_type': model_type,
        'training_source': training_source,
        'row_count': int(len(df)),
        'unique_player_count': int(df['player_name'].nunique()),
        'source_provider_counts': df['source_provider'].astype(str).value_counts(dropna=False).to_dict(),
        'source_quality_counts': df['source_quality'].astype(str).value_counts(dropna=False).to_dict(),
        'split_quality_counts': df['split_quality'].astype(str).value_counts(dropna=False).to_dict(),
        'train_date': datetime.now(timezone.utc).isoformat(),
        'feature_columns': FEATURE_COLUMN_MAP[prediction_target],
        'player_names': sorted(df['player_name'].astype(str).dropna().unique().tolist()),
    }


def save_training_outputs(
    *,
    model: Any,
    prediction_target: str,
    model_type: str,
    metadata: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    artifact_path = model_path(prediction_target, model_type)
    save_model(model, artifact_path)
    save_json(metadata, artifact_path.with_suffix('.json'))
    save_json({'prediction_target': prediction_target, 'model_type': model_type, **metrics}, OUTPUTS_DIR / f'training_metrics_{prediction_target}_{model_type}.json')
    save_feature_importance(model, prediction_target=prediction_target, model_type=model_type)


def train_models(
    *,
    model_type: str = 'random_forest',
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
    training_source: str = 'real',
) -> pd.DataFrame:
    if prediction_target not in PREDICTION_TARGETS:
        raise ValueError(f'Unsupported prediction_target: {prediction_target}')
    ensure_directories([OUTPUTS_DIR, Path(model_path(prediction_target, 'random_forest')).parent])

    df = load_training_frame(prediction_target=prediction_target, training_source=training_source)
    x_train, x_test, y_train, y_test, train_df, test_df = split_training_data(df=df, prediction_target=prediction_target)
    weights = build_sample_weights(y_train, train_df, prediction_target)

    model_types = list(MODEL_TYPES) if model_type == 'all' else [model_type]
    metrics_rows: list[dict[str, Any]] = []

    for current_model_type in model_types:
        model = build_model(current_model_type)
        fit_model(model, current_model_type, x_train, y_train, weights)
        train_predictions = np.asarray(model.predict(x_train), dtype=float)
        post_calibration = fit_post_calibration(y_train, train_predictions)
        calibrated_train_predictions = apply_post_calibration(train_predictions, post_calibration)
        player_adjustments = build_player_residual_adjustments(train_df, y_train, calibrated_train_predictions)
        predictions = apply_post_calibration(model.predict(x_test), post_calibration)
        predictions = apply_player_residual_adjustments(predictions, test_df, player_adjustments)
        predictions = np.maximum(predictions, 0.0)
        metrics = evaluate_predictions(predictions, y_test)
        metadata = build_training_metadata(df=df, prediction_target=prediction_target, model_type=current_model_type, training_source=training_source)
        metadata['post_calibration'] = post_calibration
        metadata['player_residual_adjustments'] = player_adjustments
        save_training_outputs(
            model=model,
            prediction_target=prediction_target,
            model_type=current_model_type,
            metadata=metadata,
            metrics=metrics,
        )
        metrics_rows.append({'prediction_target': prediction_target, 'model_type': current_model_type, **metrics})
        log(
            f'{prediction_target} | {current_model_type} | {training_source}: '
            f"MAE={metrics['mae']:.3f} | RMSE={metrics['rmse']:.3f}"
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values('rmse').reset_index(drop=True)
    save_csv(metrics_df, OUTPUTS_DIR / f'model_metrics_{prediction_target}.csv')
    save_json(
        {
            'prediction_target': prediction_target,
            'best_model_type': str(metrics_df.iloc[0]['model_type']),
            'models': metrics_df.to_dict(orient='records'),
        },
        OUTPUTS_DIR / f'training_metrics_{prediction_target}.json',
    )
    return metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train target-aware NBA prediction models.')
    parser.add_argument('--model-type', choices=TRAIN_OPTIONS, default='all')
    parser.add_argument('--prediction-target', choices=PREDICTION_TARGETS, default=DEFAULT_PREDICTION_TARGET)
    parser.add_argument('--training-source', choices=TRAINING_SOURCES, default='real')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train_models(
        model_type=args.model_type,
        prediction_target=args.prediction_target,
        training_source=args.training_source,
    )
