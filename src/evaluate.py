"""Evaluation workflow for saved target-aware NBA prop models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_PREDICTION_TARGET, OUTPUTS_DIR, TARGET_COLUMN_MAP
from src.predict import load_model_metadata, resolve_model_path
from src.targets import PREDICTION_TARGETS
from src.train import (
    MODEL_TYPES,
    TRAINING_SOURCES,
    apply_player_residual_adjustments,
    load_training_frame,
    split_training_data,
)
from src.utils import ensure_directories, load_model, log, save_csv, save_json


def _build_prediction_frame(df: pd.DataFrame, test_df: pd.DataFrame, actuals: pd.Series, predictions: np.ndarray) -> pd.DataFrame:
    prediction_df = test_df.copy()
    prediction_df['actual'] = actuals.to_numpy(dtype=float)
    prediction_df['prediction'] = predictions
    prediction_df['residual'] = prediction_df['actual'] - prediction_df['prediction']
    prediction_df['absolute_error'] = prediction_df['residual'].abs()
    return prediction_df


def _metrics_from_predictions(prediction_df: pd.DataFrame, model_type: str, prediction_target: str) -> dict[str, float | str]:
    residuals = prediction_df['residual'].to_numpy(dtype=float)
    return {
        'model_type': model_type,
        'prediction_target': prediction_target,
        'mae': float(mean_absolute_error(prediction_df['actual'], prediction_df['prediction'])),
        'rmse': float(np.sqrt(mean_squared_error(prediction_df['actual'], prediction_df['prediction']))),
        'mean_prediction': float(prediction_df['prediction'].mean()),
        'mean_actual': float(prediction_df['actual'].mean()),
        'residual_mean': float(np.mean(residuals)),
        'residual_std': float(np.std(residuals)),
        'residual_median': float(np.median(residuals)),
        'residual_p10': float(np.quantile(residuals, 0.10)),
        'residual_p90': float(np.quantile(residuals, 0.90)),
    }


def _apply_post_calibration(predictions: np.ndarray, metadata: dict[str, object]) -> np.ndarray:
    calibration = metadata.get('post_calibration') if isinstance(metadata, dict) else None
    if not isinstance(calibration, dict):
        return np.asarray(predictions, dtype=float)
    slope = float(calibration.get('slope', 1.0))
    intercept = float(calibration.get('intercept', 0.0))
    return np.asarray(predictions, dtype=float) * slope + intercept


def _save_group_breakdowns(prediction_df: pd.DataFrame, model_type: str, prediction_target: str) -> None:
    by_player = (
        prediction_df.groupby('player_name')
        .agg(
            games=('player_name', 'size'),
            mae=('absolute_error', 'mean'),
            rmse=('residual', lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mean_residual=('residual', 'mean'),
        )
        .reset_index()
        .sort_values(['mae', 'games'], ascending=[False, False])
    )
    save_csv(by_player, OUTPUTS_DIR / f'evaluation_by_player_{prediction_target}_{model_type}.csv')

    by_quality = (
        prediction_df.groupby('split_quality')
        .agg(
            games=('split_quality', 'size'),
            mae=('absolute_error', 'mean'),
            rmse=('residual', lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mean_residual=('residual', 'mean'),
        )
        .reset_index()
        .sort_values('mae', ascending=False)
    )
    save_csv(by_quality, OUTPUTS_DIR / f'evaluation_by_split_quality_{prediction_target}_{model_type}.csv')


def evaluate_saved_models(
    *,
    model_type: str = 'all',
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
    training_source: str = 'real',
) -> pd.DataFrame:
    if prediction_target not in PREDICTION_TARGETS:
        raise ValueError(f'Unsupported prediction_target: {prediction_target}')
    ensure_directories([OUTPUTS_DIR])

    df = load_training_frame(prediction_target=prediction_target, training_source=training_source)
    _, x_test, _, y_test, _, test_df = split_training_data(df=df, prediction_target=prediction_target)

    model_types = list(MODEL_TYPES) if model_type == 'all' else [model_type]
    metrics_rows: list[dict[str, float | str]] = []

    for current_model_type in model_types:
        model = load_model(resolve_model_path(prediction_target=prediction_target, model_type=current_model_type))
        metadata = load_model_metadata(prediction_target=prediction_target, model_type=current_model_type)
        predictions = _apply_post_calibration(np.asarray(model.predict(x_test), dtype=float), metadata)
        predictions = apply_player_residual_adjustments(
            predictions,
            test_df,
            metadata.get('player_residual_adjustments') if isinstance(metadata, dict) else None,
        )
        predictions = np.maximum(predictions, 0.0)
        prediction_df = _build_prediction_frame(df=df, test_df=test_df, actuals=y_test, predictions=predictions)
        save_csv(prediction_df, OUTPUTS_DIR / f'predictions_vs_actual_{prediction_target}_{current_model_type}.csv')
        _save_group_breakdowns(prediction_df, current_model_type, prediction_target)

        metrics = _metrics_from_predictions(prediction_df, current_model_type, prediction_target)
        metrics_rows.append(metrics)
        save_json(metrics, OUTPUTS_DIR / f'residual_summary_{prediction_target}_{current_model_type}.json')
        log(
            f'{prediction_target} | {current_model_type} | {training_source}: '
            f"MAE={metrics['mae']:.3f} | RMSE={metrics['rmse']:.3f}"
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values('rmse').reset_index(drop=True)
    save_csv(metrics_df, OUTPUTS_DIR / f'evaluation_metrics_{prediction_target}.csv')
    save_json(
        {
            'prediction_target': prediction_target,
            'models': metrics_df.to_dict(orient='records'),
        },
        OUTPUTS_DIR / f'evaluation_summary_{prediction_target}.json',
    )
    return metrics_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate saved target-aware NBA models.')
    parser.add_argument('--model-type', choices=(*MODEL_TYPES, 'all'), default='all')
    parser.add_argument('--prediction-target', choices=PREDICTION_TARGETS, default=DEFAULT_PREDICTION_TARGET)
    parser.add_argument('--training-source', choices=TRAINING_SOURCES, default='real')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    evaluate_saved_models(
        model_type=args.model_type,
        prediction_target=args.prediction_target,
        training_source=args.training_source,
    )
