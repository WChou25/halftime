"""Prediction helpers for all supported NBA stat targets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from xgboost import DMatrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_PREDICTION_TARGET, FEATURE_COLUMN_MAP, model_path
from src.targets import PREDICTION_TARGETS, format_prediction_target, get_target_spec
from src.utils import load_model, safe_float

MODEL_FAMILIES = ('auto', 'random_forest', 'xgboost', 'poisson', 'combined_ensemble')


def _build_feature_frame(input_dict: dict[str, Any], prediction_target: str) -> pd.DataFrame:
    feature_columns = FEATURE_COLUMN_MAP[prediction_target]
    missing = [column for column in feature_columns if column not in input_dict]
    if missing:
        raise ValueError(f'Missing required inputs: {missing}')

    row: dict[str, float] = {}
    for column in feature_columns:
        value = safe_float(input_dict.get(column))
        if value is None:
            raise ValueError(f'Invalid numeric value for {column}')
        row[column] = float(value)
    return pd.DataFrame([row], columns=feature_columns)


def resolve_model_path(
    *,
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
    model_type: str | None = None,
    model_path_override: str | Path | None = None,
) -> Path:
    if model_path_override is not None:
        return Path(model_path_override)
    normalized_target = str(prediction_target or DEFAULT_PREDICTION_TARGET).strip().lower()
    if normalized_target not in PREDICTION_TARGETS:
        raise ValueError(f'Unsupported prediction_target: {prediction_target}')
    normalized_model_type = str(model_type or 'random_forest').strip().lower()
    if normalized_model_type not in {'random_forest', 'xgboost', 'poisson'}:
        raise ValueError(f'Unsupported model_type: {model_type}')
    return model_path(normalized_target, normalized_model_type)


def resolve_best_model_type(prediction_target: str) -> str:
    normalized_target = str(prediction_target or DEFAULT_PREDICTION_TARGET).strip().lower()
    summary_path = Path(__file__).resolve().parents[1] / 'outputs' / f'training_metrics_{normalized_target}.json'
    if not summary_path.exists():
        return 'random_forest'
    try:
        payload = json.loads(summary_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return 'random_forest'
    candidate = str(payload.get('best_model_type') or '').strip().lower()
    return candidate if candidate in {'random_forest', 'xgboost', 'poisson'} else 'random_forest'


def resolve_available_model_type(prediction_target: str, preferred_model_type: str | None = None) -> str:
    normalized_target = str(prediction_target or DEFAULT_PREDICTION_TARGET).strip().lower()
    candidates: list[str] = []
    preferred = str(preferred_model_type or '').strip().lower()
    if preferred in {'random_forest', 'xgboost', 'poisson'}:
        candidates.append(preferred)
    best = resolve_best_model_type(normalized_target)
    if best not in candidates:
        candidates.append(best)
    for fallback in ('poisson', 'random_forest', 'xgboost'):
        if fallback not in candidates:
            candidates.append(fallback)
    for model_family in candidates:
        if resolve_model_path(prediction_target=normalized_target, model_type=model_family).exists():
            return model_family
    return 'random_forest'


def resolve_component_model_paths(prediction_target: str, model_type: str | None = None) -> dict[str, Path]:
    normalized_model_type = str(model_type or 'random_forest').strip().lower()
    if normalized_model_type == 'combined_ensemble':
        return {
            'random_forest': resolve_model_path(prediction_target=prediction_target, model_type='random_forest'),
            'xgboost': resolve_model_path(prediction_target=prediction_target, model_type='xgboost'),
        }
    return {normalized_model_type: resolve_model_path(prediction_target=prediction_target, model_type=normalized_model_type)}


def load_model_metadata(
    *,
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
    model_type: str | None = None,
) -> dict[str, Any]:
    normalized_model_type = str(model_type or 'random_forest').strip().lower()
    if normalized_model_type == 'combined_ensemble':
        return {
            'model_family': 'combined_ensemble',
            'component_metadata': {
                family: load_model_metadata(prediction_target=prediction_target, model_type=family)
                for family in ('random_forest', 'xgboost')
            },
        }
    metadata_path = resolve_model_path(prediction_target=prediction_target, model_type=model_type).with_suffix('.json')
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding='utf-8'))


def _apply_post_calibration(value: float, metadata: dict[str, Any]) -> float:
    calibration = metadata.get('post_calibration') if isinstance(metadata, dict) else None
    if not isinstance(calibration, dict):
        return float(value)
    slope = float(calibration.get('slope', 1.0))
    intercept = float(calibration.get('intercept', 0.0))
    return float(value) * slope + intercept


def _apply_player_adjustment(value: float, metadata: dict[str, Any], input_dict: dict[str, Any]) -> float:
    adjustments = metadata.get('player_residual_adjustments') if isinstance(metadata, dict) else None
    if not isinstance(adjustments, dict):
        return float(value)
    player_name = str(input_dict.get('player_name') or '').strip()
    if not player_name:
        return float(value)
    return float(value) + float(adjustments.get(player_name, 0.0))


def _load_residual_bias_offset(prediction_target: str, model_type: str) -> float:
    path = Path(__file__).resolve().parents[1] / 'outputs' / f'residual_summary_{prediction_target}_{model_type}.json'
    if not path.exists():
        return 0.0
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return 0.0
    return float(safe_float(payload.get('residual_mean'), 0.0) or 0.0)


def _load_residual_summary(prediction_target: str, model_type: str) -> dict[str, float]:
    path = Path(__file__).resolve().parents[1] / 'outputs' / f'residual_summary_{prediction_target}_{model_type}.json'
    if not path.exists():
        return {'mae': 1.5, 'residual_std': 1.0}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return {'mae': 1.5, 'residual_std': 1.0}
    return {
        'mae': float(safe_float(payload.get('mae'), 1.5) or 1.5),
        'residual_std': float(safe_float(payload.get('residual_std'), 1.0) or 1.0),
    }


def _apply_market_anchor(projection: float, line: float | None, mae: float) -> float:
    if line is None:
        return float(projection)
    # Keep some market anchoring, but avoid drowning out model signal.
    anchor_weight = float(min(max(mae / (mae + 5.0), 0.12), 0.5))
    return (1.0 - anchor_weight) * float(projection) + anchor_weight * float(line)


def get_model_driver_rows(input_dict: dict[str, Any], prediction_target: str) -> list[dict[str, Any]]:
    return [
        {'feature': column, 'value': round(float(safe_float(input_dict.get(column), 0.0) or 0.0), 4)}
        for column in FEATURE_COLUMN_MAP[prediction_target]
    ]


def get_tree_feature_contributions(
    input_dict: dict[str, Any],
    *,
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
    model_type: str | None = None,
) -> dict[str, Any]:
    normalized_target = str(prediction_target or DEFAULT_PREDICTION_TARGET).strip().lower()
    normalized_model_type = str(model_type or 'random_forest').strip().lower()
    if normalized_model_type == 'auto':
        normalized_model_type = resolve_best_model_type(normalized_target)
    if normalized_model_type == 'combined_ensemble':
        normalized_model_type = 'xgboost'
    if normalized_model_type != 'xgboost':
        return {'available': False, 'reason': 'Tree contributions are available only for xgboost models.'}

    resolved_model_path = resolve_model_path(prediction_target=prediction_target, model_type=normalized_model_type)
    if not resolved_model_path.exists():
        return {'available': False, 'reason': 'Model artifact not found.'}

    model = load_model(resolved_model_path)
    feature_frame = _build_feature_frame(input_dict, prediction_target=prediction_target)
    try:
        booster = model.get_booster()
        contribs = booster.predict(DMatrix(feature_frame), pred_contribs=True)[0]
    except Exception as exc:
        return {'available': False, 'reason': f'Could not compute xgboost contributions: {exc}'}

    rows = [
        {
            'feature': feature,
            'value': round(float(feature_frame.iloc[0][feature]), 4),
            'contribution': round(float(contrib), 4),
        }
        for feature, contrib in zip(FEATURE_COLUMN_MAP[prediction_target], contribs[:-1], strict=False)
    ]
    rows.sort(key=lambda row: abs(row['contribution']), reverse=True)
    return {'available': True, 'base_value': round(float(contribs[-1]), 4), 'rows': rows}


def predict_target(
    input_dict: dict[str, Any],
    *,
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
    model_type: str | None = None,
) -> dict[str, Any]:
    normalized_target = str(prediction_target or DEFAULT_PREDICTION_TARGET).strip().lower()
    if normalized_target not in PREDICTION_TARGETS:
        raise ValueError(f'Unsupported prediction_target: {prediction_target}')

    normalized_model_type = str(model_type or 'random_forest').strip().lower()
    if normalized_model_type == 'auto':
        normalized_model_type = resolve_available_model_type(normalized_target)
    feature_frame = _build_feature_frame(input_dict, prediction_target=normalized_target)
    line = safe_float(input_dict.get('line'))
    spec = get_target_spec(normalized_target)

    if normalized_model_type == 'combined_ensemble':
        component_paths = resolve_component_model_paths(normalized_target, normalized_model_type)
        component_predictions: dict[str, float] = {}
        for family, path in component_paths.items():
            if not path.exists():
                raise FileNotFoundError(f'Model artifact not found: {path}')
            raw_prediction = float(load_model(path).predict(feature_frame)[0])
            metadata = load_model_metadata(prediction_target=normalized_target, model_type=family)
            component_predictions[family] = max(_apply_post_calibration(raw_prediction, metadata), 0.0)
        projection = round(sum(component_predictions.values()) / len(component_predictions), 6)
        response = {
            'prediction_target': normalized_target,
            'projected_value': projection,
            'projected_points': projection if spec.stat_type == 'points' else None,
            'projected_stat': projection,
            'stat_type': spec.stat_type,
            'target_scope': spec.target_scope,
            'model_type': normalized_model_type,
            'component_model_paths': {family: str(path) for family, path in component_paths.items()},
            'rf_prediction': component_predictions.get('random_forest'),
            'xgb_prediction': component_predictions.get('xgboost'),
            'ensemble_prediction': projection,
            'prediction_gap': abs(component_predictions.get('random_forest', projection) - component_predictions.get('xgboost', projection)),
        }
    else:
        resolved_model_path = resolve_model_path(prediction_target=normalized_target, model_type=normalized_model_type)
        if not resolved_model_path.exists():
            raise FileNotFoundError(f'Model artifact not found: {resolved_model_path}')
        raw_projection = float(load_model(resolved_model_path).predict(feature_frame)[0])
        metadata = load_model_metadata(prediction_target=normalized_target, model_type=normalized_model_type)
        projection = _apply_post_calibration(raw_projection, metadata)
        projection = _apply_player_adjustment(projection, metadata, input_dict)
        projection += _load_residual_bias_offset(normalized_target, normalized_model_type)
        projection = max(projection, 0.0)
        response = {
            'prediction_target': normalized_target,
            'projected_value': projection,
            'projected_points': projection if spec.stat_type == 'points' else None,
            'projected_stat': projection,
            'stat_type': spec.stat_type,
            'target_scope': spec.target_scope,
            'model_type': normalized_model_type,
            'model_path': str(resolved_model_path),
            'component_model_paths': {normalized_model_type: str(resolved_model_path)},
        }

    residual_summary = _load_residual_summary(normalized_target, normalized_model_type)
    mae = max(float(residual_summary.get('mae', 1.5)), 0.5)
    pass_band = max(0.6, 0.42 * mae)
    medium_band = max(1.2, 0.8 * mae)
    decision_context = {
        'model_mae_reference': mae,
        'decision_pass_band': pass_band,
        'decision_medium_band': medium_band,
    }

    anchored_projection = _apply_market_anchor(projection, line, mae)
    response['raw_model_projection'] = projection
    response['projected_value'] = anchored_projection

    if line is None:
        return {**response, **decision_context, 'line': None, 'edge': None, 'lean': 'NEUTRAL', 'confidence': 'LOW'}

    edge = anchored_projection - line

    over_trigger = pass_band * 0.95
    under_trigger = pass_band * 1.1
    if edge > over_trigger:
        lean = 'OVER'
    elif edge < -under_trigger:
        lean = 'UNDER'
    else:
        lean = 'PASS'

    edge_abs = abs(edge)
    if edge_abs < pass_band:
        confidence = 'LOW'
    elif edge_abs < medium_band:
        confidence = 'MEDIUM'
    else:
        confidence = 'HIGH'

    return {**response, **decision_context, 'line': line, 'edge': edge, 'lean': lean, 'confidence': confidence}


def predict_points(input_dict: dict[str, Any], prediction_target: str = DEFAULT_PREDICTION_TARGET, model_type: str | None = None) -> dict[str, Any]:
    return predict_target(input_dict, prediction_target=prediction_target, model_type=model_type)


def predict_second_half_points(input_dict: dict[str, Any], model_type: str | None = None) -> dict[str, Any]:
    return predict_target(input_dict, prediction_target='second_half_points', model_type=model_type)


def generate_explanation(
    input_dict: dict[str, Any],
    prediction_dict: dict[str, Any],
    *,
    prediction_target: str = DEFAULT_PREDICTION_TARGET,
) -> str:
    if prediction_dict.get('projected_value') is None:
        return f'Projection unavailable for {format_prediction_target(prediction_target)}.'

    spec = get_target_spec(prediction_target)
    stat = spec.stat_type
    scope = spec.target_scope
    target_label = format_prediction_target(prediction_target)
    notes: list[str] = []

    if scope == 'second_half':
        first_half_value = safe_float(input_dict.get(f'first_half_{stat}'), 0.0) or 0.0
        recent_second_half = safe_float(input_dict.get(f'last_5_avg_second_half_{stat}'), 0.0) or 0.0
        halftime_margin = safe_float(input_dict.get('halftime_score_margin'), 0.0) or 0.0
        halftime_pace = safe_float(input_dict.get('halftime_pace_proxy'), 0.0) or 0.0
        recent_full = safe_float(input_dict.get(f'last_5_avg_{stat}'), 0.0) or 0.0
        if recent_second_half > 0 and first_half_value > recent_second_half + 2:
            notes.append(f'The first-half {stat} output is already above the recent second-half baseline.')
        if halftime_margin >= 12:
            notes.append('A large halftime lead introduces some blowout risk.')
        elif halftime_margin <= -12:
            notes.append('A large halftime deficit can support more late-game volume.')
        if recent_second_half >= 0.75 * recent_full:
            notes.append(f'Recent second-half {stat} production has held up relative to the full-game trend.')
        notes.append(
            f'Context snapshot: first-half {stat}={first_half_value:.1f}, recent 2H avg={recent_second_half:.1f}, halftime pace proxy={halftime_pace:.1f}.'
        )
    else:
        recent_avg = safe_float(input_dict.get(f'last_5_avg_{stat}'), 0.0) or 0.0
        season_avg = safe_float(input_dict.get(f'season_avg_{stat}'), 0.0) or 0.0
        opp_avg = safe_float(input_dict.get(f'vs_opponent_last_3_avg_{stat}'), 0.0) or 0.0
        trend = safe_float(input_dict.get(f'recent_{stat}_trend'), 0.0) or 0.0
        stat_std = safe_float(input_dict.get(f'last_5_std_{stat}'), 0.0) or 0.0
        minutes_avg = safe_float(input_dict.get('last_5_avg_minutes'), 0.0) or 0.0
        minutes_std = safe_float(input_dict.get('last_5_minutes_std'), 0.0) or 0.0
        if recent_avg > season_avg + 1:
            notes.append(f'Short-term {stat} form is above the season baseline.')
        elif recent_avg < max(season_avg - 1, 0):
            notes.append(f'Short-term {stat} form is below the season baseline.')
        if trend >= 1:
            notes.append(f'The recent {stat} trend is moving upward.')
        elif trend <= -1:
            notes.append(f'The recent {stat} trend is moving downward.')
        if opp_avg > 0:
            notes.append(f'Opponent-specific history is available for {stat}.')
        notes.append(
            f'Context snapshot: last5={recent_avg:.1f}, season={season_avg:.1f}, opp_last3={opp_avg:.1f}, stat volatility={stat_std:.1f}, minutes={minutes_avg:.1f}±{minutes_std:.1f}.'
        )

    days_rest = safe_float(input_dict.get('days_since_last_game'), 0.0) or 0.0
    if days_rest <= 1:
        notes.append('Schedule note: back-to-back spot can reduce median efficiency/volume.')
    elif days_rest >= 3:
        notes.append('Schedule note: extra rest can help minutes stability and finishing volume.')

    if not notes:
        notes.append('The projection is driven by recent averages, opponent context, and available game-state inputs.')
    line = safe_float(prediction_dict.get('line'))
    edge = safe_float(prediction_dict.get('edge'))
    if line is None or edge is None:
        return f"Projection: {prediction_dict['projected_value']:.2f} {target_label}. " + ' '.join(notes)
    direction = 'above' if edge > 0 else 'below'
    return (
        f"Projection: {prediction_dict['projected_value']:.2f} vs line {line:.2f} "
        f"({abs(edge):.2f} {direction}, lean {prediction_dict.get('lean', 'PASS')}). "
        + ' '.join(notes)
    )
