"""Target-aware feature engineering for all supported NBA prop targets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FEATURE_COLUMN_MAP,
    FEATURE_FRAME_REAL_PATH,
    FEATURE_FRAME_SAMPLE_PATH,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RAW_REAL_DATA_PATH,
    RAW_SAMPLE_DATA_PATH,
    TARGET_COLUMN_MAP,
    training_data_path,
)
from src.targets import PREDICTION_TARGETS, STAT_TYPES, TARGET_SPECS
from src.utils import ensure_directories, load_csv, log, save_csv, save_json

RAW_SOURCE_PATHS = {
    'sample': RAW_SAMPLE_DATA_PATH,
    'real': RAW_REAL_DATA_PATH,
}
FEATURE_FRAME_PATHS = {
    'sample': FEATURE_FRAME_SAMPLE_PATH,
    'real': FEATURE_FRAME_REAL_PATH,
}


def build_training_datasets(source: str = 'sample') -> dict[str, pd.DataFrame]:
    """Create target-specific training datasets from normalized raw rows."""
    ensure_directories([PROCESSED_DATA_DIR, OUTPUTS_DIR])
    if source not in RAW_SOURCE_PATHS:
        raise ValueError(f'Unsupported source: {source}')

    df = load_csv(RAW_SOURCE_PATHS[source])
    df['game_date'] = pd.to_datetime(df['game_date'])
    df = df.sort_values(['player_name', 'game_date']).reset_index(drop=True)
    feature_df = _build_feature_frame(df)
    save_csv(feature_df, FEATURE_FRAME_PATHS[source])

    summary_rows: list[dict[str, Any]] = []
    datasets: dict[str, pd.DataFrame] = {}

    for prediction_target in PREDICTION_TARGETS:
        target_df = _select_training_rows(feature_df, prediction_target=prediction_target)
        datasets[prediction_target] = target_df
        output_path = training_data_path(prediction_target, source)
        save_csv(target_df, output_path)
        split_counts = target_df['split_quality'].astype(str).value_counts(dropna=False).to_dict() if 'split_quality' in target_df.columns else {}
        summary_rows.append(
            {
                'source': source,
                'prediction_target': prediction_target,
                'row_count': int(len(target_df)),
                'split_quality_counts': split_counts,
            }
        )
        log(
            'feature dataset built | '
            f'source={source} | target={prediction_target} | rows={len(target_df)} | '
            f'split_quality={split_counts}'
        )

    summary_df = pd.DataFrame(summary_rows)
    save_csv(summary_df, OUTPUTS_DIR / f'feature_dataset_summary_{source}.csv')
    save_json(summary_rows, OUTPUTS_DIR / f'feature_dataset_summary_{source}.json')
    return datasets


def _build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()

    engineered['home_flag'] = engineered['home'].astype(int) if 'home' in engineered.columns else 0
    engineered['recent_usage_value'] = (
        engineered['full_game_fga'].fillna(0.0)
        + 0.44 * engineered['full_game_fta'].fillna(0.0)
        + engineered['full_game_turnovers'].fillna(0.0)
    ) / engineered['full_game_minutes'].replace(0, pd.NA)
    engineered['recent_usage_value'] = pd.to_numeric(engineered['recent_usage_value'], errors='coerce').fillna(0.0)

    grouped = engineered.groupby('player_name', group_keys=False)
    engineered['days_since_last_game'] = grouped['game_date'].diff().dt.days
    engineered['days_since_last_game'] = engineered['days_since_last_game'].clip(lower=0, upper=7)
    engineered['is_back_to_back'] = (engineered['days_since_last_game'].fillna(2) <= 1).astype(float)
    engineered['high_leverage_phase_flag'] = engineered['game_date'].dt.month.isin([4, 5, 6]).astype(float)
    engineered['last_5_minutes_std'] = grouped['full_game_minutes'].transform(lambda s: s.shift(1).rolling(5).std())

    engineered['last_5_avg_minutes'] = grouped['full_game_minutes'].transform(lambda s: s.shift(1).rolling(5).mean())
    engineered['projected_minutes'] = grouped['full_game_minutes'].transform(lambda s: s.shift(1).ewm(span=6, adjust=False).mean())
    engineered['recent_usage_proxy'] = grouped['recent_usage_value'].transform(lambda s: s.shift(1).rolling(5).mean())
    engineered['recent_usage_trend'] = grouped['recent_usage_value'].transform(lambda s: s.shift(1).diff().rolling(5).mean())
    engineered['halftime_pace_proxy'] = engineered['first_half_fga'].fillna(0.0) + 0.44 * engineered['first_half_fta'].fillna(0.0)

    for stat in STAT_TYPES:
        full_game_column = f'full_game_{stat}'
        first_half_column = f'first_half_{stat}'
        second_half_column = f'second_half_{stat}'
        actual_second_half_column = f'actual_{second_half_column}'

        engineered[second_half_column] = engineered[full_game_column] - engineered[first_half_column]
        engineered[actual_second_half_column] = engineered[second_half_column].where(engineered['split_quality'] == 'actual')
        engineered[f'target_full_game_{stat}'] = engineered[full_game_column]
        engineered[f'target_second_half_{stat}'] = engineered[second_half_column]

        engineered[f'last_5_avg_{stat}'] = grouped[full_game_column].transform(lambda s: s.shift(1).rolling(5).mean())
        engineered[f'last_10_avg_{stat}'] = grouped[full_game_column].transform(lambda s: s.shift(1).rolling(10).mean())
        engineered[f'season_avg_{stat}'] = grouped[full_game_column].transform(lambda s: s.shift(1).expanding().mean())
        engineered[f'last_5_std_{stat}'] = grouped[full_game_column].transform(lambda s: s.shift(1).rolling(5).std())
        engineered[f'last_5_avg_second_half_{stat}'] = grouped[actual_second_half_column].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        engineered[f'market_line_proxy_{stat}'] = (
            0.65 * engineered[f'last_10_avg_{stat}'].fillna(0.0)
            + 0.35 * engineered[f'season_avg_{stat}'].fillna(0.0)
        )
        engineered[f'recent_{stat}_trend'] = grouped[full_game_column].transform(lambda s: s.shift(1).diff().rolling(5).mean())

        opponent_grouped = engineered.groupby(['player_name', 'opponent'], group_keys=False)
        engineered[f'vs_opponent_last_3_avg_{stat}'] = opponent_grouped[full_game_column].transform(lambda s: s.shift(1).rolling(3).mean())

    engineered['vs_opponent_games_count'] = engineered.groupby(['player_name', 'opponent']).cumcount()

    default_fill_columns = [
        'last_5_avg_minutes',
        'last_5_minutes_std',
        'projected_minutes',
        'recent_usage_proxy',
        'recent_usage_trend',
        'days_since_last_game',
        'is_back_to_back',
        'high_leverage_phase_flag',
        'halftime_pace_proxy',
        'vs_opponent_games_count',
    ]
    for stat in STAT_TYPES:
        default_fill_columns.extend(
            [
                f'last_5_avg_{stat}',
                f'last_10_avg_{stat}',
                f'season_avg_{stat}',
                f'last_5_std_{stat}',
                f'last_5_avg_second_half_{stat}',
                f'market_line_proxy_{stat}',
                f'recent_{stat}_trend',
                f'vs_opponent_last_3_avg_{stat}',
            ]
        )

    for column in default_fill_columns:
        if column not in engineered.columns:
            continue
        if column.startswith('vs_opponent_last_3_avg_'):
            stat = column.rsplit('_', 1)[-1]
            engineered[column] = engineered[column].fillna(engineered[f'season_avg_{stat}'])
        else:
            engineered[column] = engineered[column].fillna(0.0)

    engineered['split_quality'] = engineered['split_quality'].fillna('invalid')
    engineered['validation_status'] = engineered['validation_status'].fillna('invalid')
    engineered['game_date'] = engineered['game_date'].dt.strftime('%Y-%m-%d')
    return engineered


def _select_training_rows(feature_df: pd.DataFrame, prediction_target: str) -> pd.DataFrame:
    spec = TARGET_SPECS[prediction_target]
    target_column = TARGET_COLUMN_MAP[prediction_target]
    feature_columns = FEATURE_COLUMN_MAP[prediction_target]
    required_columns = [
        'player_name',
        'player_id',
        'game_date',
        'game_id',
        'opponent',
        'team_abbreviation',
        'full_game_minutes',
        'split_quality',
        'source_provider',
        'source_quality',
        'validation_status',
        target_column,
        *feature_columns,
    ]
    available_columns = [column for column in required_columns if column in feature_df.columns]
    target_df = feature_df[available_columns].copy()
    target_df = target_df.loc[target_df['validation_status'] == 'valid'].copy()
    target_df = target_df.dropna(subset=[target_column])
    if spec.target_scope == 'second_half':
        target_df = target_df.loc[target_df['split_quality'] == 'actual'].copy()
    target_df = target_df.dropna(subset=feature_columns).reset_index(drop=True)
    return target_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build target-aware training features.')
    parser.add_argument('--source', choices=['sample', 'real'], default='sample')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    build_training_datasets(source=args.source)
