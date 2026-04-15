"""Central configuration for paths, target specs, and provider capabilities."""

from __future__ import annotations

from pathlib import Path

from src.targets import DEFAULT_PREDICTION_TARGET, PREDICTION_TARGETS, STAT_TYPES, TARGET_SCOPES, get_target_spec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
SAMPLE_INPUTS_DIR = DATA_DIR / 'sample_inputs'
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'

RAW_SAMPLE_DATA_PATH = RAW_DATA_DIR / 'sample_raw_games.csv'
RAW_REAL_DATA_PATH = RAW_DATA_DIR / 'real_raw_games.csv'
RAW_REAL_PLAYS_PATH = RAW_DATA_DIR / 'real_raw_plays.csv'
FEATURE_FRAME_SAMPLE_PATH = PROCESSED_DATA_DIR / 'feature_frame_sample.csv'
FEATURE_FRAME_REAL_PATH = PROCESSED_DATA_DIR / 'feature_frame_real.csv'

DEFAULT_DATA_MODE = 'api'
BALLDONTLIE_API_KEY_ENV = 'BALLDONTLIE_API_KEY'
ODDS_API_KEY_ENV = 'ODDS_API_KEY'
BALLDONTLIE_BASE_URL = 'https://api.balldontlie.io/v1'
ODDS_API_BASE_URL = 'https://api.the-odds-api.com/v4'
PRIMARY_NBA_PROVIDER_NAME = 'nba_api'
SECONDARY_PROVIDER_NAME = 'balldontlie'
ODDS_PROVIDER_NAME = 'the_odds_api'
ALT_ODDS_PROVIDER_NAME = 'balldontlie'
DEFAULT_ODDS_PROVIDER = ODDS_PROVIDER_NAME

RANDOM_STATE = 42
MIN_REAL_TRAINING_ROWS = 250
MIN_REAL_PLAYER_UNIVERSE = 50

SECOND_HALF_FEATURE_TEMPLATE = (
    '{first_half_column}',
    'first_half_fga',
    'first_half_fta',
    'halftime_pace_proxy',
    'halftime_score_margin',
    'projected_minutes',
    'days_since_last_game',
    'is_back_to_back',
    'high_leverage_phase_flag',
    'last_5_avg_{stat}',
    'last_10_avg_{stat}',
    'season_avg_{stat}',
    'last_5_std_{stat}',
    'last_5_avg_second_half_{stat}',
    'market_line_proxy_{stat}',
    'last_5_avg_minutes',
    'last_5_minutes_std',
    'recent_usage_proxy',
    'recent_usage_trend',
    'home_flag',
    'vs_opponent_last_3_avg_{stat}',
    'vs_opponent_games_count',
)

FULL_GAME_FEATURE_TEMPLATE = (
    'projected_minutes',
    'days_since_last_game',
    'is_back_to_back',
    'high_leverage_phase_flag',
    'last_5_avg_{stat}',
    'last_10_avg_{stat}',
    'season_avg_{stat}',
    'last_5_std_{stat}',
    'market_line_proxy_{stat}',
    'last_5_avg_minutes',
    'last_5_minutes_std',
    'recent_usage_proxy',
    'recent_usage_trend',
    'home_flag',
    'vs_opponent_last_3_avg_{stat}',
    'vs_opponent_games_count',
    'recent_{stat}_trend',
)

BOOKMAKER_DEFAULTS = 'draftkings,fanduel,betmgm,caesars'
ODDS_REGIONS_DEFAULT = 'us'

PROVIDER_CAPABILITIES = {
    ODDS_PROVIDER_NAME: {
        'full_game_points': True,
        'full_game_assists': True,
        'full_game_rebounds': True,
        'second_half_points': False,
        'second_half_assists': False,
        'second_half_rebounds': False,
    },
    ALT_ODDS_PROVIDER_NAME: {
        'full_game_points': False,
        'full_game_assists': False,
        'full_game_rebounds': False,
        'second_half_points': False,
        'second_half_assists': False,
        'second_half_rebounds': False,
    },
}


def get_feature_columns(prediction_target: str) -> list[str]:
    spec = get_target_spec(prediction_target)
    template = SECOND_HALF_FEATURE_TEMPLATE if spec.target_scope == 'second_half' else FULL_GAME_FEATURE_TEMPLATE
    return [
        column.format(
            stat=spec.stat_type,
            first_half_column=spec.first_half_column,
        )
        for column in template
    ]


FEATURE_COLUMN_MAP = {
    prediction_target: get_feature_columns(prediction_target)
    for prediction_target in PREDICTION_TARGETS
}
TARGET_COLUMN_MAP = {
    prediction_target: get_target_spec(prediction_target).target_column
    for prediction_target in PREDICTION_TARGETS
}
TARGET_COLUMN = TARGET_COLUMN_MAP[DEFAULT_PREDICTION_TARGET]


def training_data_path(prediction_target: str, source: str) -> Path:
    return PROCESSED_DATA_DIR / f'training_data_{prediction_target}_{source}.csv'


def model_path(prediction_target: str, model_type: str) -> Path:
    return MODELS_DIR / f'{prediction_target}_{model_type}.pkl'


DEFAULT_MODEL_PATH = model_path(DEFAULT_PREDICTION_TARGET, 'random_forest')
DEFAULT_TRAINING_DATA_PATH = training_data_path(DEFAULT_PREDICTION_TARGET, 'real')
