"""Real-only validation, provider audit, and app-integration checks."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BALLDONTLIE_API_KEY_ENV,
    BALLDONTLIE_BASE_URL,
    FEATURE_FRAME_REAL_PATH,
    ODDS_API_BASE_URL,
    ODDS_API_KEY_ENV,
    OUTPUTS_DIR,
    RAW_REAL_PLAYS_PATH,
)
from src.data_service import NBADataService, _build_recent_feature_bundle  # noqa: E402
from src.features import build_training_datasets  # noqa: E402
from src.ingest import _player_key_candidates  # noqa: E402
from src.odds_service import FULL_GAME_MARKET_MAP, SECOND_HALF_MARKET_MAP  # noqa: E402
from src.predict import predict_target  # noqa: E402
from src.targets import PREDICTION_TARGETS, get_target_spec  # noqa: E402
from src.train import build_model, build_sample_weights, train_models  # noqa: E402
from src.utils import ensure_directories, load_csv, log, save_csv, save_json, safe_float  # noqa: E402

FULL_GAME_TARGETS = (
    'full_game_points',
    'full_game_assists',
    'full_game_rebounds',
)
SECOND_HALF_TARGETS = (
    'second_half_points',
    'second_half_assists',
    'second_half_rebounds',
)
ALL_TARGETS = (*SECOND_HALF_TARGETS, *FULL_GAME_TARGETS)


@dataclass(frozen=True)
class BacktestResult:
    prediction_target: str
    model_type: str
    train_rows: int
    holdout_rows: int
    train_start_date: str
    train_end_date: str
    holdout_start_date: str
    holdout_end_date: str
    mae: float
    rmse: float
    bias: float
    mean_prediction: float
    mean_actual: float


def generate_fake_or_sample_dependency_report() -> pd.DataFrame:
    rows = [
        {
            'file': 'src/ingest.py',
            'function': 'generate_sample_raw_data',
            'what_is_fake_or_estimated': 'Synthetic sample historical games, halftime splits, and box-score features.',
            'affects': 'training, evaluation, UI',
        },
        {
            'file': 'src/ingest.py',
            'function': 'estimate_first_half_bundle',
            'what_is_fake_or_estimated': 'Proportional first-half points, assists, rebounds, FGA, FTA, and halftime margin estimates derived from full-game box scores.',
            'affects': 'training, evaluation, UI',
        },
        {
            'file': 'src/ingest.py',
            'function': 'estimate_first_half_minutes',
            'what_is_fake_or_estimated': 'Estimated first-half minutes derived as 52% of full-game minutes.',
            'affects': 'training, evaluation, UI',
        },
        {
            'file': 'src/ingest.py',
            'function': 'normalize_real_stat_row',
            'what_is_fake_or_estimated': 'Falls back from actual play-by-play halftime context to estimated first-half bundle when true split data is unavailable.',
            'affects': 'training, evaluation, UI',
        },
        {
            'file': 'src/features.py',
            'function': 'build_training_datasets',
            'what_is_fake_or_estimated': 'Supports `sample` source and persists sample-derived feature/training frames.',
            'affects': 'training, evaluation',
        },
        {
            'file': 'src/train.py',
            'function': 'load_training_frame / train_models',
            'what_is_fake_or_estimated': 'Supports `training_source=sample`, allowing synthetic model training.',
            'affects': 'training, evaluation',
        },
        {
            'file': 'src/data_service.py',
            'function': 'NBADataService.__init__ / _get_sample_*',
            'what_is_fake_or_estimated': 'Sample-mode app data path for games, players, context, and recent history.',
            'affects': 'UI',
        },
        {
            'file': 'src/data_service.py',
            'function': '_normalize_history_row_from_balldontlie',
            'what_is_fake_or_estimated': 'Estimated first-half bundle and second-half splits for recent-history fallback rows returned from BallDontLie stats.',
            'affects': 'UI',
        },
        {
            'file': 'src/data_service.py',
            'function': '_get_local_recent_history',
            'what_is_fake_or_estimated': 'Derives second-half stats as full-game minus stored first-half values, which are estimated on non-actual historical rows.',
            'affects': 'UI',
        },
        {
            'file': 'app/streamlit_app.py',
            'function': 'sidebar Data Mode / _build_prediction_payload',
            'what_is_fake_or_estimated': 'UI exposes `sample` mode and previously default-filled missing second-half context with zeros; now blocked for real-only 2H use.',
            'affects': 'UI',
        },
        {
            'file': 'src/config.py',
            'function': 'RAW_SAMPLE_DATA_PATH / FEATURE_FRAME_SAMPLE_PATH',
            'what_is_fake_or_estimated': 'Dedicated sample-data storage paths that can feed training and UI flows.',
            'affects': 'training, evaluation, UI',
        },
    ]
    report_df = pd.DataFrame(rows)
    lines = [
        '# Fake Or Sample Dependency Report',
        '',
        'This report lists code paths that still use sample, mock, fallback, or estimated halftime data.',
        '',
        '| File | Function | What is fake or estimated | Affects |',
        '| --- | --- | --- | --- |',
    ]
    for row in rows:
        lines.append(f"| `{row['file']}` | `{row['function']}` | {row['what_is_fake_or_estimated']} | {row['affects']} |")
    path = OUTPUTS_DIR / 'fake_or_sample_dependency_report.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    log(f'Saved markdown report to {path}')
    return report_df


def _load_feature_frame() -> pd.DataFrame:
    if not FEATURE_FRAME_REAL_PATH.exists():
        build_training_datasets(source='real')
    feature_df = load_csv(FEATURE_FRAME_REAL_PATH)
    feature_df['game_date'] = pd.to_datetime(feature_df['game_date'])
    return feature_df


def _build_play_key_audit(plays_df: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    key_map_by_game: dict[str, dict[str, set[str]]] = {}
    half_plays = plays_df.loc[plays_df['period'].isin([1, 2])].copy()
    for game_id, group in half_plays.groupby('game_id'):
        key_map: dict[str, set[str]] = defaultdict(set)
        rows = group[['player_id', 'player_name', 'player_name_initial']].drop_duplicates().fillna('')
        for _, row in rows.iterrows():
            player_id = int(row['player_id']) if pd.notna(row['player_id']) else 0
            if not player_id:
                continue
            for key in _player_key_candidates(row['player_name'], row['player_name_initial']):
                key_map[key].add(str(player_id))
        key_map_by_game[str(game_id)] = key_map
    return key_map_by_game


def _second_half_exclusion_lookup(raw_df: pd.DataFrame, plays_df: pd.DataFrame) -> dict[tuple[str, str], str]:
    key_map_by_game = _build_play_key_audit(plays_df)
    lookup: dict[tuple[str, str], str] = {}
    valid_df = raw_df.loc[raw_df['validation_status'] == 'valid'].copy()

    for _, row in valid_df.iterrows():
        row_key = (str(row['game_id']), str(int(row['player_id'])) if pd.notna(row['player_id']) else '')
        if str(row.get('split_quality') or '') == 'actual':
            lookup[row_key] = 'used'
            continue

        nba_game_id = str(row.get('nba_game_id') or '')
        key_map = key_map_by_game.get(nba_game_id, {})
        player_id = str(int(row['player_id'])) if pd.notna(row['player_id']) and int(row['player_id']) else ''
        matched_sets = [key_map[key] for key in _player_key_candidates(row['player_name']) if key in key_map]
        matched_ids = set().union(*matched_sets) if matched_sets else set()

        if player_id and player_id in matched_ids:
            lookup[row_key] = 'missing_halftime_context'
        elif matched_ids:
            lookup[row_key] = 'ambiguous_player_mapping' if len(matched_ids) > 1 else 'missing_halftime_context'
        else:
            lookup[row_key] = 'missing_halftime_context'
    return lookup


def _prepare_backtest_frame(feature_df: pd.DataFrame, prediction_target: str) -> pd.DataFrame:
    spec = get_target_spec(prediction_target)
    target_column = f'target_{spec.target_scope}_{spec.stat_type}'
    if prediction_target.startswith('second_half_'):
        feature_columns = [
            spec.first_half_column,
            'first_half_fga',
            'first_half_fta',
            'halftime_score_margin',
            f'last_5_avg_{spec.stat_type}',
            f'last_10_avg_{spec.stat_type}',
            f'season_avg_{spec.stat_type}',
            f'last_5_avg_second_half_{spec.stat_type}',
            'last_5_avg_minutes',
            'recent_usage_proxy',
            'home_flag',
            f'vs_opponent_last_3_avg_{spec.stat_type}',
            'vs_opponent_games_count',
        ]
    else:
        feature_columns = [
            f'last_5_avg_{spec.stat_type}',
            f'last_10_avg_{spec.stat_type}',
            f'season_avg_{spec.stat_type}',
            'last_5_avg_minutes',
            'recent_usage_proxy',
            'home_flag',
            f'vs_opponent_last_3_avg_{spec.stat_type}',
            'vs_opponent_games_count',
            f'recent_{spec.stat_type}_trend',
        ]

    base_columns = [
        'player_name',
        'player_id',
        'game_id',
        'game_date',
        'opponent',
        'team_abbreviation',
        'split_quality',
        'source_provider',
        'source_quality',
        'validation_status',
        target_column,
        *feature_columns,
    ]
    frame = feature_df[[column for column in base_columns if column in feature_df.columns]].copy()
    frame = frame.loc[frame['validation_status'] == 'valid'].dropna(subset=[target_column]).copy()
    frame = frame.dropna(subset=feature_columns).reset_index(drop=True)
    frame['game_date'] = pd.to_datetime(frame['game_date'])
    return frame


def _apply_time_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_dates = sorted(df['game_date'].dt.strftime('%Y-%m-%d').unique().tolist())
    if len(unique_dates) < 2:
        raise ValueError('Need at least two unique game dates for time-based backtesting.')
    holdout_date_count = max(int(np.ceil(len(unique_dates) * 0.2)), 1)
    holdout_dates = set(unique_dates[-holdout_date_count:])
    holdout_df = df.loc[df['game_date'].dt.strftime('%Y-%m-%d').isin(holdout_dates)].copy()
    train_df = df.loc[~df['game_date'].dt.strftime('%Y-%m-%d').isin(holdout_dates)].copy()
    if train_df.empty or holdout_df.empty:
        raise ValueError('Time-based split produced an empty train or holdout set.')
    return train_df.reset_index(drop=True), holdout_df.reset_index(drop=True)


def _metrics(prediction_df: pd.DataFrame) -> dict[str, float]:
    residuals = prediction_df['actual'] - prediction_df['prediction']
    return {
        'mae': float(np.mean(np.abs(residuals))),
        'rmse': float(np.sqrt(np.mean(np.square(residuals)))),
        'bias': float(np.mean(residuals)),
        'mean_prediction': float(prediction_df['prediction'].mean()),
        'mean_actual': float(prediction_df['actual'].mean()),
    }


def run_backtests(feature_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    raw_df = load_csv(PROJECT_ROOT / 'data' / 'raw' / 'real_raw_games.csv')
    plays_df = load_csv(RAW_REAL_PLAYS_PATH)
    exclusion_lookup = _second_half_exclusion_lookup(raw_df, plays_df)

    summary_rows: list[dict[str, Any]] = []
    scorecard_rows: list[dict[str, Any]] = []
    second_half_counts_by_target: dict[str, dict[str, int]] = {}

    for prediction_target in ALL_TARGETS:
        spec = get_target_spec(prediction_target)
        target_column = f'target_{spec.target_scope}_{spec.stat_type}'
        frame = _prepare_backtest_frame(feature_df, prediction_target)

        if prediction_target.startswith('second_half_'):
            frame['second_half_eligibility'] = frame.apply(
                lambda row: exclusion_lookup.get(
                    (str(row['game_id']), str(int(row['player_id'])) if pd.notna(row['player_id']) else ''),
                    'missing_halftime_context',
                ),
                axis=1,
            )
            second_half_counts_by_target[prediction_target] = {
                'total_candidate_rows': int(len(frame)),
                'rows_excluded_missing_halftime_context': int((frame['second_half_eligibility'] == 'missing_halftime_context').sum()),
                'rows_excluded_ambiguous_player_mapping': int((frame['second_half_eligibility'] == 'ambiguous_player_mapping').sum()),
                'final_rows_used': int((frame['split_quality'] == 'actual').sum()),
            }
            frame = frame.loc[frame['split_quality'] == 'actual'].copy()
        else:
            second_half_counts_by_target[prediction_target] = {
                'total_candidate_rows': 0,
                'rows_excluded_missing_halftime_context': 0,
                'rows_excluded_ambiguous_player_mapping': 0,
                'final_rows_used': int(len(frame)),
            }

        train_df, holdout_df = _apply_time_holdout(frame.sort_values(['game_date', 'player_name']).reset_index(drop=True))
        feature_columns = [column for column in frame.columns if column not in {'player_name', 'player_id', 'game_id', 'game_date', 'opponent', 'team_abbreviation', 'split_quality', 'source_provider', 'source_quality', 'validation_status', target_column, 'second_half_eligibility'}]

        model = build_model('random_forest')
        x_train = train_df[feature_columns]
        y_train = train_df[target_column]
        x_holdout = holdout_df[feature_columns]
        y_holdout = holdout_df[target_column]
        model.fit(x_train, y_train, sample_weight=build_sample_weights(y_train))
        predictions = np.maximum(model.predict(x_holdout), 0.0)

        prediction_df = holdout_df.copy()
        prediction_df['prediction_target'] = prediction_target
        prediction_df['actual'] = y_holdout.to_numpy(dtype=float)
        prediction_df['prediction'] = predictions
        prediction_df['residual'] = prediction_df['actual'] - prediction_df['prediction']
        prediction_df['absolute_error'] = prediction_df['residual'].abs()
        save_csv(prediction_df, OUTPUTS_DIR / f'predictions_vs_actual_{prediction_target}.csv')

        by_player_df = (
            prediction_df.groupby('player_name')
            .agg(
                games=('player_name', 'size'),
                mae=('absolute_error', 'mean'),
                rmse=('residual', lambda s: float(np.sqrt(np.mean(np.square(s))))),
                bias=('residual', 'mean'),
            )
            .reset_index()
            .sort_values(['mae', 'games'], ascending=[False, False])
        )
        save_csv(by_player_df, OUTPUTS_DIR / f'player_error_breakdown_{prediction_target}.csv')

        metrics = _metrics(prediction_df)
        result = BacktestResult(
            prediction_target=prediction_target,
            model_type='random_forest',
            train_rows=int(len(train_df)),
            holdout_rows=int(len(holdout_df)),
            train_start_date=train_df['game_date'].min().strftime('%Y-%m-%d'),
            train_end_date=train_df['game_date'].max().strftime('%Y-%m-%d'),
            holdout_start_date=holdout_df['game_date'].min().strftime('%Y-%m-%d'),
            holdout_end_date=holdout_df['game_date'].max().strftime('%Y-%m-%d'),
            mae=metrics['mae'],
            rmse=metrics['rmse'],
            bias=metrics['bias'],
            mean_prediction=metrics['mean_prediction'],
            mean_actual=metrics['mean_actual'],
        )
        summary_rows.append(result.__dict__)
        summary_rows[-1].update(second_half_counts_by_target[prediction_target])

        if prediction_target in FULL_GAME_TARGETS:
            data_quality = 'high'
            live_feature_availability = 'medium'
            odds_availability = 'observed'
            overall_trust = 'medium' if metrics['mae'] <= 5.0 else 'low'
        else:
            counts = second_half_counts_by_target[prediction_target]
            actual_rate = counts['final_rows_used'] / max(counts['total_candidate_rows'], 1)
            data_quality = 'medium' if actual_rate >= 0.8 else 'low'
            live_feature_availability = 'low'
            odds_availability = 'unsupported'
            overall_trust = 'low' if metrics['mae'] <= 4.0 else 'unusable'

        scorecard_rows.append(
            {
                'prediction_target': prediction_target,
                'data_quality': data_quality,
                'training_row_count': int(len(train_df)),
                'holdout_mae': round(metrics['mae'], 4),
                'bias': round(metrics['bias'], 4),
                'live_feature_availability': live_feature_availability,
                'odds_availability': odds_availability,
                'overall_trust_level': overall_trust,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(['prediction_target']).reset_index(drop=True)
    save_csv(summary_df, OUTPUTS_DIR / 'backtest_summary.csv')
    save_json(summary_df.to_dict(orient='records'), OUTPUTS_DIR / 'backtest_summary.json')
    save_csv(pd.DataFrame(scorecard_rows), OUTPUTS_DIR / 'trustworthiness_scorecard.csv')
    return summary_df, second_half_counts_by_target


def refresh_second_half_model_artifacts() -> None:
    for prediction_target in SECOND_HALF_TARGETS:
        train_models(
            model_type='all',
            prediction_target=prediction_target,
            training_source='real',
        )


def _request_json(session: requests.Session, url: str, *, headers: dict[str, str], params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = session.get(url, headers=headers, params=params or {}, timeout=30)
    response.raise_for_status()
    return response.json()


def audit_theoddsapi_live() -> dict[str, Any]:
    api_key = os.getenv(ODDS_API_KEY_ENV)
    if not api_key:
        payload = {'provider': 'the_odds_api', 'status': 'not_configured', 'reason': f'{ODDS_API_KEY_ENV} is not set.'}
        save_json(payload, OUTPUTS_DIR / 'theoddsapi_live_market_audit.json')
        return payload

    session = requests.Session()
    events = _request_json(session, f'{ODDS_API_BASE_URL}/sports/basketball_nba/events', headers={}, params={'apiKey': api_key})
    full_game_markets = list(FULL_GAME_MARKET_MAP.values())
    second_half_markets = [market for markets in SECOND_HALF_MARKET_MAP.values() for market in markets]
    observed_market_keys: set[str] = set()
    observed_bookmakers: set[str] = set()
    event_audits: list[dict[str, Any]] = []
    second_half_observed = False

    for event in events[:1]:
        event_id = str(event.get('id'))
        event_result: dict[str, Any] = {
            'event_id': event_id,
            'home_team': event.get('home_team'),
            'away_team': event.get('away_team'),
            'commence_time': event.get('commence_time'),
        }
        for audit_name, requested_markets in {
            'full_game_request': full_game_markets,
            'second_half_request': second_half_markets,
        }.items():
            params = {
                'apiKey': api_key,
                'regions': 'us',
                'markets': ','.join(requested_markets),
                'oddsFormat': 'american',
            }
            response = session.get(
                f'{ODDS_API_BASE_URL}/sports/basketball_nba/events/{event_id}/odds',
                params=params,
                timeout=30,
            )
            request_summary: dict[str, Any] = {
                'requested_markets': requested_markets,
                'status_code': response.status_code,
            }
            if response.ok:
                payload = response.json()
                bookmakers = payload.get('bookmakers', [])
                market_keys = sorted(
                    {
                        market.get('key')
                        for bookmaker in bookmakers
                        for market in bookmaker.get('markets', [])
                        if market.get('key')
                    }
                )
                bookmaker_titles = sorted({bookmaker.get('title') for bookmaker in bookmakers if bookmaker.get('title')})
                sample_outcomes = []
                for bookmaker in bookmakers:
                    bookmaker_title = bookmaker.get('title')
                    for market in bookmaker.get('markets', []):
                        market_key = market.get('key')
                        for outcome in market.get('outcomes', [])[:20]:
                            sample_outcomes.append(
                                {
                                    'bookmaker': bookmaker_title,
                                    'market': market_key,
                                    'name': outcome.get('name'),
                                    'description': outcome.get('description'),
                                    'point': outcome.get('point'),
                                    'price': outcome.get('price'),
                                }
                            )
                observed_market_keys.update(market_keys)
                observed_bookmakers.update(bookmaker_titles)
                if any(market in second_half_markets for market in market_keys):
                    second_half_observed = True
                request_summary['observed_market_keys'] = market_keys
                request_summary['observed_bookmakers'] = bookmaker_titles
                request_summary['sample_outcomes'] = sample_outcomes[:100]
            else:
                request_summary['error_body'] = response.text[:1000]
            event_result[audit_name] = request_summary
        event_audits.append(event_result)

    payload = {
        'provider': 'the_odds_api',
        'generated_at': datetime.utcnow().isoformat() + 'Z',
        'documented_for_app': {
            'full_game_market_keys': full_game_markets,
            'second_half_market_keys': second_half_markets,
        },
        'observed_in_live_response': {
            'event_count_checked': len(event_audits),
            'market_keys': sorted(observed_market_keys),
            'bookmakers': sorted(observed_bookmakers),
            'nba_second_half_player_props_exist': second_half_observed,
        },
        'not_observed': {
            'market_keys': sorted(set(full_game_markets + second_half_markets) - observed_market_keys),
            'second_half_market_keys': sorted(set(second_half_markets) - observed_market_keys),
        },
        'events_checked': event_audits,
    }
    save_json(payload, OUTPUTS_DIR / 'theoddsapi_live_market_audit.json')
    return payload


def audit_balldontlie_live() -> dict[str, Any]:
    api_key = os.getenv(BALLDONTLIE_API_KEY_ENV)
    if not api_key:
        payload = {'provider': 'balldontlie', 'status': 'not_configured', 'reason': f'{BALLDONTLIE_API_KEY_ENV} is not set.'}
        save_json(payload, OUTPUTS_DIR / 'balldontlie_live_market_audit.json')
        return payload

    session = requests.Session()
    headers = {'Authorization': api_key}
    checked_dates: list[str] = []
    odds_games: list[dict[str, Any]] = []
    auth_error: str | None = None
    for offset in range(0, 5):
        current_date = (date.today() + timedelta(days=offset)).isoformat()
        checked_dates.append(current_date)
        try:
            response = _request_json(
                session,
                'https://api.balldontlie.io/v2/odds',
                headers=headers,
                params={'dates[]': current_date, 'per_page': 25},
            )
        except requests.HTTPError as exc:
            auth_error = f'{exc.response.status_code} {exc.response.reason}' if exc.response is not None else str(exc)
            break
        odds_games = response.get('data', [])
        if odds_games:
            break

    if auth_error is not None:
        payload = {
            'provider': 'balldontlie',
            'generated_at': datetime.utcnow().isoformat() + 'Z',
            'documented': {
                'odds_endpoint': 'https://api.balldontlie.io/v2/odds',
                'player_props_endpoint': 'https://api.balldontlie.io/v2/odds/player_props',
                'documented_prop_types_relevant_to_this_app': ['points', 'assists', 'rebounds'],
                'documented_second_half_prop_types': [],
            },
            'observed_in_live_response': {
                'checked_dates': checked_dates,
                'authorization_status': auth_error,
                'nba_second_half_player_props_exist': False,
            },
            'not_observed': {
                'reason': 'Configured credentials could not access BallDontLie odds endpoints.',
            },
        }
        save_json(payload, OUTPUTS_DIR / 'balldontlie_live_market_audit.json')
        return payload

    observed_vendors = sorted({row.get('vendor') for row in odds_games if row.get('vendor')})
    observed_game_level_keys = sorted({key for row in odds_games for key in row.keys()})
    player_props_payload: list[dict[str, Any]] = []
    prop_types: set[str] = set()
    second_half_prop_types = sorted([prop for prop in prop_types if '2h' in prop or 'second_half' in prop or '_2q_' in prop or 'q3' in prop])

    if odds_games:
        game_id = odds_games[0].get('game_id')
        if game_id:
            try:
                props_response = _request_json(
                    session,
                    'https://api.balldontlie.io/v2/odds/player_props',
                    headers=headers,
                    params={'game_id': game_id},
                )
            except requests.HTTPError as exc:
                props_response = {'data': []}
                auth_error = f'{exc.response.status_code} {exc.response.reason}' if exc.response is not None else str(exc)
            player_props_payload = props_response.get('data', [])
            prop_types = {row.get('prop_type') for row in player_props_payload if row.get('prop_type')}
            second_half_prop_types = sorted([prop for prop in prop_types if '2h' in prop or 'second_half' in prop or 'q3_q4' in prop])

    payload = {
        'provider': 'balldontlie',
        'generated_at': datetime.utcnow().isoformat() + 'Z',
        'documented': {
            'odds_endpoint': 'https://api.balldontlie.io/v2/odds',
            'player_props_endpoint': 'https://api.balldontlie.io/v2/odds/player_props',
            'documented_prop_types_relevant_to_this_app': ['points', 'assists', 'rebounds'],
            'documented_second_half_prop_types': [],
        },
        'observed_in_live_response': {
            'checked_dates': checked_dates,
            'game_level_vendors': observed_vendors,
            'game_level_fields': observed_game_level_keys,
            'authorization_status': auth_error or 'ok',
            'player_prop_count': len(player_props_payload),
            'player_prop_types': sorted(prop_types),
            'player_prop_vendors': sorted({row.get('vendor') for row in player_props_payload if row.get('vendor')}),
            'nba_second_half_player_props_exist': bool(second_half_prop_types),
            'second_half_prop_types': second_half_prop_types,
        },
        'not_observed': {
            'documented_relevant_prop_types_not_seen': sorted({'points', 'assists', 'rebounds'} - set(prop_types)),
            'second_half_prop_types': second_half_prop_types if second_half_prop_types else ['not observed'],
        },
        'sample_game_level_rows': odds_games[:10],
        'sample_player_props': player_props_payload[:25],
    }
    save_json(payload, OUTPUTS_DIR / 'balldontlie_live_market_audit.json')
    return payload


def _build_historical_second_half_context(raw_df: pd.DataFrame, prediction_target: str) -> tuple[dict[str, Any], str]:
    target_stat = get_target_spec(prediction_target).stat_type
    row = raw_df.loc[(raw_df['validation_status'] == 'valid') & (raw_df['split_quality'] == 'actual')].sort_values('game_date').iloc[-1]
    player_name = str(row['player_name'])
    history = raw_df.loc[
        (raw_df['player_name'].astype(str).str.lower() == player_name.lower())
        & (pd.to_datetime(raw_df['game_date']) < pd.to_datetime(row['game_date']))
        & (raw_df['validation_status'] == 'valid')
    ].copy()
    history['game_date'] = pd.to_datetime(history['game_date'])
    history['second_half_points'] = history['full_game_points'] - history['first_half_points']
    history['second_half_assists'] = history['full_game_assists'] - history['first_half_assists']
    history['second_half_rebounds'] = history['full_game_rebounds'] - history['first_half_rebounds']
    selected_game = {
        'game_id': row['game_id'],
        'game_date': row['game_date'],
        'home_team': row['team_abbreviation'] if bool(row['home']) else row['opponent'],
        'visitor_team': row['opponent'] if bool(row['home']) else row['team_abbreviation'],
    }
    feature_bundle = _build_recent_feature_bundle(history, selected_game, row['opponent'], row['team_abbreviation'])
    context = {
        'player_name': player_name,
        'player_id': row['player_id'],
        'team': row['team_abbreviation'],
        'opponent': row['opponent'],
        'game_status': 'Halftime',
        'game_date': row['game_date'],
        'current_points': row['first_half_points'],
        'current_assists': row['first_half_assists'],
        'current_rebounds': row['first_half_rebounds'],
        'current_fga': row['first_half_fga'],
        'current_fta': row['first_half_fta'],
        'current_minutes': None,
        'current_turnovers': 0.0,
        'current_score_margin': row['halftime_score_margin'],
        'current_period': 2,
        'current_game_clock': 'Halftime',
        'first_half_points': row['first_half_points'],
        'first_half_assists': row['first_half_assists'],
        'first_half_rebounds': row['first_half_rebounds'],
        'first_half_fga': row['first_half_fga'],
        'first_half_fta': row['first_half_fta'],
        'halftime_score_margin': row['halftime_score_margin'],
        'split_quality': 'actual',
        **feature_bundle,
    }
    context['line'] = None
    context[f'first_half_{target_stat}'] = row[f'first_half_{target_stat}']
    return context, player_name


def run_real_integration_tests(theodds_audit: dict[str, Any]) -> str:
    lines = [
        '# Real Integration Test Report',
        '',
        'This report exercises the same service, odds, and prediction modules used by the app in a headless workflow.',
        '',
    ]

    api_service = NBADataService(mode='api')
    raw_df = load_csv(PROJECT_ROOT / 'data' / 'raw' / 'real_raw_games.csv')
    raw_df['game_date'] = pd.to_datetime(raw_df['game_date'])

    if theodds_audit.get('events_checked'):
        event = theodds_audit['events_checked'][0]
        game = {
            'game_id': event['event_id'],
            'home_team_name': event.get('home_team'),
            'visitor_team_name': event.get('away_team'),
            'home_team': str(event.get('home_team') or '').split()[-1].upper()[:3],
            'visitor_team': str(event.get('away_team') or '').split()[-1].upper()[:3],
            'game_date': str(event.get('commence_time') or '')[:10],
            'provider_name': 'the_odds_api',
            'status': 'Scheduled',
        }
    else:
        raise ValueError('No The Odds API events were available for integration testing.')

    full_game_request = event.get('full_game_request', {})
    sample_outcomes = full_game_request.get('sample_outcomes', [])
    if not sample_outcomes:
        raise ValueError('The live full-game odds audit did not include sample outcomes for integration testing.')

    player_name = next((row.get('description') for row in sample_outcomes if row.get('description')), None)
    if not player_name:
        raise ValueError('Could not find a player with live full-game odds for integration testing.')

    selected_game = {
        'game_id': game['game_id'],
        'home_team_name': game['home_team_name'],
        'visitor_team_name': game['visitor_team_name'],
        'home_team': game['home_team'],
        'visitor_team': game['visitor_team'],
        'game_date': game['game_date'],
        'provider_name': 'the_odds_api',
        'status': game['status'],
    }
    for prediction_target in FULL_GAME_TARGETS:
        market_key = FULL_GAME_MARKET_MAP[get_target_spec(prediction_target).stat_type]
        matching_rows = [
            row
            for row in sample_outcomes
            if row.get('market') == market_key and str(row.get('description') or '').strip().lower() == player_name.strip().lower()
        ]
        if not matching_rows:
            matching_rows = [row for row in sample_outcomes if row.get('market') == market_key and row.get('description')]
        line = safe_float(matching_rows[0].get('point')) if matching_rows else None
        books = {str(row.get('bookmaker')) for row in matching_rows if row.get('bookmaker')}
        scenario_player = matching_rows[0].get('description') if matching_rows and matching_rows[0].get('description') else player_name
        recent_history = api_service._get_recent_history(scenario_player, limit=10, selected_game=selected_game)
        feature_bundle = _build_recent_feature_bundle(recent_history, selected_game, None, None)
        test_payload = {'player_name': scenario_player, **feature_bundle}
        test_payload['line'] = line
        prediction = predict_target(test_payload, prediction_target=prediction_target, model_type='random_forest')
        lines.append(f"## {prediction_target}")
        lines.append(f"- Player: {scenario_player}")
        lines.append(f"- Real odds line found: {'yes' if line is not None else 'no'}")
        lines.append(f"- Sportsbooks observed: {', '.join(sorted(book for book in books if book and book != 'None')) or 'none'}")
        lines.append(f"- Prediction produced: {'yes' if prediction.get('projected_value') is not None else 'no'}")
        lines.append(f"- Edge computed: {'yes' if prediction.get('edge') is not None else 'no'}")
        lines.append('')

    second_half_payload, second_half_player = _build_historical_second_half_context(raw_df, 'second_half_points')
    second_half_prediction = predict_target(second_half_payload, prediction_target='second_half_points', model_type='random_forest')
    lines.append('## second_half_points')
    lines.append(f"- Player: {second_half_player}")
    lines.append('- Real halftime context source: historical actual play-by-play split row')
    lines.append(f"- Prediction produced: {'yes' if second_half_prediction.get('projected_value') is not None else 'no'}")
    lines.append('- Odds status: unsupported in current app provider configuration for NBA second-half player props')
    lines.append('')

    report_text = '\n'.join(lines).strip() + '\n'
    report_path = OUTPUTS_DIR / 'real_integration_test_report.md'
    report_path.write_text(report_text, encoding='utf-8')
    log(f'Saved markdown report to {report_path}')
    return report_text


def main() -> None:
    ensure_directories([OUTPUTS_DIR])
    generate_fake_or_sample_dependency_report()
    build_training_datasets(source='real')
    refresh_second_half_model_artifacts()
    feature_df = _load_feature_frame()
    run_backtests(feature_df)
    theodds_audit = audit_theoddsapi_live()
    audit_balldontlie_live()
    run_real_integration_tests(theodds_audit)


if __name__ == '__main__':
    main()
