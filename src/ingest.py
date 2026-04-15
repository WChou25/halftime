"""Historical data ingestion and data-quality normalization."""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BALLDONTLIE_API_KEY_ENV,
    BALLDONTLIE_BASE_URL,
    OUTPUTS_DIR,
    RAW_DATA_DIR,
    RAW_REAL_DATA_PATH,
    RAW_REAL_PLAYS_PATH,
    RAW_SAMPLE_DATA_PATH,
    SAMPLE_INPUTS_DIR,
)
from src.targets import STAT_TYPES
from src.utils import ensure_directories, log, safe_float, safe_int, save_csv, save_json

try:
    from nba_api.stats.endpoints import playbyplayv3
except Exception:
    playbyplayv3 = None

try:
    from nba_api.stats.endpoints import scoreboardv2
except Exception:
    scoreboardv2 = None

PLAYERS = {
    'Luka Doncic': {'points': 31.5, 'assists': 8.4, 'rebounds': 8.8, 'usage': 1.12, 'minutes_mean': 18.9, 'efficiency': 1.16},
    'Nikola Jokic': {'points': 27.0, 'assists': 9.1, 'rebounds': 12.3, 'usage': 1.00, 'minutes_mean': 18.1, 'efficiency': 1.20},
    'Jayson Tatum': {'points': 28.4, 'assists': 5.6, 'rebounds': 8.2, 'usage': 1.04, 'minutes_mean': 18.7, 'efficiency': 1.08},
    'Stephen Curry': {'points': 29.1, 'assists': 6.0, 'rebounds': 5.1, 'usage': 1.08, 'minutes_mean': 17.8, 'efficiency': 1.19},
    'Giannis Antetokounmpo': {'points': 30.3, 'assists': 6.3, 'rebounds': 11.5, 'usage': 1.10, 'minutes_mean': 18.4, 'efficiency': 1.18},
}
OPPONENTS = ['LAL', 'BOS', 'DEN', 'MIL', 'PHX', 'MIN', 'NYK', 'MIA', 'SAC', 'OKC']


def generate_sample_raw_data(seed: int = 42, games_per_player: int = 80) -> pd.DataFrame:
    """Generate synthetic historical player-game records for all supported targets."""
    rng = np.random.default_rng(seed)
    ensure_directories([RAW_DATA_DIR, SAMPLE_INPUTS_DIR, OUTPUTS_DIR])

    rows: list[dict[str, Any]] = []
    start_date = datetime(2025, 10, 1)

    for player_name, profile in PLAYERS.items():
        for game_number in range(games_per_player):
            game_date = start_date + timedelta(days=game_number * 2 + int(rng.integers(0, 2)))
            game_id = f"{player_name[:3].upper()}_{game_date.strftime('%Y%m%d')}_{game_number:03d}"
            opponent = str(rng.choice(OPPONENTS))
            home = bool(rng.integers(0, 2))
            full_game_minutes = float(np.clip(rng.normal(35.8, 3.8), 24.0, 42.0))
            first_half_minutes = float(np.clip(rng.normal(profile['minutes_mean'], 2.0), 12.0, 24.0))
            halftime_score_margin = int(np.clip(rng.normal(0, 10), -22, 22))
            full_game_fga = float(np.clip(rng.normal(20 * profile['usage'], 3.0), 8, 30))
            full_game_fta = float(np.clip(rng.normal(6 * profile['usage'], 2.0), 0, 16))
            full_game_turnovers = float(np.clip(rng.normal(3.2 * profile['usage'], 1.0), 0, 8))

            first_half_points = float(np.clip(
                0.92 * full_game_fga * 0.5 * profile['efficiency']
                + 0.72 * full_game_fta * 0.5
                + rng.normal(0, 3.2),
                4,
                28,
            ))
            second_half_points = float(np.clip(
                profile['points'] * 0.48
                + 0.34 * (first_half_points - profile['points'] / 2)
                - 0.11 * max(halftime_score_margin - 8, 0)
                + 0.06 * max(-halftime_score_margin - 8, 0)
                + rng.normal(0, 3.0),
                4,
                26,
            ))
            first_half_assists = float(np.clip(rng.normal(profile['assists'] * 0.46, 1.4), 0, 10))
            second_half_assists = float(np.clip(
                profile['assists'] * 0.54 + 0.10 * (first_half_assists - profile['assists'] / 2) + rng.normal(0, 1.2),
                0,
                11,
            ))
            first_half_rebounds = float(np.clip(rng.normal(profile['rebounds'] * 0.47, 1.6), 0, 12))
            second_half_rebounds = float(np.clip(
                profile['rebounds'] * 0.53 + 0.08 * (first_half_rebounds - profile['rebounds'] / 2) + rng.normal(0, 1.5),
                0,
                14,
            ))

            full_game_points = round(first_half_points + second_half_points, 1)
            full_game_assists = round(first_half_assists + second_half_assists, 1)
            full_game_rebounds = round(first_half_rebounds + second_half_rebounds, 1)
            first_half_fga = round(full_game_fga * 0.5 + rng.normal(0, 1.0), 1)
            first_half_fta = round(full_game_fta * 0.5 + rng.normal(0, 0.8), 1)

            rows.append(
                {
                    'player_name': player_name,
                    'player_id': None,
                    'game_date': game_date.strftime('%Y-%m-%d'),
                    'game_id': game_id,
                    'opponent': opponent,
                    'home': home,
                    'team_abbreviation': 'SMP',
                    'full_game_minutes': round(full_game_minutes, 1),
                    'full_game_fga': round(full_game_fga, 1),
                    'full_game_fta': round(full_game_fta, 1),
                    'full_game_turnovers': round(full_game_turnovers, 1),
                    'full_game_points': full_game_points,
                    'full_game_assists': full_game_assists,
                    'full_game_rebounds': full_game_rebounds,
                    'first_half_points': round(first_half_points, 1),
                    'first_half_assists': round(first_half_assists, 1),
                    'first_half_rebounds': round(first_half_rebounds, 1),
                    'first_half_minutes': round(first_half_minutes, 1),
                    'first_half_fga': max(round(first_half_fga, 1), 0.0),
                    'first_half_fta': max(round(first_half_fta, 1), 0.0),
                    'halftime_score_margin': float(halftime_score_margin),
                    'split_quality': 'actual',
                    'context_status': 'sample',
                    'source_provider': 'sample',
                    'source_quality': 'actual',
                    'data_source': 'sample',
                    'validation_status': 'valid',
                    'drop_reasons': '',
                    'raw_minutes_text': str(round(full_game_minutes, 1)),
                }
            )

    df = pd.DataFrame(rows).sort_values(['player_name', 'game_date']).reset_index(drop=True)
    _, report = apply_data_quality_rules(df)
    save_csv(df, RAW_SAMPLE_DATA_PATH)
    save_data_quality_report(report)
    log(f'Generated {len(df)} synthetic raw rows across {len(PLAYERS)} players.')
    return df


def fetch_remote_data(
    endpoint: str,
    params: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: int = 20,
    max_retries: int = 5,
) -> dict[str, Any]:
    headers = {'Authorization': api_key} if api_key else {}
    for attempt in range(max_retries + 1):
        response = requests.get(endpoint, params=params or {}, headers=headers, timeout=timeout)
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()
        retry_after = safe_float(response.headers.get('Retry-After'), 0.0) or 0.0
        wait_seconds = max(retry_after, min(2 ** attempt, 30))
        if attempt >= max_retries:
            response.raise_for_status()
        log(f'rate limited | endpoint={endpoint} | wait_seconds={wait_seconds:.1f}')
        time.sleep(wait_seconds)
    raise RuntimeError(f'Unreachable retry flow for endpoint: {endpoint}')


def fetch_real_raw_data(start_date: str, end_date: str, api_key: str | None = None) -> pd.DataFrame:
    """Pull historical box scores and derive normalized raw rows."""
    api_key = api_key or os.getenv(BALLDONTLIE_API_KEY_ENV)
    if not api_key:
        raise ValueError(f'{BALLDONTLIE_API_KEY_ENV} is required for real-data ingestion.')

    ensure_directories([RAW_DATA_DIR, OUTPUTS_DIR])
    game_rows: list[dict[str, Any]] = []
    play_rows: list[dict[str, Any]] = []

    for game_day in _date_range(start_date, end_date):
        nba_game_map = _build_nba_game_map_for_date(game_day)
        games_payload = fetch_remote_data(
            f'{BALLDONTLIE_BASE_URL}/games',
            params={'dates[]': game_day, 'per_page': 100},
            api_key=api_key,
        )
        games = games_payload.get('data', [])
        log(f'Fetched {len(games)} games for {game_day}')
        for game in games:
            game_id = str(game.get('id') or '')
            if not game_id:
                continue
            nba_game_id = _resolve_nba_game_id(game, nba_game_map)
            stats_payload = fetch_remote_data(
                f'{BALLDONTLIE_BASE_URL}/stats',
                params={'game_ids[]': game_id, 'per_page': 100},
                api_key=api_key,
            )
            normalized_plays = _fetch_optional_play_by_play(nba_game_id) if nba_game_id else []
            if normalized_plays:
                play_rows.extend(normalized_plays)
            split_map = derive_first_half_splits_by_player(normalized_plays, game)

            for stat_row in stats_payload.get('data', []):
                normalized = normalize_real_stat_row(stat_row=stat_row, split_map=split_map, nba_game_id=nba_game_id)
                if normalized is not None:
                    game_rows.append(normalized)

    if not game_rows:
        raise ValueError('No real historical rows were returned for the requested date range.')

    raw_df = pd.DataFrame(game_rows).sort_values(['player_name', 'game_date']).reset_index(drop=True)
    raw_df, report = apply_data_quality_rules(raw_df)
    save_csv(raw_df, RAW_REAL_DATA_PATH)
    if play_rows:
        plays_df = pd.DataFrame(play_rows).sort_values(['game_id', 'period', 'action_number']).reset_index(drop=True)
        save_csv(plays_df, RAW_REAL_PLAYS_PATH)
    save_data_quality_report(report)
    log(f'Saved {len(raw_df)} normalized real rows to {RAW_REAL_DATA_PATH}')
    return raw_df


def _date_range(start_date: str, end_date: str) -> list[str]:
    start = datetime.strptime(start_date, '%Y-%m-%d').date()
    end = datetime.strptime(end_date, '%Y-%m-%d').date()
    if end < start:
        raise ValueError('end_date must be on or after start_date')
    values: list[str] = []
    current = start
    while current <= end:
        values.append(current.isoformat())
        current += timedelta(days=1)
    return values


def _fetch_optional_play_by_play(game_id: str) -> list[dict[str, Any]]:
    if playbyplayv3 is None:
        return []
    try:
        payload = playbyplayv3.PlayByPlayV3(game_id=game_id).get_dict()
    except Exception as exc:
        log(f'play-by-play unavailable | game_id={game_id} | error={exc}')
        return []

    raw_actions = payload.get('game', {}).get('actions', []) or payload.get('actions', []) or []
    rows = []
    for action in raw_actions:
        rows.append(
            {
                'game_id': str(game_id),
                'period': safe_int(action.get('period'), 0) or 0,
                'clock': str(action.get('clock') or ''),
                'action_number': safe_int(action.get('actionNumber') or action.get('orderNumber'), 0) or 0,
                'player_id': safe_int(action.get('personId') or action.get('playerId'), 0) or 0,
                'player_name': str(action.get('playerName') or action.get('playerNameI') or ''),
                'player_name_initial': str(action.get('playerNameI') or ''),
                'assist_player_id': safe_int(
                    action.get('assistPersonId')
                    or action.get('assistPlayerId')
                    or action.get('assistPersonID'),
                    0,
                ) or 0,
                'assist_player_name': str(
                    action.get('assistPlayerName')
                    or action.get('assistPlayerNameInitial')
                    or action.get('assistPlayerNameI')
                    or ''
                ),
                'team_id': str(action.get('teamId') or ''),
                'team_abbreviation': str(action.get('teamTricode') or action.get('teamAbbreviation') or ''),
                'action_type': str(action.get('actionType') or action.get('action_type') or ''),
                'sub_type': str(action.get('subType') or action.get('sub_type') or ''),
                'description': str(action.get('description') or action.get('actionDescription') or ''),
                'score_home': safe_float(action.get('scoreHome')),
                'score_away': safe_float(action.get('scoreAway')),
            }
        )
    return rows


def derive_first_half_splits_by_player(plays: list[dict[str, Any]], game: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Derive actual first-half stat splits from play-by-play when possible."""
    if not plays:
        return {}

    home_team = game.get('home_team', {}) if isinstance(game.get('home_team'), dict) else {}
    visitor_team = game.get('visitor_team', {}) if isinstance(game.get('visitor_team'), dict) else {}
    home_team_id = str(home_team.get('id') or '')
    visitor_team_id = str(visitor_team.get('id') or '')
    split_map: dict[str, dict[str, Any]] = {}
    halftime_margin_by_team: dict[str, float] = {home_team_id: 0.0, visitor_team_id: 0.0}

    for play in sorted(plays, key=lambda row: (row['period'], row['action_number'])):
        if play['period'] not in {1, 2}:
            continue
        player_id = safe_int(play.get('player_id'), 0) or 0
        player_keys = _player_key_candidates(play.get('player_name'), play.get('player_name_initial'))
        if player_id or player_keys:
            split = next((split_map[key] for key in player_keys if key in split_map), None)
            if split is None:
                split = (
                    {
                        'first_half_points': 0.0,
                        'first_half_assists': 0.0,
                        'first_half_rebounds': 0.0,
                        'first_half_fga': 0.0,
                        'first_half_fta': 0.0,
                        'first_half_minutes': None,
                        'halftime_score_margin': None,
                        'has_actual_splits': False,
                    }
                )
            for split_key in player_keys or [str(player_id)]:
                split_map[split_key] = split
            if player_id:
                split_map[str(player_id)] = split
            if not split.get('halftime_score_margin'):
                split.setdefault('halftime_score_margin', None)
            _apply_play_to_split(split_map=split_map, split=split, play=play)

        score_home = safe_float(play.get('score_home'))
        score_away = safe_float(play.get('score_away'))
        if score_home is not None and score_away is not None:
            halftime_margin_by_team[home_team_id] = round(score_home - score_away, 1)
            halftime_margin_by_team[visitor_team_id] = round(score_away - score_home, 1)

    for split in split_map.values():
        total_stat_events = split['first_half_points'] + split['first_half_assists'] + split['first_half_rebounds'] + split['first_half_fga'] + split['first_half_fta']
        split['has_actual_splits'] = total_stat_events > 0

    for play in plays:
        team_id = str(play.get('team_id') or '')
        for player_key in _player_key_candidates(play.get('player_name'), play.get('player_name_initial')):
            if player_key in split_map and team_id in halftime_margin_by_team:
                split_map[player_key]['halftime_score_margin'] = halftime_margin_by_team[team_id]
    return split_map


def _apply_play_to_split(split_map: dict[str, dict[str, Any]], split: dict[str, Any], play: dict[str, Any]) -> None:
    action_type = str(play.get('action_type') or '').lower()
    sub_type = str(play.get('sub_type') or '').lower()
    description = str(play.get('description') or '').lower()
    assist_player_id = safe_int(play.get('assist_player_id'), 0) or 0

    is_free_throw = 'free throw' in action_type or 'free throw' in description or 'free throw' in sub_type
    is_shot_attempt = any(token in action_type for token in ['shot', 'jumper', 'layup', 'dunk']) or any(
        token in description for token in ['shot', 'jumper', 'layup', 'dunk', 'hook']
    )
    is_rebound = 'rebound' in action_type or 'rebound' in description
    made = 'made' in action_type or 'made' in description

    if is_free_throw:
        split['first_half_fta'] += 1
        if made:
            split['first_half_points'] += 1
        return

    if is_shot_attempt:
        split['first_half_fga'] += 1
        if made:
            split['first_half_points'] += 3 if any(token in description for token in ['3pt', '3-pt']) else 2
            assist_name_match = re.search(r'\(([^()]+?)\s+\d+\s+AST\)', description, flags=re.IGNORECASE)
            assist_keys = _player_key_candidates(play.get('assist_player_name'), assist_name_match.group(1) if assist_name_match else '')
            if assist_player_id:
                assist_keys.add(str(assist_player_id))
            if assist_keys:
                assist_split = next((split_map[key] for key in assist_keys if key in split_map), None)
                if assist_split is None:
                    assist_split = (
                        {
                            'first_half_points': 0.0,
                            'first_half_assists': 0.0,
                            'first_half_rebounds': 0.0,
                            'first_half_fga': 0.0,
                            'first_half_fta': 0.0,
                            'first_half_minutes': None,
                            'halftime_score_margin': None,
                            'has_actual_splits': False,
                        }
                    )
                for assist_key in assist_keys:
                    split_map[assist_key] = assist_split
                assist_split['first_half_assists'] += 1
        return

    if is_rebound:
        split['first_half_rebounds'] += 1


def normalize_real_stat_row(
    stat_row: dict[str, Any],
    split_map: dict[int, dict[str, Any]] | None = None,
    nba_game_id: str | None = None,
) -> dict[str, Any] | None:
    """Normalize one BallDontLie stat row into the raw training schema."""
    split_map = split_map or {}
    player = stat_row.get('player', {}) if isinstance(stat_row.get('player'), dict) else {}
    game = stat_row.get('game', {}) if isinstance(stat_row.get('game'), dict) else {}
    team = stat_row.get('team', {}) if isinstance(stat_row.get('team'), dict) else {}
    home_team = game.get('home_team', {}) if isinstance(game.get('home_team'), dict) else {}
    visitor_team = game.get('visitor_team', {}) if isinstance(game.get('visitor_team'), dict) else {}

    player_name = f"{player.get('first_name', '')} {player.get('last_name', '')}".strip()
    if not player_name:
        return None

    player_id = safe_int(player.get('id'), 0) or 0
    minutes = parse_minutes(stat_row.get('min'))
    full_game_points = safe_float(stat_row.get('pts'))
    full_game_assists = safe_float(stat_row.get('ast'))
    full_game_rebounds = safe_float(stat_row.get('reb'))
    full_game_fga = safe_float(stat_row.get('fga'), 0.0) or 0.0
    full_game_fta = safe_float(stat_row.get('fta'), 0.0) or 0.0
    full_game_turnovers = safe_float(stat_row.get('turnover'), 0.0) or 0.0
    home_score = safe_float(game.get('home_team_score'), 0.0) or 0.0
    visitor_score = safe_float(game.get('visitor_team_score'), 0.0) or 0.0
    home = team.get('id') == home_team.get('id')
    opponent = visitor_team.get('abbreviation', 'OPP') if home else home_team.get('abbreviation', 'OPP')
    final_margin = (home_score - visitor_score) if home else (visitor_score - home_score)
    team_abbreviation = str(team.get('abbreviation') or team.get('full_name') or '')

    if all(value is None for value in [full_game_points, full_game_assists, full_game_rebounds]):
        return None

    player_keys = _player_key_candidates(player_name)
    actual_split = next((split_map[key] for key in player_keys if key in split_map), None) or split_map.get(str(player_id))
    actual_split_usable = bool(
        actual_split
        and actual_split.get('has_actual_splits')
        and (
            full_game_points is None
            or safe_float(actual_split.get('first_half_points'), 0.0) <= (safe_float(full_game_points, 0.0) or 0.0) + 0.5
        )
        and (
            full_game_assists is None
            or safe_float(actual_split.get('first_half_assists'), 0.0) <= (safe_float(full_game_assists, 0.0) or 0.0) + 0.5
        )
        and (
            full_game_rebounds is None
            or safe_float(actual_split.get('first_half_rebounds'), 0.0) <= (safe_float(full_game_rebounds, 0.0) or 0.0) + 0.5
        )
    )
    split_quality = 'actual' if actual_split_usable else 'estimated'
    split_bundle = (
        {
            'first_half_points': round(actual_split.get('first_half_points', 0.0), 1),
            'first_half_assists': round(actual_split.get('first_half_assists', 0.0), 1),
            'first_half_rebounds': round(actual_split.get('first_half_rebounds', 0.0), 1),
            'first_half_fga': round(actual_split.get('first_half_fga', 0.0), 1),
            'first_half_fta': round(actual_split.get('first_half_fta', 0.0), 1),
            'first_half_minutes': round(estimate_first_half_minutes(minutes), 1),
            'halftime_score_margin': round(safe_float(actual_split.get('halftime_score_margin'), final_margin * 0.5) or 0.0, 1),
        }
        if split_quality == 'actual'
        else estimate_first_half_bundle(
            full_game_points=full_game_points,
            full_game_assists=full_game_assists,
            full_game_rebounds=full_game_rebounds,
            minutes=minutes,
            fga=full_game_fga,
            fta=full_game_fta,
            final_margin=final_margin,
        )
    )

    return {
        'player_name': player_name,
        'player_id': player_id or None,
        'game_date': str(game.get('date', ''))[:10],
        'game_id': str(game.get('id', '')),
        'nba_game_id': str(nba_game_id or ''),
        'opponent': opponent,
        'home': bool(home),
        'team_abbreviation': team_abbreviation,
        'full_game_minutes': round(minutes, 1),
        'full_game_fga': round(full_game_fga, 1),
        'full_game_fta': round(full_game_fta, 1),
        'full_game_turnovers': round(full_game_turnovers, 1),
        'full_game_points': round(full_game_points, 1) if full_game_points is not None else np.nan,
        'full_game_assists': round(full_game_assists, 1) if full_game_assists is not None else np.nan,
        'full_game_rebounds': round(full_game_rebounds, 1) if full_game_rebounds is not None else np.nan,
        **split_bundle,
        'split_quality': split_quality,
        'context_status': f'historical_{split_quality}',
        'source_provider': 'balldontlie+nba_api' if split_quality == 'actual' else 'balldontlie',
        'source_quality': split_quality,
        'data_source': 'real',
        'validation_status': 'pending',
        'drop_reasons': '',
        'raw_minutes_text': str(stat_row.get('min') or ''),
    }


def estimate_first_half_bundle(
    *,
    full_game_points: float | None,
    full_game_assists: float | None,
    full_game_rebounds: float | None,
    minutes: float,
    fga: float,
    fta: float,
    final_margin: float,
) -> dict[str, float]:
    return {
        'first_half_points': round((safe_float(full_game_points, 0.0) or 0.0) * 0.52, 1),
        'first_half_assists': round((safe_float(full_game_assists, 0.0) or 0.0) * 0.49, 1),
        'first_half_rebounds': round((safe_float(full_game_rebounds, 0.0) or 0.0) * 0.48, 1),
        'first_half_minutes': round(estimate_first_half_minutes(minutes), 1),
        'first_half_fga': round(fga * 0.51, 1),
        'first_half_fta': round(fta * 0.54, 1),
        'halftime_score_margin': round(final_margin * 0.5, 1),
    }


def estimate_first_half_minutes(minutes: float | Any) -> float:
    minutes = safe_float(minutes, 0.0) or 0.0
    return min(max(minutes * 0.52, 0.0), 24.0)


def parse_minutes(value: Any) -> float:
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text:
        return 0.0
    if ':' in text:
        minutes_part, seconds_part = text.split(':', 1)
        return (safe_float(minutes_part, 0.0) or 0.0) + ((safe_float(seconds_part, 0.0) or 0.0) / 60.0)
    return safe_float(text, 0.0) or 0.0


def _build_nba_game_map_for_date(game_day: str) -> dict[tuple[str, str], str]:
    if scoreboardv2 is None:
        return {}
    try:
        scoreboard_df = scoreboardv2.ScoreboardV2(game_date=datetime.strptime(game_day, '%Y-%m-%d').strftime('%m/%d/%Y')).get_data_frames()[0]
    except Exception as exc:
        log(f'nba game map unavailable | date={game_day} | error={exc}')
        return {}
    game_map: dict[tuple[str, str], str] = {}
    for _, row in scoreboard_df.iterrows():
        game_id = str(row['GAME_ID'])
        gamecode = str(row.get('GAMECODE') or '')
        matchup = gamecode.split('/', 1)[1] if '/' in gamecode else ''
        visitor_abbr = matchup[:3].upper() if len(matchup) >= 6 else ''
        home_abbr = matchup[3:6].upper() if len(matchup) >= 6 else ''
        game_map[(str(safe_int(row['HOME_TEAM_ID'], 0) or 0), str(safe_int(row['VISITOR_TEAM_ID'], 0) or 0))] = game_id
        if home_abbr and visitor_abbr:
            game_map[(home_abbr, visitor_abbr)] = game_id
    return game_map


def _resolve_nba_game_id(game: dict[str, Any], nba_game_map: dict[tuple[str, str], str]) -> str | None:
    home_team = game.get('home_team', {}) if isinstance(game.get('home_team'), dict) else {}
    visitor_team = game.get('visitor_team', {}) if isinstance(game.get('visitor_team'), dict) else {}
    id_key = (str(safe_int(home_team.get('id'), 0) or 0), str(safe_int(visitor_team.get('id'), 0) or 0))
    abbr_key = (str(home_team.get('abbreviation') or '').upper(), str(visitor_team.get('abbreviation') or '').upper())
    return nba_game_map.get(id_key) or nba_game_map.get(abbr_key)


def _normalize_player_key(value: Any) -> str:
    return ''.join(character for character in str(value or '').strip().lower() if character.isalnum())


def _player_key_candidates(*values: Any) -> set[str]:
    candidates: set[str] = set()
    for value in values:
        text = str(value or '').strip()
        if not text:
            continue
        normalized = _normalize_player_key(text)
        if normalized:
            candidates.add(normalized)
        cleaned_parts = [part for part in re.split(r'[^A-Za-z0-9]+', text) if part]
        if not cleaned_parts:
            continue
        if len(cleaned_parts) >= 2:
            last_parts = cleaned_parts[-2:] if cleaned_parts[-1].lower() in {'jr', 'sr', 'ii', 'iii', 'iv'} else [cleaned_parts[-1]]
            last_key = _normalize_player_key(''.join(last_parts))
            if last_key:
                candidates.add(last_key)
            initial_last_key = _normalize_player_key(f"{cleaned_parts[0][0]}{''.join(last_parts)}")
            if initial_last_key:
                candidates.add(initial_last_key)
        else:
            candidates.add(_normalize_player_key(cleaned_parts[0]))
    return candidates


def apply_data_quality_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply row-level validation flags and build a reusable report."""
    working = df.copy()
    duplicate_mask = working.duplicated(subset=['player_name', 'game_id'], keep='first') if {'player_name', 'game_id'}.issubset(working.columns) else pd.Series(False, index=working.index)

    reason_counter: Counter[str] = Counter()
    reasons_per_row: list[list[str]] = []

    for idx, row in working.iterrows():
        reasons: list[str] = []
        minutes = safe_float(row.get('full_game_minutes'), 0.0) or 0.0
        if duplicate_mask.iloc[idx]:
            reasons.append('duplicate_player_game')
        if not row.get('player_name') or not row.get('game_id'):
            reasons.append('missing_identity')

        for stat in STAT_TYPES:
            if pd.isna(row.get(f'full_game_{stat}')):
                reasons.append(f'missing_full_game_{stat}')

        if minutes <= 0:
            reasons.append('zero_minutes')

        zero_boxscore = minutes <= 0 and all((safe_float(row.get(f'full_game_{stat}'), 0.0) or 0.0) == 0 for stat in STAT_TYPES)
        if zero_boxscore:
            reasons.append('dnp_or_inactive_zero_boxscore')

        if reasons:
            reason_counter.update(reasons)
            if row.get('split_quality') != 'actual':
                working.at[idx, 'split_quality'] = 'invalid'
        reasons_per_row.append(sorted(set(reasons)))

    working['drop_reasons'] = ['|'.join(reasons) for reasons in reasons_per_row]
    working['validation_status'] = ['invalid' if reasons else 'valid' for reasons in reasons_per_row]

    reason_rows = [{'reason': reason, 'count': int(count)} for reason, count in sorted(reason_counter.items())]
    split_quality_counts = working['split_quality'].astype(str).value_counts(dropna=False).to_dict() if 'split_quality' in working.columns else {}
    report = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'total_rows': int(len(working)),
        'valid_rows': int((working['validation_status'] == 'valid').sum()),
        'invalid_rows': int((working['validation_status'] == 'invalid').sum()),
        'split_quality_counts': {str(key): int(value) for key, value in split_quality_counts.items()},
        'dropped_rows_by_reason': {row['reason']: row['count'] for row in reason_rows},
        'rows': reason_rows,
    }
    return working, report


def save_data_quality_report(report: dict[str, Any]) -> None:
    save_json(report, OUTPUTS_DIR / 'data_quality_report.json')
    save_csv(pd.DataFrame(report.get('rows', [])), OUTPUTS_DIR / 'data_quality_report.csv')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Ingest sample or real NBA raw data.')
    parser.add_argument('--mode', choices=['sample', 'real'], default='sample')
    parser.add_argument('--start-date', default=(datetime.today().date() - timedelta(days=30)).isoformat())
    parser.add_argument('--end-date', default=datetime.today().date().isoformat())
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.mode == 'sample':
        generate_sample_raw_data()
    else:
        fetch_real_raw_data(start_date=args.start_date, end_date=args.end_date)
