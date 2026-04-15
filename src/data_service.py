"""Unified app-facing NBA data service with target-aware stat context."""

from __future__ import annotations

import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BALLDONTLIE_API_KEY_ENV,
    BALLDONTLIE_BASE_URL,
    DEFAULT_DATA_MODE,
    FEATURE_FRAME_REAL_PATH,
    FEATURE_FRAME_SAMPLE_PATH,
    PRIMARY_NBA_PROVIDER_NAME,
    RAW_REAL_DATA_PATH,
    RAW_SAMPLE_DATA_PATH,
    SECONDARY_PROVIDER_NAME,
)
from src.ingest import derive_first_half_splits_by_player, estimate_first_half_bundle, parse_minutes
from src.targets import STAT_TYPES
from src.utils import load_csv, log, safe_float, safe_int

try:
    from nba_api.live.nba.endpoints import boxscore as live_boxscore
    from nba_api.live.nba.endpoints import scoreboard as live_scoreboard
except Exception:
    live_boxscore = None
    live_scoreboard = None

try:
    from nba_api.stats.endpoints import playbyplayv3
except Exception:
    playbyplayv3 = None


class BallDontLieProvider:
    provider_name = SECONDARY_PROVIDER_NAME

    def __init__(self, api_key: str | None) -> None:
        self.api_key = api_key
        self.session = requests.Session()
        self._cache: dict[tuple[str, tuple[tuple[str, str], ...]], Any] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _request(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            raise ValueError(f'{BALLDONTLIE_API_KEY_ENV} is not set.')
        cache_key = (path, tuple(sorted((str(k), str(v)) for k, v in params.items())))
        if cache_key in self._cache:
            return self._cache[cache_key]
        response = self.session.get(
            f'{BALLDONTLIE_BASE_URL}{path}',
            params=params,
            headers={'Authorization': self.api_key},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        self._cache[cache_key] = payload
        return payload

    def get_games_for_date(self, target_date: date) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            payload = self._request('/games', {'dates[]': target_date.isoformat(), 'per_page': 50})
        except Exception as exc:
            log(f'balldontlie games failed | date={target_date.isoformat()} | error={exc}')
            return []
        rows = []
        for game in payload.get('data', []):
            visitor = game.get('visitor_team', {}) if isinstance(game.get('visitor_team'), dict) else {}
            home = game.get('home_team', {}) if isinstance(game.get('home_team'), dict) else {}
            status = str(game.get('status') or 'Unknown')
            rows.append(
                {
                    'game_id': str(game.get('id') or ''),
                    'display_label': f"{visitor.get('abbreviation', 'AWY')} at {home.get('abbreviation', 'HOME')} | {status}",
                    'matchup': f"{visitor.get('abbreviation', 'AWY')} at {home.get('abbreviation', 'HOME')}",
                    'status': status,
                    'home_team': home.get('abbreviation'),
                    'visitor_team': visitor.get('abbreviation'),
                    'home_team_name': home.get('full_name'),
                    'visitor_team_name': visitor.get('full_name'),
                    'home_team_id': safe_int(home.get('id')),
                    'visitor_team_id': safe_int(visitor.get('id')),
                    'game_date': str(game.get('date') or '')[:10],
                    'provider_name': self.provider_name,
                    'raw_game': game,
                }
            )
        return rows

    def get_game_player_stats(self, game_id: str) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        try:
            payload = self._request('/stats', {'game_ids[]': game_id, 'per_page': 100})
        except Exception as exc:
            log(f'balldontlie stats failed | game_id={game_id} | error={exc}')
            return []
        return payload.get('data', [])

    def get_active_players(self, team_ids: list[int]) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        params: dict[str, Any] = {'per_page': 100}
        for team_id in team_ids:
            params.setdefault('team_ids[]', []).append(team_id)
        try:
            payload = self._request('/players/active', params)
        except Exception as exc:
            log(f'balldontlie active players failed | team_ids={team_ids} | error={exc}')
            return []
        return payload.get('data', [])

    def search_player(self, player_name: str) -> dict[str, Any]:
        if not self.enabled:
            return {}
        try:
            payload = self._request('/players', {'search': player_name, 'per_page': 10})
        except Exception:
            return {}
        normalized_target = _normalize_player_name_key(player_name)
        for row in payload.get('data', []):
            full_name = f"{row.get('first_name', '')} {row.get('last_name', '')}".strip()
            if _normalize_player_name_key(full_name) == normalized_target:
                return row
        return {}

    def get_recent_player_history(self, player_id: int, limit: int = 10) -> pd.DataFrame:
        if not self.enabled or not player_id:
            return pd.DataFrame()
        try:
            payload = self._request('/stats', {'player_ids[]': player_id, 'per_page': 100})
        except Exception as exc:
            log(f'balldontlie recent history failed | player_id={player_id} | error={exc}')
            return pd.DataFrame()

        rows = []
        for stat_row in payload.get('data', []):
            rows.append(_normalize_history_row_from_balldontlie(stat_row))
        if not rows:
            return pd.DataFrame()
        history_df = pd.DataFrame(rows)
        history_df = history_df.loc[history_df['full_game_minutes'].fillna(0) > 0].sort_values('game_date', ascending=False)
        return history_df.head(limit).reset_index(drop=True)


class NbaApiProvider:
    provider_name = PRIMARY_NBA_PROVIDER_NAME

    def __init__(self) -> None:
        self.available = all([live_scoreboard is not None, live_boxscore is not None])
        self._cache: dict[tuple[str, str], Any] = {}

    def get_games_for_date(self, target_date: date) -> list[dict[str, Any]]:
        if not self.available or target_date != date.today():
            return []
        cache_key = ('games', target_date.isoformat())
        if cache_key not in self._cache:
            try:
                self._cache[cache_key] = live_scoreboard.ScoreBoard().get_dict()
            except Exception as exc:
                log(f'nba_api scoreboard failed | error={exc}')
                self._cache[cache_key] = {}
        payload = self._cache[cache_key]
        games = payload.get('scoreboard', {}).get('games', []) or payload.get('games', []) or []
        rows = []
        for game in games:
            away = game.get('awayTeam', {}) or {}
            home = game.get('homeTeam', {}) or {}
            rows.append(
                {
                    'game_id': str(game.get('gameId') or ''),
                    'display_label': f"{away.get('teamTricode', 'AWY')} at {home.get('teamTricode', 'HOME')} | {game.get('gameStatusText') or game.get('gameStatus') or 'Unknown'}",
                    'matchup': f"{away.get('teamTricode', 'AWY')} at {home.get('teamTricode', 'HOME')}",
                    'status': str(game.get('gameStatusText') or game.get('gameStatus') or 'Unknown'),
                    'home_team': home.get('teamTricode'),
                    'visitor_team': away.get('teamTricode'),
                    'home_team_name': _full_team_name(home),
                    'visitor_team_name': _full_team_name(away),
                    'home_team_id': safe_int(home.get('teamId') or home.get('id')),
                    'visitor_team_id': safe_int(away.get('teamId') or away.get('id')),
                    'game_date': _extract_nba_game_date(game) or target_date.isoformat(),
                    'provider_name': self.provider_name,
                    'raw_game': game,
                }
            )
        return rows

    def get_boxscore(self, game_id: str) -> dict[str, Any]:
        cache_key = ('box', str(game_id))
        if cache_key not in self._cache:
            try:
                self._cache[cache_key] = live_boxscore.BoxScore(game_id=str(game_id)).get_dict() if self.available else {}
            except Exception as exc:
                log(f'nba_api boxscore failed | game_id={game_id} | error={exc}')
                self._cache[cache_key] = {}
        return self._cache[cache_key]

    def get_game_plays(self, game_id: str) -> list[dict[str, Any]]:
        if playbyplayv3 is None:
            return []
        cache_key = ('plays', str(game_id))
        if cache_key in self._cache:
            return self._cache[cache_key]
        try:
            payload = playbyplayv3.PlayByPlayV3(game_id=game_id).get_dict()
        except Exception as exc:
            log(f'nba_api play-by-play failed | game_id={game_id} | error={exc}')
            return []
        actions = payload.get('game', {}).get('actions', []) or payload.get('actions', []) or []
        rows = [
            {
                'game_id': str(game_id),
                'period': safe_int(action.get('period'), 0) or 0,
                'action_number': safe_int(action.get('actionNumber') or action.get('orderNumber'), 0) or 0,
                'player_id': safe_int(action.get('personId') or action.get('playerId'), 0) or 0,
                'assist_player_id': safe_int(action.get('assistPersonId') or action.get('assistPlayerId'), 0) or 0,
                'team_id': str(action.get('teamId') or ''),
                'action_type': str(action.get('actionType') or ''),
                'sub_type': str(action.get('subType') or ''),
                'description': str(action.get('description') or action.get('actionDescription') or ''),
                'score_home': safe_float(action.get('scoreHome')),
                'score_away': safe_float(action.get('scoreAway')),
            }
            for action in actions
        ]
        self._cache[cache_key] = rows
        return rows


class NBADataService:
    """Single app-facing service for game, player, and context retrieval."""

    def __init__(self, mode: str = DEFAULT_DATA_MODE, api_key: str | None = None) -> None:
        self.requested_mode = str(mode or DEFAULT_DATA_MODE).strip().lower()
        self.active_mode = 'sample' if self.requested_mode == 'sample' else 'api'
        self.api_key = api_key or os.getenv(BALLDONTLIE_API_KEY_ENV)
        self.status_message = ''
        self.nba_api_provider = NbaApiProvider()
        self.balldontlie_provider = BallDontLieProvider(api_key=self.api_key)
        self._game_lookup: dict[str, dict[str, Any]] = {}
        self._sample_cache: dict[str, Any] | None = None
        self._real_raw_cache: pd.DataFrame | None = None
        self._feature_real_cache: pd.DataFrame | None = None
        self.last_game_discovery_debug: dict[str, Any] = {}

    def get_games_for_date(self, target_date: date) -> list[dict[str, Any]]:
        if self.active_mode == 'sample':
            games = self._get_sample_games(target_date)
            self._game_lookup = {str(game['game_id']): game for game in games}
            self.last_game_discovery_debug = {'requested_date': target_date.isoformat(), 'provider_name': 'sample', 'provider_date_used': target_date.isoformat()}
            return games

        nba_games = self.nba_api_provider.get_games_for_date(target_date)
        bdl_games = self.balldontlie_provider.get_games_for_date(target_date)
        nba_games = _filter_games_for_date(nba_games, target_date)
        bdl_games = _filter_games_for_date(bdl_games, target_date)
        games = _merge_games(nba_games, bdl_games, target_date)
        self._game_lookup = {str(game['game_id']): game for game in games}
        self.last_game_discovery_debug = {
            'requested_date': target_date.isoformat(),
            'provider_name': games[0]['provider_name'] if games else 'none',
            'provider_date_used': games[0]['game_date'] if games else target_date.isoformat(),
        }
        self.status_message = 'Games loaded from providers.' if games else 'No games found.'
        return games

    def get_players_for_game(self, game_id: str, selected_game: dict[str, Any] | None = None) -> list[str]:
        if self.active_mode == 'sample':
            return self._get_sample_players_for_game(game_id)

        selected_game = selected_game or self._game_lookup.get(str(game_id), {})
        names: set[str] = set()

        box_payload = self.nba_api_provider.get_boxscore(game_id)
        for player in _iter_nba_api_players(box_payload):
            full_name = _normalize_nba_api_player_name(player)
            if full_name:
                names.add(full_name)

        for row in self.balldontlie_provider.get_game_player_stats(game_id):
            full_name = _extract_player_name(row)
            if full_name:
                names.add(full_name)

        if not names and selected_game:
            team_ids = [team_id for team_id in [selected_game.get('home_team_id'), selected_game.get('visitor_team_id')] if team_id]
            for row in self.balldontlie_provider.get_active_players(team_ids=team_ids):
                full_name = f"{row.get('first_name', '')} {row.get('last_name', '')}".strip()
                if full_name:
                    names.add(full_name)

        players = sorted(names)
        self.status_message = 'Players loaded.' if players else 'No players available for this game.'
        return players

    def get_player_bundle(self, game_id: str, player_name: str) -> dict[str, Any]:
        if self.active_mode == 'sample':
            context = self._get_sample_player_context(game_id, player_name)
            recent_games_df = self._get_sample_recent_player_history(player_name, limit=10)
        else:
            selected_game = self._game_lookup.get(str(game_id), {})
            context = self._build_live_player_context(game_id, player_name, selected_game)
            recent_games_df = self._get_recent_history(player_name, limit=10, selected_game=selected_game)

        chart_df = recent_games_df[['game_date', 'full_game_points', 'second_half_points']].copy() if {'game_date', 'full_game_points', 'second_half_points'}.issubset(recent_games_df.columns) else pd.DataFrame()
        return {
            'source_mode': self.active_mode,
            'source_note': self.status_message,
            'player_context': context,
            'recent_games_df': recent_games_df,
            'chart_df': chart_df,
        }

    def _build_live_player_context(self, game_id: str, player_name: str, selected_game: dict[str, Any]) -> dict[str, Any]:
        nba_context = _find_nba_player_context(self.nba_api_provider.get_boxscore(game_id), player_name)
        bdl_context = _find_balldontlie_player_context(self.balldontlie_provider.get_game_player_stats(game_id), player_name)
        live_context = nba_context or bdl_context or {}

        plays = self.nba_api_provider.get_game_plays(game_id)
        split_map = derive_first_half_splits_by_player(plays, selected_game.get('raw_game', {})) if plays and selected_game.get('raw_game') else {}
        player_id = safe_int(live_context.get('player_id') or live_context.get('nba_api_player_id'), 0) or 0
        actual_split = split_map.get(player_id)

        if actual_split and actual_split.get('has_actual_splits'):
            split_bundle = {
                'first_half_points': round(actual_split.get('first_half_points', 0.0), 1),
                'first_half_assists': round(actual_split.get('first_half_assists', 0.0), 1),
                'first_half_rebounds': round(actual_split.get('first_half_rebounds', 0.0), 1),
                'first_half_minutes': None,
                'first_half_fga': round(actual_split.get('first_half_fga', 0.0), 1),
                'first_half_fta': round(actual_split.get('first_half_fta', 0.0), 1),
                'halftime_score_margin': round(safe_float(actual_split.get('halftime_score_margin'), live_context.get('margin')) or 0.0, 1),
                'context_status': 'live_actual',
                'split_quality': 'actual',
            }
        else:
            split_bundle = {
                'first_half_points': None,
                'first_half_assists': None,
                'first_half_rebounds': None,
                'first_half_minutes': None,
                'first_half_fga': None,
                'first_half_fta': None,
                'halftime_score_margin': None,
                'context_status': 'insufficient_real_data',
                'split_quality': 'missing_actual',
                'insufficient_reason': 'Real halftime context unavailable from providers.',
            }

        recent_history = self._get_recent_history(player_name, limit=10, selected_game=selected_game)
        feature_bundle = _build_recent_feature_bundle(recent_history, selected_game, live_context.get('opponent'), live_context.get('team_abbreviation'))

        context = {
            'player_name': player_name,
            'player_id': player_id or None,
            'team': live_context.get('team_abbreviation') or selected_game.get('home_team') or selected_game.get('visitor_team'),
            'opponent': live_context.get('opponent'),
            'game_status': live_context.get('game_status') or selected_game.get('status'),
            'game_date': selected_game.get('game_date'),
            'current_points': round(safe_float(live_context.get('points'), 0.0) or 0.0, 1),
            'current_assists': round(safe_float(live_context.get('assists'), 0.0) or 0.0, 1),
            'current_rebounds': round(safe_float(live_context.get('rebounds'), 0.0) or 0.0, 1),
            'current_minutes': round(safe_float(live_context.get('minutes'), 0.0) or 0.0, 1),
            'current_fga': round(safe_float(live_context.get('fga'), 0.0) or 0.0, 1),
            'current_fta': round(safe_float(live_context.get('fta'), 0.0) or 0.0, 1),
            'current_turnovers': round(safe_float(live_context.get('turnovers'), 0.0) or 0.0, 1),
            'current_score_margin': round(safe_float(live_context.get('margin'), 0.0) or 0.0, 1),
            'current_period': safe_int(live_context.get('period'), 0) or 0,
            'current_game_clock': live_context.get('game_clock') or live_context.get('status_text'),
            'provider_summary': {
                'game_discovery': selected_game.get('provider_name'),
                'live_context': live_context.get('source_provider'),
                'recent_history': recent_history['source_provider'].iloc[0] if not recent_history.empty else None,
            },
            'contributing_providers': [provider for provider in [selected_game.get('provider_name'), live_context.get('source_provider')] if provider],
            'context_quality': 'high' if split_bundle['split_quality'] == 'actual' else 'medium',
            'insufficient_reason': split_bundle.get('insufficient_reason'),
            'recent_history': recent_history.to_dict(orient='records'),
            **split_bundle,
            **feature_bundle,
        }
        self.status_message = 'Live player context loaded.'
        return context

    def _get_recent_history(self, player_name: str, limit: int, selected_game: dict[str, Any]) -> pd.DataFrame:
        local_history = self._get_local_recent_history(player_name, limit=limit, selected_game=selected_game)
        player = self.balldontlie_provider.search_player(player_name)
        player_id = safe_int(player.get('id'), 0) or 0
        provider_history = pd.DataFrame()
        if player_id:
            history_df = self.balldontlie_provider.get_recent_player_history(player_id, limit=max(limit * 3, 20))
            provider_history = _filter_history_for_selected_game(history_df, selected_game)
        return _merge_recent_history_frames(provider_history, local_history, limit=limit)

    def _get_local_recent_history(self, player_name: str, limit: int, selected_game: dict[str, Any]) -> pd.DataFrame:
        raw_df = self._load_real_raw_df()
        if raw_df.empty:
            return pd.DataFrame()
        player_history = raw_df.loc[
            (raw_df['player_name'].astype(str).str.lower() == player_name.lower())
            & (raw_df['validation_status'].astype(str) == 'valid')
        ].copy()
        if player_history.empty:
            return pd.DataFrame()
        player_history['second_half_points'] = player_history['full_game_points'] - player_history['first_half_points']
        player_history['second_half_assists'] = player_history['full_game_assists'] - player_history['first_half_assists']
        player_history['second_half_rebounds'] = player_history['full_game_rebounds'] - player_history['first_half_rebounds']
        player_history = _filter_history_for_selected_game(player_history, selected_game)
        return player_history.head(limit).reset_index(drop=True)

    def _load_real_raw_df(self) -> pd.DataFrame:
        if self._real_raw_cache is None:
            if RAW_REAL_DATA_PATH.exists():
                self._real_raw_cache = load_csv(RAW_REAL_DATA_PATH)
                self._real_raw_cache['game_date'] = pd.to_datetime(self._real_raw_cache['game_date'])
            else:
                self._real_raw_cache = pd.DataFrame()
        return self._real_raw_cache.copy()

    def _load_sample_cache(self) -> dict[str, Any]:
        if self._sample_cache is not None:
            return self._sample_cache

        feature_path = FEATURE_FRAME_SAMPLE_PATH if FEATURE_FRAME_SAMPLE_PATH.exists() else RAW_SAMPLE_DATA_PATH
        feature_df = load_csv(feature_path)
        feature_df['game_date'] = pd.to_datetime(feature_df['game_date'])
        raw_df = load_csv(RAW_SAMPLE_DATA_PATH)
        raw_df['game_date'] = pd.to_datetime(raw_df['game_date'])
        latest_rows = feature_df.sort_values('game_date').groupby('player_name', as_index=False).tail(1).sort_values('player_name')
        player_names = latest_rows['player_name'].tolist()
        sample_games = []
        for idx in range(0, len(player_names), 2):
            players = player_names[idx: idx + 2]
            game_id = f'sample_game_{(idx // 2) + 1}'
            sample_games.append(
                {
                    'game_id': game_id,
                    'display_label': f"Sample Game {(idx // 2) + 1}: {' vs '.join(players)}",
                    'matchup': ' vs '.join(players),
                    'status': 'Sample',
                    'game_date': date.today().isoformat(),
                    'players': players,
                    'provider_name': 'sample',
                }
            )
        self._sample_cache = {'feature_df': feature_df, 'raw_df': raw_df, 'latest_rows': latest_rows, 'sample_games': sample_games}
        return self._sample_cache

    def _get_sample_games(self, target_date: date) -> list[dict[str, Any]]:
        self.status_message = f'Sample mode active for {target_date.isoformat()}.'
        return self._load_sample_cache()['sample_games']

    def _get_sample_players_for_game(self, game_id: str) -> list[str]:
        for game in self._load_sample_cache()['sample_games']:
            if str(game['game_id']) == str(game_id):
                return game['players']
        return []

    def _get_sample_player_context(self, game_id: str, player_name: str) -> dict[str, Any]:
        latest_rows = self._load_sample_cache()['latest_rows']
        row = latest_rows.loc[latest_rows['player_name'] == player_name].iloc[0]
        return {
            'player_name': player_name,
            'player_id': None,
            'team': 'SMP',
            'opponent': 'Sample Opponent',
            'game_status': 'Sample',
            'game_date': row['game_date'].strftime('%Y-%m-%d'),
            'current_points': round(float(row.get('first_half_points', 0.0)), 1),
            'current_assists': round(float(row.get('first_half_assists', 0.0)), 1),
            'current_rebounds': round(float(row.get('first_half_rebounds', 0.0)), 1),
            'current_minutes': round(float(row.get('first_half_minutes', 0.0)), 1),
            'current_fga': round(float(row.get('first_half_fga', 0.0)), 1),
            'current_fta': round(float(row.get('first_half_fta', 0.0)), 1),
            'current_turnovers': 0.0,
            'current_score_margin': round(float(row.get('halftime_score_margin', 0.0)), 1),
            'current_period': 2,
            'current_game_clock': 'Halftime',
            'first_half_points': round(float(row.get('first_half_points', 0.0)), 1),
            'first_half_assists': round(float(row.get('first_half_assists', 0.0)), 1),
            'first_half_rebounds': round(float(row.get('first_half_rebounds', 0.0)), 1),
            'first_half_minutes': round(float(row.get('first_half_minutes', 0.0)), 1),
            'first_half_fga': round(float(row.get('first_half_fga', 0.0)), 1),
            'first_half_fta': round(float(row.get('first_half_fta', 0.0)), 1),
            'halftime_score_margin': round(float(row.get('halftime_score_margin', 0.0)), 1),
            'split_quality': row.get('split_quality', 'actual'),
            'context_status': 'sample',
            'provider_summary': {'game_discovery': 'sample', 'live_context': 'sample', 'recent_history': 'sample'},
            'contributing_providers': ['sample'],
            'context_quality': 'high',
            **{column: row.get(column, 0.0) for column in latest_rows.columns if column.startswith(('last_', 'season_', 'recent_', 'vs_')) or column == 'home_flag'},
        }

    def _get_sample_recent_player_history(self, player_name: str, limit: int) -> pd.DataFrame:
        raw_df = self._load_sample_cache()['raw_df']
        player_history = raw_df.loc[raw_df['player_name'] == player_name].sort_values('game_date', ascending=False).copy()
        player_history['second_half_points'] = player_history['full_game_points'] - player_history['first_half_points']
        player_history['second_half_assists'] = player_history['full_game_assists'] - player_history['first_half_assists']
        player_history['second_half_rebounds'] = player_history['full_game_rebounds'] - player_history['first_half_rebounds']
        return player_history.head(limit).reset_index(drop=True)


def _merge_games(nba_games: list[dict[str, Any]], bdl_games: list[dict[str, Any]], target_date: date) -> list[dict[str, Any]]:
    if nba_games:
        by_matchup = {_game_match_key(game): game for game in bdl_games}
        merged = []
        for game in nba_games:
            merged_game = dict(game)
            match = by_matchup.get(_game_match_key(game))
            if match:
                merged_game.setdefault('raw_game', match.get('raw_game'))
                merged_game['home_team_id'] = merged_game.get('home_team_id') or match.get('home_team_id')
                merged_game['visitor_team_id'] = merged_game.get('visitor_team_id') or match.get('visitor_team_id')
            merged.append(merged_game)
        return merged
    return bdl_games


def _filter_games_for_date(games: list[dict[str, Any]], target_date: date) -> list[dict[str, Any]]:
    target_iso = target_date.isoformat()
    filtered: list[dict[str, Any]] = []
    for game in games:
        game_date = str(game.get('game_date') or '')[:10]
        if game_date and game_date != target_iso:
            continue
        filtered.append(game)
    return filtered


def _build_recent_feature_bundle(history_df: pd.DataFrame, selected_game: dict[str, Any], opponent: Any, player_team: Any) -> dict[str, Any]:
    player_team_code = str(player_team or '').upper()
    bundle: dict[str, Any] = {'home_flag': 1.0 if player_team_code and player_team_code == str(selected_game.get('home_team') or '').upper() else 0.0}
    if history_df.empty:
        for stat in STAT_TYPES:
            bundle[f'last_5_avg_{stat}'] = 0.0
            bundle[f'last_10_avg_{stat}'] = 0.0
            bundle[f'season_avg_{stat}'] = 0.0
            bundle[f'last_5_std_{stat}'] = 0.0
            bundle[f'last_5_avg_second_half_{stat}'] = 0.0
            bundle[f'market_line_proxy_{stat}'] = 0.0
            bundle[f'recent_{stat}_trend'] = 0.0
            bundle[f'vs_opponent_last_3_avg_{stat}'] = 0.0
        bundle['last_5_avg_minutes'] = 0.0
        bundle['last_5_minutes_std'] = 0.0
        bundle['projected_minutes'] = 0.0
        bundle['recent_usage_proxy'] = 0.0
        bundle['recent_usage_trend'] = 0.0
        bundle['days_since_last_game'] = 5.0
        bundle['is_back_to_back'] = 0.0
        bundle['high_leverage_phase_flag'] = 0.0
        bundle['vs_opponent_games_count'] = 0.0
        bundle['halftime_pace_proxy'] = 0.0
        return bundle

    history = history_df.copy().sort_values('game_date', ascending=False)
    history['usage_proxy'] = (
        history['full_game_fga'].fillna(0.0)
        + 0.44 * history['full_game_fta'].fillna(0.0)
        + history.get('full_game_turnovers', pd.Series(0.0, index=history.index)).fillna(0.0)
    ) / history['full_game_minutes'].replace(0, pd.NA)
    history['usage_proxy'] = history['usage_proxy'].fillna(0.0)
    bundle['last_5_avg_minutes'] = round(float(history['full_game_minutes'].head(5).mean()), 1)
    bundle['last_5_minutes_std'] = round(float(history['full_game_minutes'].head(5).std(ddof=0) or 0.0), 2)
    bundle['projected_minutes'] = round(float(history['full_game_minutes'].head(6).ewm(span=6, adjust=False).mean().iloc[-1]), 1)
    bundle['recent_usage_proxy'] = round(float(history['usage_proxy'].head(5).mean()), 3)
    usage_diff = history['usage_proxy'].head(6).diff().dropna()
    bundle['recent_usage_trend'] = round(float(usage_diff.mean()) if not usage_diff.empty else 0.0, 4)
    opponent_history = history.loc[history['opponent'] == opponent].head(3) if opponent else pd.DataFrame()
    bundle['vs_opponent_games_count'] = float(len(opponent_history))
    selected_game_date = pd.to_datetime(selected_game.get('game_date')) if selected_game.get('game_date') else None
    last_game_date = pd.to_datetime(history['game_date'].iloc[0]) if not history.empty else None
    if selected_game_date is not None and last_game_date is not None:
        rest_days = max(float((selected_game_date - last_game_date).days), 0.0)
    else:
        rest_days = 5.0
    bundle['days_since_last_game'] = min(rest_days, 7.0)
    bundle['is_back_to_back'] = 1.0 if bundle['days_since_last_game'] <= 1.0 else 0.0
    bundle['high_leverage_phase_flag'] = (
        1.0 if selected_game_date is not None and int(selected_game_date.month) in {4, 5, 6} else 0.0
    )

    for stat in STAT_TYPES:
        full_game_column = f'full_game_{stat}'
        second_half_column = f'second_half_{stat}'
        recent_5 = history[full_game_column].head(5)
        recent_10 = history[full_game_column].head(10)
        season = history[full_game_column]
        trend = recent_5.diff().dropna()
        opponent_avg = opponent_history[full_game_column].mean() if not opponent_history.empty else recent_10.mean()
        actual_second_half_history = history.loc[history['split_quality'].astype(str) == 'actual', second_half_column].head(5) if second_half_column in history.columns else pd.Series(dtype=float)
        bundle[f'last_5_avg_{stat}'] = round(float(recent_5.mean()), 1)
        bundle[f'last_10_avg_{stat}'] = round(float(recent_10.mean()), 1)
        bundle[f'season_avg_{stat}'] = round(float(season.mean()), 1)
        bundle[f'last_5_std_{stat}'] = round(float(recent_5.std(ddof=0) or 0.0), 2)
        bundle[f'last_5_avg_second_half_{stat}'] = round(float(actual_second_half_history.mean()), 1) if not actual_second_half_history.empty else 0.0
        bundle[f'market_line_proxy_{stat}'] = round(
            0.65 * (bundle[f'last_10_avg_{stat}']) + 0.35 * (bundle[f'season_avg_{stat}']),
            2,
        )
        bundle[f'recent_{stat}_trend'] = round(float(trend.mean()) if not trend.empty else 0.0, 2)
        bundle[f'vs_opponent_last_3_avg_{stat}'] = round(float(opponent_avg) if pd.notna(opponent_avg) else 0.0, 1)
    return bundle


def _filter_history_for_selected_game(history_df: pd.DataFrame, selected_game: dict[str, Any]) -> pd.DataFrame:
    if history_df.empty:
        return history_df
    filtered = history_df.copy()
    selected_game_id = str(selected_game.get('game_id') or '')
    selected_game_date = pd.to_datetime(selected_game.get('game_date')) if selected_game.get('game_date') else None
    if selected_game_id and 'game_id' in filtered.columns:
        filtered = filtered.loc[filtered['game_id'].astype(str) != selected_game_id]
    if selected_game_date is not None and 'game_date' in filtered.columns:
        filtered = filtered.loc[pd.to_datetime(filtered['game_date']) < selected_game_date]
    return filtered.sort_values('game_date', ascending=False).reset_index(drop=True)


def _merge_recent_history_frames(primary_history: pd.DataFrame, fallback_history: pd.DataFrame, *, limit: int) -> pd.DataFrame:
    frames = [frame.copy() for frame in [primary_history, fallback_history] if not frame.empty]
    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True, sort=False)
    if 'game_date' in merged.columns:
        merged['game_date'] = pd.to_datetime(merged['game_date'])

    if 'validation_status' in merged.columns:
        merged = merged.loc[merged['validation_status'].fillna('valid').astype(str) == 'valid'].copy()
    if 'full_game_minutes' in merged.columns:
        merged = merged.loc[merged['full_game_minutes'].fillna(0).astype(float) > 0].copy()

    dedupe_columns = [column for column in ['game_id', 'game_date'] if column in merged.columns]
    if dedupe_columns:
        merged = merged.drop_duplicates(subset=dedupe_columns, keep='first')

    if 'game_date' in merged.columns:
        merged = merged.sort_values('game_date', ascending=False)
    return merged.head(limit).reset_index(drop=True)


def _normalize_history_row_from_balldontlie(stat_row: dict[str, Any]) -> dict[str, Any]:
    game = stat_row.get('game', {}) if isinstance(stat_row.get('game'), dict) else {}
    team = stat_row.get('team', {}) if isinstance(stat_row.get('team'), dict) else {}
    home_team = game.get('home_team', {}) if isinstance(game.get('home_team'), dict) else {}
    visitor_team = game.get('visitor_team', {}) if isinstance(game.get('visitor_team'), dict) else {}
    home = team.get('id') == home_team.get('id')
    opponent = visitor_team.get('abbreviation', 'OPP') if home else home_team.get('abbreviation', 'OPP')
    full_game_points = safe_float(stat_row.get('pts'), 0.0) or 0.0
    full_game_assists = safe_float(stat_row.get('ast'), 0.0) or 0.0
    full_game_rebounds = safe_float(stat_row.get('reb'), 0.0) or 0.0
    full_game_minutes = parse_minutes(stat_row.get('min'))
    split_bundle = estimate_first_half_bundle(
        full_game_points=full_game_points,
        full_game_assists=full_game_assists,
        full_game_rebounds=full_game_rebounds,
        minutes=full_game_minutes,
        fga=safe_float(stat_row.get('fga'), 0.0) or 0.0,
        fta=safe_float(stat_row.get('fta'), 0.0) or 0.0,
        final_margin=0.0,
    )
    return {
        'game_id': str(game.get('id') or ''),
        'game_date': str(game.get('date') or '')[:10],
        'opponent': opponent,
        'full_game_minutes': round(full_game_minutes, 1),
        'full_game_fga': round(safe_float(stat_row.get('fga'), 0.0) or 0.0, 1),
        'full_game_fta': round(safe_float(stat_row.get('fta'), 0.0) or 0.0, 1),
        'full_game_turnovers': round(safe_float(stat_row.get('turnover'), 0.0) or 0.0, 1),
        'full_game_points': round(full_game_points, 1),
        'full_game_assists': round(full_game_assists, 1),
        'full_game_rebounds': round(full_game_rebounds, 1),
        'first_half_points': split_bundle['first_half_points'],
        'first_half_assists': split_bundle['first_half_assists'],
        'first_half_rebounds': split_bundle['first_half_rebounds'],
        'second_half_points': round(full_game_points - split_bundle['first_half_points'], 1),
        'second_half_assists': round(full_game_assists - split_bundle['first_half_assists'], 1),
        'second_half_rebounds': round(full_game_rebounds - split_bundle['first_half_rebounds'], 1),
        'source_provider': SECONDARY_PROVIDER_NAME,
        'split_quality': 'estimated',
        'source_quality': 'estimated',
    }


def _find_nba_player_context(box_payload: dict[str, Any], player_name: str) -> dict[str, Any]:
    for player in _iter_nba_api_players(box_payload):
        full_name = _normalize_nba_api_player_name(player)
        if _normalize_player_name_key(full_name) != _normalize_player_name_key(player_name):
            continue
        team_context = _resolve_nba_api_team_context(box_payload, player)
        game = box_payload.get('game', box_payload)
        return {
            'player_id': safe_int(player.get('personId') or player.get('playerId')),
            'player_name': full_name,
            'team_abbreviation': team_context.get('team_abbreviation'),
            'opponent': team_context.get('opponent'),
            'game_status': str(game.get('gameStatusText') or game.get('gameStatus') or ''),
            'points': safe_float(_nba_stat(player, 'points', 'pts'), 0.0) or 0.0,
            'assists': safe_float(_nba_stat(player, 'assists', 'ast'), 0.0) or 0.0,
            'rebounds': safe_float(_nba_stat(player, 'reboundsTotal', 'reb', 'totalRebounds'), 0.0) or 0.0,
            'minutes': parse_minutes(_nba_stat(player, 'minutes', 'min', 'minutesCalculated')),
            'fga': safe_float(_nba_stat(player, 'fieldGoalsAttempted', 'fga'), 0.0) or 0.0,
            'fta': safe_float(_nba_stat(player, 'freeThrowsAttempted', 'fta'), 0.0) or 0.0,
            'turnovers': safe_float(_nba_stat(player, 'turnovers', 'tov'), 0.0) or 0.0,
            'margin': _calculate_nba_margin(box_payload, team_context.get('home')),
            'period': safe_int(game.get('period'), 0) or 0,
            'game_clock': str(game.get('gameClock') or game.get('clock') or ''),
            'status_text': str(game.get('gameStatusText') or game.get('gameStatus') or ''),
            'source_provider': PRIMARY_NBA_PROVIDER_NAME,
        }
    return {}


def _find_balldontlie_player_context(rows: list[dict[str, Any]], player_name: str) -> dict[str, Any]:
    for row in rows:
        if _normalize_player_name_key(_extract_player_name(row)) != _normalize_player_name_key(player_name):
            continue
        game = row.get('game', {}) if isinstance(row.get('game'), dict) else {}
        team = row.get('team', {}) if isinstance(row.get('team'), dict) else {}
        home_team = game.get('home_team', {}) if isinstance(game.get('home_team'), dict) else {}
        visitor_team = game.get('visitor_team', {}) if isinstance(game.get('visitor_team'), dict) else {}
        home = team.get('id') == home_team.get('id')
        opponent = visitor_team.get('abbreviation', 'OPP') if home else home_team.get('abbreviation', 'OPP')
        return {
            'player_id': safe_int((row.get('player') or {}).get('id')),
            'player_name': _extract_player_name(row),
            'team_abbreviation': team.get('abbreviation'),
            'opponent': opponent,
            'game_status': str(game.get('status') or ''),
            'points': safe_float(row.get('pts'), 0.0) or 0.0,
            'assists': safe_float(row.get('ast'), 0.0) or 0.0,
            'rebounds': safe_float(row.get('reb'), 0.0) or 0.0,
            'minutes': parse_minutes(row.get('min')),
            'fga': safe_float(row.get('fga'), 0.0) or 0.0,
            'fta': safe_float(row.get('fta'), 0.0) or 0.0,
            'turnovers': safe_float(row.get('turnover'), 0.0) or 0.0,
            'margin': _calculate_balldontlie_margin(game, home),
            'period': safe_int(game.get('period'), 0) or 0,
            'game_clock': str(game.get('clock') or ''),
            'status_text': str(game.get('status') or ''),
            'source_provider': SECONDARY_PROVIDER_NAME,
        }
    return {}


def _iter_nba_api_players(box_payload: dict[str, Any]) -> list[dict[str, Any]]:
    game = box_payload.get('game', box_payload) if isinstance(box_payload, dict) else {}
    home_players = [dict(player, _team_side='home') for player in (game.get('homeTeam', {}).get('players', []) or [])]
    away_players = [dict(player, _team_side='away') for player in (game.get('awayTeam', {}).get('players', []) or [])]
    return [*home_players, *away_players]


def _normalize_nba_api_player_name(player: dict[str, Any]) -> str:
    first = player.get('firstName') or player.get('first_name') or ''
    last = player.get('familyName') or player.get('lastName') or player.get('last_name') or ''
    full = f'{first} {last}'.strip()
    return full or str(player.get('name') or '').strip()


def _resolve_nba_api_team_context(box_payload: dict[str, Any], player: dict[str, Any]) -> dict[str, Any]:
    game = box_payload.get('game', box_payload)
    home_team = game.get('homeTeam', {}) or {}
    away_team = game.get('awayTeam', {}) or {}
    home_code = str(home_team.get('teamTricode') or '').upper()
    away_code = str(away_team.get('teamTricode') or '').upper()
    team_side = str(player.get('_team_side') or '').lower()
    home = team_side == 'home'
    return {
        'team_abbreviation': home_code if home else away_code,
        'opponent': away_code if home else home_code,
        'home': home,
    }


def _nba_stat(player: dict[str, Any], *keys: str) -> Any:
    candidates = [
        player,
        player.get('statistics', {}) if isinstance(player.get('statistics'), dict) else {},
        player.get('stats', {}) if isinstance(player.get('stats'), dict) else {},
    ]
    for key in keys:
        for candidate in candidates:
            if key in candidate and candidate.get(key) not in (None, ''):
                return candidate.get(key)
    return None


def _calculate_nba_margin(box_payload: dict[str, Any], home: bool) -> float:
    game = box_payload.get('game', box_payload)
    home_team = game.get('homeTeam', {}) or {}
    away_team = game.get('awayTeam', {}) or {}
    home_score = safe_float(home_team.get('score') or home_team.get('points'), 0.0) or 0.0
    away_score = safe_float(away_team.get('score') or away_team.get('points'), 0.0) or 0.0
    return home_score - away_score if home else away_score - home_score


def _calculate_balldontlie_margin(game: dict[str, Any], home: bool) -> float:
    home_score = safe_float(game.get('home_team_score'), 0.0) or 0.0
    away_score = safe_float(game.get('visitor_team_score'), 0.0) or 0.0
    return home_score - away_score if home else away_score - home_score


def _extract_player_name(row: dict[str, Any]) -> str:
    player = row.get('player', {}) if isinstance(row.get('player'), dict) else {}
    return f"{player.get('first_name', '')} {player.get('last_name', '')}".strip()


def _normalize_player_name_key(value: Any) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(value or '').strip().lower())


def _game_match_key(game: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(game.get('visitor_team') or game.get('visitor_team_name') or '').lower(),
        str(game.get('home_team') or game.get('home_team_name') or '').lower(),
        str(game.get('game_date') or '')[:10],
    )


def _extract_nba_game_date(game_row: dict[str, Any]) -> str | None:
    for key in ['gameEt', 'gameDate', 'gameDateEst', 'gameDateTimeEst', 'gameTimeUTC']:
        value = game_row.get(key)
        if not value:
            continue
        text = str(value).strip()
        match = re.search(r'(\d{4}-\d{2}-\d{2})', text)
        if match:
            return match.group(1)
        try:
            return datetime.fromisoformat(text.replace('Z', '+00:00')).date().isoformat()
        except ValueError:
            continue
    return None


def _full_team_name(team_row: dict[str, Any]) -> str:
    city = str(team_row.get('teamCity') or team_row.get('city') or '').strip()
    name = str(team_row.get('teamName') or team_row.get('name') or '').strip()
    full_name = f'{city} {name}'.strip()
    return full_name or str(team_row.get('teamTricode') or '').strip()
