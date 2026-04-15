"""Provider-aware odds service with capability checks and multi-book aggregation."""

from __future__ import annotations

import os
from statistics import median
from typing import Any

import requests

from src.config import (
    BOOKMAKER_DEFAULTS,
    DEFAULT_ODDS_PROVIDER,
    ODDS_API_BASE_URL,
    ODDS_API_KEY_ENV,
    ODDS_PROVIDER_NAME,
    ODDS_REGIONS_DEFAULT,
    PROVIDER_CAPABILITIES,
)
from src.targets import get_target_spec, make_prediction_target
from src.utils import log, safe_float


FULL_GAME_MARKET_MAP = {
    'points': 'player_points',
    'assists': 'player_assists',
    'rebounds': 'player_rebounds',
}
SECOND_HALF_MARKET_MAP = {
    'points': ['player_points_2nd_half', 'player_points_q3_q4'],
    'assists': ['player_assists_2nd_half', 'player_assists_q3_q4'],
    'rebounds': ['player_rebounds_2nd_half', 'player_rebounds_q3_q4'],
}


def resolve_markets(prediction_target: str, stat_type: str | None = None, market_scope_preference: str | None = None) -> dict[str, Any]:
    spec = get_target_spec(prediction_target)
    resolved_stat = stat_type or spec.stat_type
    resolved_scope = market_scope_preference or spec.target_scope
    if resolved_scope == 'full_game':
        candidates = [FULL_GAME_MARKET_MAP[resolved_stat]]
    else:
        candidates = SECOND_HALF_MARKET_MAP[resolved_stat]
    return {
        'prediction_target': prediction_target,
        'stat_type': resolved_stat,
        'market_scope': resolved_scope,
        'candidate_markets': candidates,
    }


class BaseOddsProvider:
    provider_name = 'base'

    def get_supported_markets(self) -> dict[str, bool]:
        return PROVIDER_CAPABILITIES.get(self.provider_name, {})

    def get_player_props(self, **_: Any) -> dict[str, Any]:
        raise NotImplementedError


class TheOddsApiProvider(BaseOddsProvider):
    provider_name = ODDS_PROVIDER_NAME

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv(ODDS_API_KEY_ENV)
        self.session = requests.Session()
        self._cache: dict[tuple[str, tuple[tuple[str, str], ...]], Any] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _request(self, path: str, params: dict[str, Any]) -> Any:
        if not self.enabled:
            raise ValueError(f'{ODDS_API_KEY_ENV} is not set.')
        cache_key = (path, tuple(sorted((str(k), str(v)) for k, v in params.items())))
        if cache_key in self._cache:
            return self._cache[cache_key]
        response = self.session.get(
            f'{ODDS_API_BASE_URL}{path}',
            params={**params, 'apiKey': self.api_key},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        self._cache[cache_key] = payload
        return payload

    def get_player_props(
        self,
        *,
        game: dict[str, Any],
        player_name: str,
        prediction_target: str,
        bookmakers: str | None = None,
        regions: str | None = None,
    ) -> dict[str, Any]:
        supported_markets = self.get_supported_markets()
        market_config = resolve_markets(prediction_target)
        if not supported_markets.get(prediction_target, False):
            return _unsupported_payload(
                prediction_target=prediction_target,
                provider_name=self.provider_name,
                candidate_markets=market_config['candidate_markets'],
                unsupported_reason='Provider does not offer NBA 2H player props' if market_config['market_scope'] == 'second_half' else 'Provider does not offer this market',
            )

        if not self.enabled:
            payload = _empty_payload(prediction_target=prediction_target, provider_name=self.provider_name, candidate_markets=market_config['candidate_markets'])
            payload['unsupported_reason'] = f'{ODDS_API_KEY_ENV} is not set.'
            return payload

        event = self._find_event_for_game(game)
        if not event:
            return _empty_payload(prediction_target=prediction_target, provider_name=self.provider_name, candidate_markets=market_config['candidate_markets'])

        params: dict[str, Any] = {
            'markets': ','.join(market_config['candidate_markets']),
            'oddsFormat': 'american',
        }
        if bookmakers:
            params['bookmakers'] = bookmakers
        else:
            params['regions'] = regions or ODDS_REGIONS_DEFAULT

        payload = self._request(f"/sports/basketball_nba/events/{event['id']}/odds", params)
        return _extract_player_prop(
            payload=payload,
            player_name=player_name,
            prediction_target=prediction_target,
            provider_name=self.provider_name,
            event_id=str(event['id']),
            game_id=str(game.get('game_id') or ''),
            candidate_markets=market_config['candidate_markets'],
        )

    def _find_event_for_game(self, game: dict[str, Any]) -> dict[str, Any] | None:
        events = self._request('/sports/basketball_nba/events', {})
        home_candidates = {
            str(game.get('home_team_name') or '').lower(),
            str(game.get('home_team') or '').lower(),
        }
        away_candidates = {
            str(game.get('visitor_team_name') or '').lower(),
            str(game.get('visitor_team') or '').lower(),
        }
        for event in events:
            home_team = str(event.get('home_team') or '').lower()
            away_team = str(event.get('away_team') or '').lower()
            if home_team in home_candidates and away_team in away_candidates:
                return event
        return None


class BallDontLieOddsProvider(BaseOddsProvider):
    provider_name = 'balldontlie'

    def get_player_props(self, **kwargs: Any) -> dict[str, Any]:
        prediction_target = str(kwargs.get('prediction_target') or '')
        market_config = resolve_markets(prediction_target)
        return _unsupported_payload(
            prediction_target=prediction_target,
            provider_name=self.provider_name,
            candidate_markets=market_config['candidate_markets'],
            unsupported_reason='BallDontLie odds integration is scaffolded but not implemented yet.',
        )


class OddsService:
    """Small abstraction layer so providers can be swapped later."""

    def __init__(self, provider_name: str = DEFAULT_ODDS_PROVIDER, api_key: str | None = None) -> None:
        self.provider_name = provider_name
        self.status_message = ''
        if provider_name == ODDS_PROVIDER_NAME:
            self.provider: BaseOddsProvider = TheOddsApiProvider(api_key=api_key)
        else:
            self.provider = BallDontLieOddsProvider()

    def get_supported_markets(self) -> dict[str, bool]:
        return self.provider.get_supported_markets()

    def get_player_props(
        self,
        game: dict[str, Any],
        player_name: str,
        *,
        prediction_target: str,
        bookmakers: str | None = BOOKMAKER_DEFAULTS,
        regions: str | None = None,
    ) -> dict[str, Any]:
        log(
            'odds lookup requested | '
            f'provider={self.provider_name} | player={player_name} | target={prediction_target} | '
            f'bookmakers={bookmakers or "default"} | regions={regions or "default"}'
        )
        payload = self.provider.get_player_props(
            game=game,
            player_name=player_name,
            prediction_target=prediction_target,
            bookmakers=bookmakers,
            regions=regions,
        )
        if payload.get('market_supported') is False:
            self.status_message = payload.get('unsupported_reason') or 'Market unsupported.'
        elif payload.get('odds_found'):
            self.status_message = 'Odds found.'
        else:
            self.status_message = 'No compatible player prop line found.'
        return payload


def _extract_player_prop(
    *,
    payload: dict[str, Any],
    player_name: str,
    prediction_target: str,
    provider_name: str,
    event_id: str,
    game_id: str,
    candidate_markets: list[str],
) -> dict[str, Any]:
    normalized_name = player_name.strip().lower()
    rows: list[dict[str, Any]] = []

    for bookmaker in payload.get('bookmakers', []):
        bookmaker_name = bookmaker.get('title')
        for market_row in bookmaker.get('markets', []):
            market_key = market_row.get('key')
            if market_key not in candidate_markets:
                continue
            outcomes = market_row.get('outcomes', [])
            matching = [row for row in outcomes if str(row.get('description') or '').strip().lower() == normalized_name]
            if not matching:
                continue
            over = next((row for row in matching if str(row.get('name') or '').lower() == 'over'), None)
            under = next((row for row in matching if str(row.get('name') or '').lower() == 'under'), None)
            line = safe_float((over or under or {}).get('point'))
            rows.append(
                {
                    'sportsbook': bookmaker_name,
                    'bookmaker': bookmaker_name,
                    'market': market_key,
                    'line': line,
                    'over_price': (over or {}).get('price'),
                    'under_price': (under or {}).get('price'),
                    'last_update': bookmaker.get('last_update') or market_row.get('last_update') or payload.get('last_update'),
                }
            )

    if not rows:
        return _empty_payload(prediction_target=prediction_target, provider_name=provider_name, candidate_markets=candidate_markets, event_id=event_id, game_id=game_id)

    best_over = _best_price(rows, 'over_price')
    best_under = _best_price(rows, 'under_price')
    valid_lines = [row['line'] for row in rows if row['line'] is not None]
    consensus_line = float(median(valid_lines)) if valid_lines else None
    preferred_row = min(
        [row for row in rows if row['line'] is not None],
        key=lambda row: abs((row['line'] or 0.0) - (consensus_line or 0.0)),
        default=rows[0],
    )
    return {
        'odds_found': True,
        'market_supported': True,
        'unsupported_reason': None,
        'provider_name': provider_name,
        'prediction_target': prediction_target,
        'market': preferred_row.get('market'),
        'candidate_markets': candidate_markets,
        'sportsbook': preferred_row.get('sportsbook'),
        'line': preferred_row.get('line'),
        'odds_line': preferred_row.get('line'),
        'over_price': preferred_row.get('over_price'),
        'under_price': preferred_row.get('under_price'),
        'best_over_price': best_over,
        'best_under_price': best_under,
        'consensus_line': consensus_line,
        'line_count': len(valid_lines),
        'available_sportsbooks': sorted({row['sportsbook'] for row in rows if row.get('sportsbook')}),
        'market_comparison': rows,
        'event_id': event_id,
        'game_id': game_id,
    }


def _best_price(rows: list[dict[str, Any]], column: str) -> int | None:
    prices = [price for price in [row.get(column) for row in rows] if isinstance(price, (int, float))]
    return max(prices) if prices else None


def _unsupported_payload(
    *,
    prediction_target: str,
    provider_name: str,
    candidate_markets: list[str],
    unsupported_reason: str,
) -> dict[str, Any]:
    payload = _empty_payload(prediction_target=prediction_target, provider_name=provider_name, candidate_markets=candidate_markets)
    payload['market_supported'] = False
    payload['unsupported_reason'] = unsupported_reason
    return payload


def _empty_payload(
    *,
    prediction_target: str,
    provider_name: str,
    candidate_markets: list[str],
    event_id: str | None = None,
    game_id: str | None = None,
) -> dict[str, Any]:
    return {
        'odds_found': False,
        'market_supported': True,
        'unsupported_reason': None,
        'provider_name': provider_name,
        'prediction_target': prediction_target,
        'market': candidate_markets[0] if candidate_markets else None,
        'candidate_markets': candidate_markets,
        'sportsbook': None,
        'line': None,
        'odds_line': None,
        'over_price': None,
        'under_price': None,
        'best_over_price': None,
        'best_under_price': None,
        'consensus_line': None,
        'line_count': 0,
        'available_sportsbooks': [],
        'market_comparison': [],
        'event_id': event_id,
        'game_id': game_id,
    }
