"""Streamlit UI for target-aware NBA stat predictions and odds comparison."""

from __future__ import annotations

import os
import sys
from datetime import date
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BALLDONTLIE_API_KEY_ENV,
    BOOKMAKER_DEFAULTS,
    DEFAULT_DATA_MODE,
    ODDS_API_KEY_ENV,
    PROVIDER_CAPABILITIES,
)
from src.data_service import NBADataService
from src.odds_service import OddsService
from src.predict import (
    MODEL_FAMILIES,
    generate_explanation,
    get_model_driver_rows,
    get_tree_feature_contributions,
    load_model_metadata,
    predict_target,
    resolve_best_model_type,
)
from src.targets import STAT_TYPES, TARGET_SCOPES, format_prediction_target, make_prediction_target
from src.utils import log, safe_float


st.set_page_config(page_title='Game State Prediction', page_icon=':basketball:', layout='wide')

PREDICTION_LOG_PATH = PROJECT_ROOT / 'outputs' / 'prediction_log.csv'

st.markdown(
    """
    <style>
    :root {
        --page-bg: #f3f4f6;
        --panel-bg: #ffffff;
        --panel-border: #d6dbe4;
        --text-primary: #0f172a;
        --text-secondary: #334155;
        --text-muted: #475569;
    }
    .stApp {
        background: var(--page-bg);
        color: var(--text-primary);
    }
    .block-container {
        max-width: 1360px;
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }
    .hero-card, .panel-card {
        background: var(--panel-bg);
        border: 1px solid var(--panel-border);
        border-radius: 22px;
        padding: 20px 22px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
    }
    .hero-topline {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-secondary);
        margin-bottom: 0.55rem;
        font-weight: 700;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: var(--text-primary);
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        color: var(--text-secondary);
        font-size: 0.96rem;
        margin-bottom: 0.6rem;
    }
    .status-badge {
        display: inline-block;
        color: white;
        font-size: 0.76rem;
        font-weight: 800;
        border-radius: 999px;
        padding: 6px 10px;
        margin-right: 8px;
        margin-top: 4px;
    }
    button[data-baseweb="tab"] {
        color: var(--text-secondary) !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #ef4444 !important;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] div {
        color: var(--text-primary) !important;
    }
    div[data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
    }
    div[data-testid="stMetricDelta"] {
        color: var(--text-secondary) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_scope(scope: str) -> str:
    return 'Second Half' if scope == 'second_half' else 'Full Game'


def _make_arrow_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    safe_df = df.copy()
    for column in safe_df.columns:
        if safe_df[column].dtype == 'object':
            safe_df[column] = safe_df[column].astype(str)
    return safe_df


def _display_context_badge(context: dict[str, object], prediction_target: str) -> str:
    status = str(context.get('context_status') or 'unknown').strip().lower()
    if prediction_target.startswith('full_game_') and status == 'insufficient_real_data':
        return 'pregame_context'
    return status or 'unknown'


def _append_prediction_log_row(
    *,
    prediction_target: str,
    selected_model: str,
    selected_game_id: str,
    selected_game: dict[str, object],
    selected_player: str,
    prediction_payload: dict[str, object],
    prediction: dict[str, object],
    odds_payload: dict[str, object],
) -> None:
    row = {
        'logged_at_utc': datetime.now(timezone.utc).isoformat(),
        'game_id': str(selected_game_id),
        'game_date': str(selected_game.get('game_date') or ''),
        'player_name': str(selected_player),
        'prediction_target': str(prediction_target),
        'model_type_selected': str(selected_model),
        'model_type_effective': str(prediction.get('model_type') or selected_model),
        'projected_value': safe_float(prediction.get('projected_value')),
        'line': safe_float(prediction.get('line')),
        'edge': safe_float(prediction.get('edge')),
        'lean': str(prediction.get('lean') or ''),
        'confidence': str(prediction.get('confidence') or ''),
        'provider_name': str(odds_payload.get('provider_name') or ''),
        'event_id': str(odds_payload.get('event_id') or ''),
        'market': str(odds_payload.get('market') or ''),
        'sportsbook': str(odds_payload.get('sportsbook') or ''),
        'best_over_price': safe_float(odds_payload.get('best_over_price')),
        'best_under_price': safe_float(odds_payload.get('best_under_price')),
        'consensus_line': safe_float(odds_payload.get('consensus_line')),
        'line_count': safe_float(odds_payload.get('line_count'), 0.0),
        'current_points': safe_float(prediction_payload.get('current_points')),
        'current_assists': safe_float(prediction_payload.get('current_assists')),
        'current_rebounds': safe_float(prediction_payload.get('current_rebounds')),
        'current_minutes': safe_float(prediction_payload.get('current_minutes')),
        'split_quality': str(prediction_payload.get('split_quality') or ''),
        'context_status': str(prediction_payload.get('context_status') or ''),
    }
    log_df = pd.DataFrame([row])
    if PREDICTION_LOG_PATH.exists():
        existing = pd.read_csv(PREDICTION_LOG_PATH)
        log_df = pd.concat([existing, log_df], ignore_index=True)
    log_df.to_csv(PREDICTION_LOG_PATH, index=False)


def _build_prediction_payload(context: dict[str, object], prediction_target: str) -> dict[str, object]:
    payload = context.copy()
    stat = prediction_target.rsplit('_', 1)[-1]
    defaults = {
        f'first_half_{stat}': 0.0,
        'first_half_fga': 0.0,
        'first_half_fta': 0.0,
        'halftime_pace_proxy': 0.0,
        'halftime_score_margin': 0.0,
        'projected_minutes': 0.0,
        'days_since_last_game': 5.0,
        'is_back_to_back': 0.0,
        'high_leverage_phase_flag': 0.0,
        f'last_5_avg_{stat}': 0.0,
        f'last_10_avg_{stat}': 0.0,
        f'season_avg_{stat}': 0.0,
        f'last_5_std_{stat}': 0.0,
        f'last_5_avg_second_half_{stat}': 0.0,
        f'market_line_proxy_{stat}': 0.0,
        'last_5_avg_minutes': 0.0,
        'last_5_minutes_std': 0.0,
        'recent_usage_proxy': 0.0,
        'recent_usage_trend': 0.0,
        'home_flag': 0.0,
        f'vs_opponent_last_3_avg_{stat}': 0.0,
        'vs_opponent_games_count': 0.0,
        f'recent_{stat}_trend': 0.0,
    }
    if prediction_target.startswith('second_half_') and str(context.get('split_quality') or '') != 'actual':
        raise ValueError(context.get('insufficient_reason') or 'Insufficient real data: real halftime context is unavailable.')
    for key, default in defaults.items():
        payload[key] = safe_float(payload.get(key), default) or default
    if payload.get('halftime_pace_proxy', 0.0) == 0.0:
        payload['halftime_pace_proxy'] = (safe_float(payload.get('first_half_fga'), 0.0) or 0.0) + 0.44 * (
            safe_float(payload.get('first_half_fta'), 0.0) or 0.0
        )
    return payload


st.title('Game State Prediction')
st.caption('Target-aware NBA stat projection dashboard with multi-book odds comparison and provider capability checks.')

with st.sidebar:
    st.header('Controls')
    data_mode = st.selectbox('Data Mode', options=['api', 'sample'], index=0 if DEFAULT_DATA_MODE == 'api' else 1)
    selected_date = st.date_input('Game Date', value=date.today())
    stat_type = st.selectbox('Stat Type', options=list(STAT_TYPES), format_func=lambda value: value.title())
    target_scope = st.selectbox('Target Scope', options=list(TARGET_SCOPES), format_func=_format_scope)
    prediction_target = make_prediction_target(target_scope, stat_type)
    selected_model = st.selectbox('Model', options=list(MODEL_FAMILIES), index=0)
    bookmakers = st.text_input('Sportsbooks', value=BOOKMAKER_DEFAULTS)

service = NBADataService(mode=data_mode)
odds_service = OddsService()

available_games = service.get_games_for_date(selected_date)
if not available_games:
    st.warning('No games found for the selected date.')
    st.stop()

game_ids = [str(game['game_id']) for game in available_games]
selected_game_id = st.sidebar.selectbox('Game', options=game_ids, format_func=lambda game_id: next(game['display_label'] for game in available_games if str(game['game_id']) == str(game_id)))
selected_game = next(game for game in available_games if str(game['game_id']) == str(selected_game_id))
players = service.get_players_for_game(selected_game_id, selected_game=selected_game)
if not players:
    st.warning(service.status_message or 'No players available for the selected game.')
    st.stop()

selected_player = st.sidebar.selectbox('Player', options=players)
player_bundle = service.get_player_bundle(selected_game_id, selected_player)
context = player_bundle['player_context']
recent_games_df = player_bundle['recent_games_df']
chart_df = player_bundle.get('chart_df', pd.DataFrame())

prediction_payload = _build_prediction_payload(context, prediction_target)
odds_payload = odds_service.get_player_props(
    selected_game,
    selected_player,
    prediction_target=prediction_target,
    bookmakers=bookmakers or None,
)

line_is_usable = bool(odds_payload.get('odds_found')) and bool(odds_payload.get('market_supported')) and odds_payload.get('line') is not None
prediction_payload['line'] = odds_payload.get('consensus_line') if line_is_usable and odds_payload.get('consensus_line') is not None else odds_payload.get('line')
    stat = prediction_target.rsplit('_', 1)[-1]
    if prediction_payload.get('line') is not None:
        prediction_payload[f'market_line_proxy_{stat}'] = safe_float(prediction_payload.get('line'), 0.0) or 0.0

try:
    prediction = predict_target(prediction_payload, prediction_target=prediction_target, model_type=selected_model)
except FileNotFoundError as exc:
    st.error(f'Model artifact missing for {format_prediction_target(prediction_target)} / {selected_model}: {exc}')
    st.stop()
except Exception as exc:
    st.error(f'Prediction failed: {exc}')
    st.stop()

if prediction.get('line') is not None:
    _append_prediction_log_row(
        prediction_target=prediction_target,
        selected_model=selected_model,
        selected_game_id=str(selected_game_id),
        selected_game=selected_game,
        selected_player=selected_player,
        prediction_payload=prediction_payload,
        prediction=prediction,
        odds_payload=odds_payload,
    )

effective_model_for_metadata = (
    resolve_best_model_type(prediction_target)
    if selected_model == 'auto'
    else (selected_model if selected_model != 'combined_ensemble' else 'xgboost')
)
model_metadata = load_model_metadata(prediction_target=prediction_target, model_type=effective_model_for_metadata)
explanation = generate_explanation(prediction_payload, prediction, prediction_target=prediction_target)
driver_rows = get_model_driver_rows(prediction_payload, prediction_target)
feature_contributions = get_tree_feature_contributions(prediction_payload, prediction_target=prediction_target, model_type=selected_model)

market_badge = 'SUPPORTED' if odds_payload.get('market_supported') else 'UNSUPPORTED'
market_color = '#0f766e' if odds_payload.get('market_supported') else '#b91c1c'

st.markdown(
    f"""
    <div class='hero-card'>
      <div class='hero-topline'>Selected Player</div>
      <div class='hero-title'>{selected_player}</div>
      <div class='hero-subtitle'>{selected_game.get('matchup', 'Unknown matchup')} | {format_prediction_target(prediction_target)}</div>
      <span class='status-badge' style='background:#1d4ed8;'>{_display_context_badge(context, prediction_target).upper()}</span>
      <span class='status-badge' style='background:{market_color};'>ODDS {market_badge}</span>
      <span class='status-badge' style='background:#7c3aed;'>MODEL {selected_model.upper()}</span>
      <div class='hero-subtitle' style='margin-top:12px;'>{player_bundle.get('source_note') or service.status_message}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_cols = st.columns(4)
metric_cols[0].metric('Projection', f"{prediction['projected_value']:.2f}")
metric_cols[1].metric('Lean', prediction.get('lean', 'PASS'))
metric_cols[2].metric('Confidence', prediction.get('confidence', 'LOW'))
metric_cols[3].metric('Edge', f"{prediction['edge']:.2f}" if prediction.get('edge') is not None else 'N/A')

if target_scope == 'second_half' and not PROVIDER_CAPABILITIES['the_odds_api'].get(prediction_target, False):
    st.warning('Full-game player props are not compatible with second-half predictions and are not used for edge calculations.')

tabs = st.tabs(['Current Context', 'Odds & Props', 'Recent Games', 'Model'])

with tabs[0]:
    st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
    context_rows = [
        ('Prediction Target', format_prediction_target(prediction_target)),
        ('Game Status', context.get('game_status')),
        ('Team', context.get('team')),
        ('Opponent', context.get('opponent')),
        ('Current Points', context.get('current_points')),
        ('Current Assists', context.get('current_assists')),
        ('Current Rebounds', context.get('current_rebounds')),
        ('Current Minutes', context.get('current_minutes')),
        ('First Half Points', context.get('first_half_points')),
        ('First Half Assists', context.get('first_half_assists')),
        ('First Half Rebounds', context.get('first_half_rebounds')),
        ('Split Quality', context.get('split_quality')),
        ('Context Quality', context.get('context_quality')),
    ]
    st.dataframe(_make_arrow_safe_df(pd.DataFrame(context_rows, columns=['Field', 'Value'])), hide_index=True, width='stretch')
    st.write(explanation)
    st.markdown('</div>', unsafe_allow_html=True)

with tabs[1]:
    st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
    if odds_payload.get('market_supported') is False:
        st.error(odds_payload.get('unsupported_reason') or 'This provider does not support the selected market.')
    elif odds_payload.get('odds_found'):
        summary_rows = [
            ('Consensus Line', odds_payload.get('consensus_line')),
            ('Best Over Price', odds_payload.get('best_over_price')),
            ('Best Under Price', odds_payload.get('best_under_price')),
            ('Line Count', odds_payload.get('line_count')),
            ('Sportsbooks', ', '.join(odds_payload.get('available_sportsbooks', []))),
        ]
        st.dataframe(_make_arrow_safe_df(pd.DataFrame(summary_rows, columns=['Item', 'Value'])), hide_index=True, width='stretch')
        st.dataframe(_make_arrow_safe_df(pd.DataFrame(odds_payload.get('market_comparison', []))), hide_index=True, width='stretch')
    else:
        st.info('Market supported, but no compatible line was found for this player.')
    st.markdown('</div>', unsafe_allow_html=True)

with tabs[2]:
    st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
    if not chart_df.empty and 'game_date' in chart_df.columns:
        chart_frame = chart_df.copy()
        chart_frame['game_date'] = pd.to_datetime(chart_frame['game_date'])
        chart_frame = chart_frame.sort_values('game_date').set_index('game_date')
        st.subheader('Trend Chart')
        st.line_chart(chart_frame, height=260)
    if recent_games_df.empty:
        st.info('No recent game history available.')
    else:
        st.subheader('Recent Games')
        stat_columns = [
            'game_date',
            'opponent',
            'full_game_points',
            'full_game_assists',
            'full_game_rebounds',
            'second_half_points',
            'second_half_assists',
            'second_half_rebounds',
            'full_game_minutes',
            'split_quality',
        ]
        display_df = recent_games_df[[column for column in stat_columns if column in recent_games_df.columns]].copy()
        st.dataframe(_make_arrow_safe_df(display_df), hide_index=True, width='stretch')
    st.markdown('</div>', unsafe_allow_html=True)

with tabs[3]:
    st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
    st.subheader('Model Explanation')
    st.write(explanation)
    model_rows = [
        ('Training Rows', model_metadata.get('row_count')),
        ('Training Players', model_metadata.get('unique_player_count')),
        ('Source Providers', model_metadata.get('source_provider_counts')),
        ('Split Quality', model_metadata.get('split_quality_counts')),
        ('Decision MAE Ref', prediction.get('model_mae_reference')),
        ('Decision Pass Band', prediction.get('decision_pass_band')),
        ('Decision Medium Band', prediction.get('decision_medium_band')),
    ]
    st.dataframe(_make_arrow_safe_df(pd.DataFrame(model_rows, columns=['Item', 'Value'])), hide_index=True, width='stretch')
    st.subheader('Prediction Drivers')
    st.dataframe(_make_arrow_safe_df(pd.DataFrame(driver_rows)), hide_index=True, width='stretch')
    st.subheader('Feature Contributions')
    if feature_contributions.get('available'):
        st.caption(f"Base value: {feature_contributions.get('base_value')}")
        st.dataframe(_make_arrow_safe_df(pd.DataFrame(feature_contributions.get('rows', []))), hide_index=True, width='stretch')
    else:
        st.info(feature_contributions.get('reason') or 'Feature contributions unavailable.')
    st.markdown('</div>', unsafe_allow_html=True)
