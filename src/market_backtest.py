"""Backtest betting edge, CLV, and ROI from logged app predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / 'outputs' / 'prediction_log.csv'
RAW_REAL_PATH = PROJECT_ROOT / 'data' / 'raw' / 'real_raw_games.csv'
SUMMARY_PATH = PROJECT_ROOT / 'outputs' / 'market_backtest_summary.csv'
DETAIL_PATH = PROJECT_ROOT / 'outputs' / 'market_backtest_details.csv'


def american_profit(odds: float, stake: float = 1.0) -> float:
    if odds > 0:
        return stake * (odds / 100.0)
    return stake * (100.0 / abs(odds))


def load_actual_outcomes() -> pd.DataFrame:
    raw = pd.read_csv(RAW_REAL_PATH)
    raw['actual_full_game_points'] = raw['full_game_points']
    raw['actual_full_game_assists'] = raw['full_game_assists']
    raw['actual_full_game_rebounds'] = raw['full_game_rebounds']
    raw['actual_second_half_points'] = raw['full_game_points'] - raw['first_half_points']
    raw['actual_second_half_assists'] = raw['full_game_assists'] - raw['first_half_assists']
    raw['actual_second_half_rebounds'] = raw['full_game_rebounds'] - raw['first_half_rebounds']
    cols = [
        'game_id',
        'player_name',
        'actual_full_game_points',
        'actual_full_game_assists',
        'actual_full_game_rebounds',
        'actual_second_half_points',
        'actual_second_half_assists',
        'actual_second_half_rebounds',
    ]
    return raw[cols].drop_duplicates(subset=['game_id', 'player_name'])


def resolve_actual_stat(row: pd.Series) -> float | None:
    mapping = {
        'full_game_points': 'actual_full_game_points',
        'full_game_assists': 'actual_full_game_assists',
        'full_game_rebounds': 'actual_full_game_rebounds',
        'second_half_points': 'actual_second_half_points',
        'second_half_assists': 'actual_second_half_assists',
        'second_half_rebounds': 'actual_second_half_rebounds',
    }
    col = mapping.get(str(row['prediction_target']))
    if not col:
        return None
    value = row.get(col)
    return float(value) if pd.notna(value) else None


def run_backtest(min_edge: float = 0.75, default_odds: float = -110.0) -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame()
    logs = pd.read_csv(LOG_PATH)
    if logs.empty:
        return pd.DataFrame()

    logs['logged_at_utc'] = pd.to_datetime(logs['logged_at_utc'], errors='coerce', utc=True)
    logs = logs.dropna(subset=['logged_at_utc', 'line', 'edge'])
    logs['event_key'] = (
        logs['game_id'].astype(str)
        + '::'
        + logs['player_name'].astype(str).str.lower()
        + '::'
        + logs['prediction_target'].astype(str)
    )
    logs = logs.sort_values('logged_at_utc')

    opens = logs.groupby('event_key', as_index=False).first()
    closes = logs.groupby('event_key', as_index=False).last()[['event_key', 'line']].rename(columns={'line': 'closing_line'})
    bets = opens.merge(closes, on='event_key', how='left')
    bets = bets.loc[bets['edge'].abs() >= min_edge].copy()
    bets['side'] = np.where(bets['edge'] >= 0, 'OVER', 'UNDER')

    bets['odds'] = np.where(
        bets['side'] == 'OVER',
        pd.to_numeric(bets.get('best_over_price'), errors='coerce'),
        pd.to_numeric(bets.get('best_under_price'), errors='coerce'),
    )
    bets['odds'] = bets['odds'].fillna(default_odds)
    bets['entry_line'] = pd.to_numeric(bets['line'], errors='coerce')
    bets['closing_line'] = pd.to_numeric(bets['closing_line'], errors='coerce')

    outcomes = load_actual_outcomes()
    bets = bets.merge(outcomes, on=['game_id', 'player_name'], how='left')
    bets['actual'] = bets.apply(resolve_actual_stat, axis=1)
    bets = bets.dropna(subset=['actual', 'entry_line'])

    bets['win'] = np.where(
        ((bets['side'] == 'OVER') & (bets['actual'] > bets['entry_line']))
        | ((bets['side'] == 'UNDER') & (bets['actual'] < bets['entry_line'])),
        1,
        0,
    )
    bets['push'] = np.where(np.isclose(bets['actual'], bets['entry_line']), 1, 0)
    bets['stake'] = 1.0
    bets['profit_if_win'] = bets['odds'].apply(lambda o: american_profit(float(o), 1.0))
    bets['pnl'] = np.where(bets['push'] == 1, 0.0, np.where(bets['win'] == 1, bets['profit_if_win'], -1.0))
    bets['clv'] = np.where(
        bets['side'] == 'OVER',
        bets['closing_line'] - bets['entry_line'],
        bets['entry_line'] - bets['closing_line'],
    )
    return bets


def build_summary(bets: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        bets.groupby('prediction_target')
        .agg(
            bets=('prediction_target', 'size'),
            hit_rate=('win', 'mean'),
            push_rate=('push', 'mean'),
            avg_edge=('edge', 'mean'),
            avg_clv=('clv', 'mean'),
            roi=('pnl', 'mean'),
            total_units=('pnl', 'sum'),
        )
        .reset_index()
        .sort_values('roi', ascending=False)
    )
    overall = pd.DataFrame(
        [
            {
                'prediction_target': 'OVERALL',
                'bets': len(bets),
                'hit_rate': float(bets['win'].mean()) if len(bets) else 0.0,
                'push_rate': float(bets['push'].mean()) if len(bets) else 0.0,
                'avg_edge': float(bets['edge'].mean()) if len(bets) else 0.0,
                'avg_clv': float(bets['clv'].mean()) if len(bets) else 0.0,
                'roi': float(bets['pnl'].mean()) if len(bets) else 0.0,
                'total_units': float(bets['pnl'].sum()) if len(bets) else 0.0,
            }
        ]
    )
    return pd.concat([grouped, overall], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Backtest logged NBA props predictions against real outcomes.')
    parser.add_argument('--min-edge', type=float, default=0.75)
    parser.add_argument('--default-odds', type=float, default=-110.0)
    args = parser.parse_args()

    bets = run_backtest(min_edge=args.min_edge, default_odds=args.default_odds)
    if bets.empty:
        print(f'No logged predictions found at {LOG_PATH}. Run the Streamlit app and generate picks first.')
        return
    summary = build_summary(bets)
    DETAIL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bets.to_csv(DETAIL_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()

