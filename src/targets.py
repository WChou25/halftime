"""Shared target and stat metadata used across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

STAT_TYPES = ('points', 'assists', 'rebounds')
TARGET_SCOPES = ('second_half', 'full_game')


@dataclass(frozen=True)
class TargetSpec:
    prediction_target: str
    stat_type: str
    target_scope: str
    target_column: str
    full_game_column: str
    first_half_column: str
    second_half_history_column: str


TARGET_SPECS = {
    f'{scope}_{stat}': TargetSpec(
        prediction_target=f'{scope}_{stat}',
        stat_type=stat,
        target_scope=scope,
        target_column=f'target_{scope}_{stat}',
        full_game_column=f'full_game_{stat}',
        first_half_column=f'first_half_{stat}',
        second_half_history_column=f'second_half_{stat}',
    )
    for scope in TARGET_SCOPES
    for stat in STAT_TYPES
}

PREDICTION_TARGETS = tuple(TARGET_SPECS)
DEFAULT_PREDICTION_TARGET = 'second_half_points'


def get_target_spec(prediction_target: str) -> TargetSpec:
    normalized_target = str(prediction_target or '').strip().lower()
    if normalized_target not in TARGET_SPECS:
        raise ValueError(f'Unsupported prediction_target: {prediction_target}')
    return TARGET_SPECS[normalized_target]


def make_prediction_target(target_scope: str, stat_type: str) -> str:
    return f'{str(target_scope).strip().lower()}_{str(stat_type).strip().lower()}'


def format_prediction_target(prediction_target: str) -> str:
    spec = get_target_spec(prediction_target)
    scope = 'Second Half' if spec.target_scope == 'second_half' else 'Full Game'
    stat = spec.stat_type.title()
    return f'{scope} {stat}'
