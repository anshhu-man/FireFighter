from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RewardWeights:
    triage_correct: float = 0.20
    summary_keyword_hit: float = 0.08
    action_item_hit: float = 0.10
    invalid_action_penalty: float = -0.20
    summary_overflow_penalty: float = -0.06
    missed_followup_penalty: float = -0.12
    step_cost: float = -0.01


def compute_step_reward(
    *,
    triage_correct: bool,
    summary_hit: bool,
    action_item_hit: bool,
    invalid_action: bool,
    summary_overflow: bool,
    missed_followup: bool,
    weights: RewardWeights,
) -> float:
    reward = weights.step_cost
    if triage_correct:
        reward += weights.triage_correct
    if summary_hit:
        reward += weights.summary_keyword_hit
    if action_item_hit:
        reward += weights.action_item_hit
    if invalid_action:
        reward += weights.invalid_action_penalty
    if summary_overflow:
        reward += weights.summary_overflow_penalty
    if missed_followup:
        reward += weights.missed_followup_penalty
    return float(reward)
