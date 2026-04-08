from __future__ import annotations

from ..env import ICCEnv


def grade(env: ICCEnv) -> float:
    if not env.history:
        return 0.0
    n = len(env.history)
    correct = sum(1 for h in env.history if h["correct"]) / n
    summary_hits = sum(1 for h in env.history if h["summary_hit"]) / n
    action_item_hits = sum(1 for h in env.history if h["action_item_hit"]) / n
    followup_miss = sum(1 for h in env.history if h["missed_followup"]) / n

    score = 0.55 * correct + 0.20 * summary_hits + 0.20 * action_item_hits + 0.05 * (1 - followup_miss)
    return max(0.0, min(1.0, float(score)))
