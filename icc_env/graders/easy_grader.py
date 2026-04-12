from __future__ import annotations

from ..env import ICCEnv


def grade(env: ICCEnv) -> float:
    if not env.history:
        return 0.0
    correct = sum(1 for h in env.history if h["correct"])
    summary_hits = sum(1 for h in env.history if h["summary_hit"])
    score = (0.8 * (correct / len(env.history))) + (0.2 * (summary_hits / len(env.history)))
    return max(0.0, min(1.0, float(score)))
