from __future__ import annotations

from pathlib import Path

from ..env import ICCEnv, TaskConfig
from ..reward import RewardWeights


def make() -> ICCEnv:
    return ICCEnv(
        TaskConfig(
            task_id="hard",
            mailbox_path=Path(__file__).resolve().parents[1] / "data" / "hard_mailbox.json",
            summary_word_limit=220,
            require_action_items=True,
            require_followups_for_later=True,
            reward_weights=RewardWeights(
                triage_correct=0.24,
                summary_keyword_hit=0.12,
                action_item_hit=0.15,
                invalid_action_penalty=-0.25,
                summary_overflow_penalty=-0.10,
                missed_followup_penalty=-0.16,
                step_cost=-0.015,
            ),
        )
    )
