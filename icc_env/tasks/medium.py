from __future__ import annotations

from pathlib import Path

from ..env import ICCEnv, TaskConfig
from ..reward import RewardWeights


def make() -> ICCEnv:
    return ICCEnv(
        TaskConfig(
            task_id="medium",
            mailbox_path=Path(__file__).resolve().parents[1] / "data" / "medium_mailbox.json",
            summary_word_limit=180,
            require_action_items=True,
            require_followups_for_later=True,
            reward_weights=RewardWeights(
                triage_correct=0.22,
                summary_keyword_hit=0.10,
                action_item_hit=0.12,
                invalid_action_penalty=-0.22,
                summary_overflow_penalty=-0.08,
                missed_followup_penalty=-0.14,
                step_cost=-0.01,
            ),
        )
    )
