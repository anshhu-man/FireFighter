from __future__ import annotations

from pathlib import Path

from ..env import ICCEnv, TaskConfig
from ..reward import RewardWeights


def make() -> ICCEnv:
    return ICCEnv(
        TaskConfig(
            task_id="easy",
            mailbox_path=Path(__file__).resolve().parents[1] / "data" / "easy_mailbox.json",
            summary_word_limit=120,
            require_action_items=False,
            require_followups_for_later=False,
            reward_weights=RewardWeights(),
        )
    )
