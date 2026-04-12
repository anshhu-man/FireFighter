from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .mailbox_loader import load_mailbox
from .models import (
    DigestStats,
    ICCAction,
    ICCObservation,
    ICCTaskState,
    Message,
    MessageHeader,
)
from .reward import RewardWeights, compute_step_reward


@dataclass
class TaskConfig:
    task_id: str
    mailbox_path: Path
    summary_word_limit: int
    require_action_items: bool
    require_followups_for_later: bool
    reward_weights: RewardWeights


class ICCEnv:
    """OpenEnv-style environment for Inbox Command Center.

    Interface methods:
    - reset() -> observation
    - step(action) -> (observation, reward, done, info)
    - state() -> current state snapshot
    """

    def __init__(self, config: TaskConfig):
        self.config = config
        self.messages: list[Message] = []
        self.idx: int = 0
        self.done: bool = False
        self.stats = DigestStats()
        self.summary_log: list[str] = []
        self.action_items: list[str] = []
        self.followups: list[str] = []
        self.prev_reward: float = 0.0
        self.history: list[dict[str, Any]] = []

    def reset(self) -> ICCObservation:
        self.messages = load_mailbox(self.config.mailbox_path)
        self.idx = 0
        self.done = False
        self.stats = DigestStats()
        self.summary_log = []
        self.action_items = []
        self.followups = []
        self.prev_reward = 0.0
        self.history = []
        return self._observation()

    def step(self, action: ICCAction | dict[str, Any]):
        if self.done:
            return self._observation(), 0.0, True, {"warning": "episode_done"}

        invalid_action = False
        try:
            parsed = action if isinstance(action, ICCAction) else ICCAction.model_validate(action)
        except Exception:
            parsed = ICCAction(triage_class="archive")
            invalid_action = True

        msg = self.messages[self.idx]
        triage_correct = parsed.triage_class == msg.urgency_label

        if parsed.triage_class == "now":
            self.stats.triaged_now += 1
        elif parsed.triage_class == "later":
            self.stats.triaged_later += 1
        else:
            self.stats.triaged_archive += 1

        summary_hit = False
        if parsed.add_to_summary:
            self.summary_log.append(parsed.add_to_summary.strip())
            hay = parsed.add_to_summary.lower()
            summary_hit = (
                msg.subject.lower() in hay
                or (msg.required_action or "").lower() in hay
                or (msg.required_owner or "").lower() in hay
            )

        action_item_hit = False
        if parsed.add_action_item:
            self.action_items.append(parsed.add_action_item.strip())
            if msg.required_owner and msg.required_action:
                target = f"{msg.required_owner}:{msg.required_action}".lower()
                action_item_hit = parsed.add_action_item.strip().lower() == target

        missed_followup = False
        if self.config.require_followups_for_later and parsed.triage_class == "later":
            if parsed.schedule_followup is None:
                missed_followup = True
            else:
                self.followups.append(parsed.schedule_followup.isoformat())

        word_count = len(" ".join(self.summary_log).split())
        self.stats.summary_word_count = word_count
        self.stats.pending_action_items = len(self.action_items)
        summary_overflow = word_count > self.config.summary_word_limit

        if not self.config.require_action_items:
            action_item_hit = False

        reward = compute_step_reward(
            triage_correct=triage_correct,
            summary_hit=summary_hit,
            action_item_hit=action_item_hit,
            invalid_action=invalid_action,
            summary_overflow=summary_overflow,
            missed_followup=missed_followup,
            weights=self.config.reward_weights,
        )
        self.prev_reward = reward

        self.history.append(
            {
                "message_id": msg.id,
                "triage": parsed.triage_class,
                "correct": triage_correct,
                "summary_hit": summary_hit,
                "action_item_hit": action_item_hit,
                "missed_followup": missed_followup,
                "reward": reward,
            }
        )

        self.idx += 1
        if self.idx >= len(self.messages):
            self.done = True

        return self._observation(), reward, self.done, {"task_id": self.config.task_id}

    def state(self) -> ICCTaskState:
        return ICCTaskState(
            task_id=self.config.task_id,  # type: ignore[arg-type]
            current_index=min(self.idx, max(0, len(self.messages) - 1)),
            done=self.done,
            total_messages=len(self.messages),
            stats=self.stats,
            summary_log=self.summary_log,
            action_items=self.action_items,
            followups=self.followups,
        )

    def _observation(self) -> ICCObservation:
        if not self.messages:
            raise RuntimeError("reset() must be called before observation access")

        current = self.messages[min(self.idx, len(self.messages) - 1)]
        context = self._thread_context(current)
        time_left = len(self.messages) - self.idx
        return ICCObservation(
            email=current,
            thread_context=context,
            global_stats=self.stats,
            time_left=time_left,
            prev_reward=self.prev_reward,
        )

    def _thread_context(self, message: Message) -> list[MessageHeader]:
        prior = [m for m in self.messages[: self.idx] if m.thread_id == message.thread_id][-3:]
        return [
            MessageHeader(id=m.id, sender=m.sender, subject=m.subject, timestamp=m.timestamp)
            for m in prior
        ]
