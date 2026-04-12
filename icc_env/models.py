from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Message(BaseModel):
    id: str
    sender: str
    subject: str
    body: str
    thread_id: str
    timestamp: datetime
    urgency_label: Literal["now", "later", "archive"]
    required_owner: Optional[str] = None
    required_action: Optional[str] = None


class MessageHeader(BaseModel):
    id: str
    sender: str
    subject: str
    timestamp: datetime


class DigestStats(BaseModel):
    triaged_now: int = 0
    triaged_later: int = 0
    triaged_archive: int = 0
    summary_word_count: int = 0
    pending_action_items: int = 0


class ICCObservation(BaseModel):
    email: Message
    thread_context: list[MessageHeader] = Field(default_factory=list)
    global_stats: DigestStats
    time_left: int
    prev_reward: float = 0.0


class ICCAction(BaseModel):
    triage_class: Literal["now", "later", "archive"]
    add_to_summary: Optional[str] = None
    add_action_item: Optional[str] = None  # format Owner:Task
    schedule_followup: Optional[datetime] = None


class ICCTaskState(BaseModel):
    task_id: Literal["easy", "medium", "hard"]
    current_index: int
    done: bool
    total_messages: int
    stats: DigestStats
    summary_log: list[str]
    action_items: list[str]
    followups: list[str]
