from __future__ import annotations

import json
from pathlib import Path

from .models import Message


def load_mailbox(path: str | Path) -> list[Message]:
    with open(path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return [Message.model_validate(row) for row in rows]
