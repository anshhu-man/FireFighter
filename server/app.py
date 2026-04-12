from __future__ import annotations

import os
from typing import Any

import uvicorn
from fastapi import FastAPI

from icc_env.tasks.easy import make as make_easy
from icc_env.tasks.hard import make as make_hard
from icc_env.tasks.medium import make as make_medium

app = FastAPI(title="ICC OpenEnv Server")

_TASKS = {
    "easy": make_easy,
    "medium": make_medium,
    "hard": make_hard,
}

_env = make_easy()


@app.post("/reset")
def reset(payload: dict[str, Any] | None = None):
    global _env
    task = (payload or {}).get("task", "easy")
    if task not in _TASKS:
        task = "easy"
    _env = _TASKS[task]()
    return _env.reset().model_dump(mode="json")


@app.post("/step")
def step(action: dict[str, Any]):
    obs, reward, done, info = _env.step(action)
    return {
        "observation": obs.model_dump(mode="json"),
        "reward": float(reward),
        "done": bool(done),
        "info": info,
    }


@app.get("/state")
def state():
    return _env.state().model_dump(mode="json")


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
