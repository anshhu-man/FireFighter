from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

app = FastAPI()


class StepAction(BaseModel):
    action: Optional[str] = None


_state = {
    "task": "firefighter-demo",
    "step": 0,
    "done": False,
}


@app.get("/")
def greet_json():
    return {"Hello": "World!"}


@app.post("/reset")
def reset():
    _state["step"] = 0
    _state["done"] = False
    return {
        "observation": {"message": "reset_ok", "step": 0},
        "reward": 0.0,
        "done": False,
        "info": {"task": _state["task"]},
    }


@app.post("/step")
def step(payload: StepAction):
    _state["step"] += 1
    if _state["step"] >= 3:
        _state["done"] = True

    return {
        "observation": {
            "message": "step_ok",
            "step": _state["step"],
            "last_action": payload.action,
        },
        "reward": 1.0 if _state["done"] else 0.0,
        "done": _state["done"],
        "info": {"task": _state["task"]},
    }


@app.get("/state")
def state():
    return _state
