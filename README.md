---
title: Firefighter
emoji: 🐨
colorFrom: green
colorTo: red
sdk: docker
pinned: false
license: mit
---

# Firefighter / Inbox Command Center

Firefighter is an OpenEnv-compatible RL environment for **email operations**. The agent must triage each incoming email and simultaneously maintain rolling summaries, action-item digests, and follow-up scheduling state.

This submission targets the **Meta PyTorch Hackathon x Scaler School of Technology** guidelines by modeling a realistic workplace workflow with typed observations/actions, dense rewards, deterministic graders, and a reproducible baseline inference script.

## Why this environment matters

Modern inbox overload is both a prioritization problem and a compression problem. Firefighter combines:

- **triage/classification** (`now`, `later`, `archive`)
- **summary maintenance** (thread + daily digest updates)
- **action extraction** (`Owner:Task` items)
- **follow-up scheduling** for deferred work

That makes it a good benchmark for RL, LLM control, and hybrid agent systems.

## OpenEnv interface

The environment implements the required OpenEnv surface:

- `reset() -> ICCObservation`
- `step(action) -> (observation, reward, done, info)`
- `state() -> ICCTaskState`
- `openenv.yaml` metadata

Core types live in `icc_env/models.py` and are defined with **Pydantic**.

## Observation space

```python
class ICCObservation(BaseModel):
    email: Message
    thread_context: list[MessageHeader]
    global_stats: DigestStats
    time_left: int
    prev_reward: float = 0.0
```

## Action space

```python
class ICCAction(BaseModel):
    triage_class: Literal["now", "later", "archive"]
    add_to_summary: Optional[str] = None
    add_action_item: Optional[str] = None
    schedule_followup: Optional[datetime] = None
```

## Tasks

### 1. Easy — Morning Rush
- Small mailbox
- Focus: urgency classification + concise summary updates
- Deterministic grader: triage accuracy and summary keyword hits

### 2. Medium — Project Sprint
- Adds action items and follow-up scheduling
- Deterministic grader: triage, summaries, action-item exact match, follow-up compliance

### 3. Hard — Quarter-End Avalanche
- Highest volume and densest action pressure
- Deterministic grader: triage, summary quality proxy, action-item recall proxy, follow-up compliance

## Reward shaping

Per-step reward is dense and configurable:

```python
reward = (
    triage_correct
    + summary_keyword_hit
    + action_item_hit
    - invalid_action_penalty
    - summary_overflow_penalty
    - missed_followup_penalty
    - step_cost
)
```

See `icc_env/reward.py` and task-specific configs in `icc_env/tasks/`.

## Project structure

```text
icc_env/
  env.py
  models.py
  reward.py
  tasks/
  graders/
  data/
server/app.py
inference.py
openenv.yaml
```

## Setup

### Local Python setup

```bash
python -m pip install -r requirements.txt
```

### Run the environment server

```bash
uvicorn app:app --host 0.0.0.0 --port 7860
```

### Run the baseline inference script

```bash
python inference.py
```

If `HF_TOKEN` and the `openai` package are available, the script will try the Hugging Face router through the OpenAI-compatible client.

If they are not available, the script falls back to a **deterministic offline policy** so validation does not fail due to missing network credentials or optional packages.

## Environment variables

- `HF_TOKEN`: Hugging Face token used as the API key for the OpenAI-compatible client
- `API_BASE_URL`: defaults to `https://router.huggingface.co/v1`
- `MODEL_NAME`: defaults to `Qwen/Qwen2.5-72B-Instruct`

## Baseline scores

The included deterministic fallback baseline is designed to be reproducible on the bundled task datasets.

Observed local grader scores:

- `easy`: `1.00`
- `medium`: `0.93`
- `hard`: `0.92`

These values come from the offline deterministic fallback policy in `inference.py`. LLM-backed runs may differ depending on model behavior and API availability.

## Docker / Hugging Face Spaces

Build locally:

```bash
docker build -t firefighter .
```

Run locally:

```bash
docker run --rm -p 7860:7860 firefighter
```

The container serves the OpenEnv-compatible FastAPI app on port `7860`.
