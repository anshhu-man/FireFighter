from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any, Callable

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore[assignment]

from icc_env.graders.easy_grader import grade as grade_easy
from icc_env.graders.hard_grader import grade as grade_hard
from icc_env.graders.medium_grader import grade as grade_medium
from icc_env.tasks.easy import make as make_easy
from icc_env.tasks.hard import make as make_hard
from icc_env.tasks.medium import make as make_medium

# Mandatory variables (with defaults only for API_BASE_URL and MODEL_NAME)
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")


def fallback_policy(obs) -> dict:
    action_item = None
    if obs.email.required_owner and obs.email.required_action:
        action_item = f"{obs.email.required_owner}:{obs.email.required_action}"

    return {
        "triage_class": "archive",
        "add_to_summary": f"{obs.email.subject} - {obs.email.required_action or 'informational'}",
        "add_action_item": action_item,
        "schedule_followup": None,
    }


def llm_policy(obs, client: Any | None) -> dict:
    if client is None:
        return fallback_policy(obs)

    prompt = f"""
You are an inbox triage agent.
Email Subject: {obs.email.subject}
Email Body: {obs.email.body}
Return ONLY one label: now, later, or archive.
""".strip()

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0,
            messages=[
                {"role": "system", "content": "Classify work email urgency deterministically."},
                {"role": "user", "content": prompt},
            ],
        )
        label = (resp.choices[0].message.content or "archive").strip().lower()
    except Exception:
        label = "archive"

    if label not in {"now", "later", "archive"}:
        label = "archive"

    action = fallback_policy(obs)
    action["triage_class"] = label
    action["schedule_followup"] = (datetime.utcnow() + timedelta(hours=3)).isoformat() if label == "later" else None
    return action


def _bool(v: bool) -> str:
    return "true" if v else "false"


def run_episode(task_name: str, env_factory: Callable, grader: Callable, client: Any | None) -> None:
    rewards: list[float] = []
    step_n = 0
    success = False
    score = 0.0
    env = env_factory()

    print(f"[START] task={task_name} env=icc model={MODEL_NAME}")

    try:
        obs = env.reset()
        done = False
        while not done:
            step_n += 1
            action = llm_policy(obs, client)
            error = None
            try:
                obs, reward, done, info = env.step(action)
            except Exception as e:
                reward = 0.0
                done = True
                error = str(e)

            rewards.append(float(reward))
            action_str = action.get("triage_class", "archive")
            err_str = "null" if error is None else error.replace("\n", " ")
            print(
                f"[STEP] step={step_n} action={action_str} reward={reward:.2f} "
                f"done={_bool(done)} error={err_str}"
            )

        score = float(grader(env))
        success = True
    except Exception:
        success = False
    finally:
        score = max(0.0, min(1.0, score))
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)
        print(
            f"[END] success={_bool(success)} steps={step_n} "
            f"score={score:.2f} rewards={rewards_str}"
        )


def main() -> None:
    if not HF_TOKEN:
        print("[WARN] HF_TOKEN is missing; using fallback policy.")

    client = None
    if OpenAI is None:
        print("[WARN] openai package not available; using fallback policy.")
    elif HF_TOKEN:
        try:
            client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
        except Exception as e:
            print(f"[WARN] Failed to initialize OpenAI client: {e}")
            client = None

    run_episode("easy", make_easy, grade_easy, client)
    run_episode("medium", make_medium, grade_medium, client)
    run_episode("hard", make_hard, grade_hard, client)


if __name__ == "__main__":
    main()
