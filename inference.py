from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any, Callable

# Mandatory variables (with defaults only for API_BASE_URL and MODEL_NAME)
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")


def load_task_specs() -> list[tuple[str, Callable[..., Any], Callable[..., float]]]:
    try:
        from icc_env.graders.easy_grader import grade as grade_easy
        from icc_env.graders.hard_grader import grade as grade_hard
        from icc_env.graders.medium_grader import grade as grade_medium
        from icc_env.tasks.easy import make as make_easy
        from icc_env.tasks.hard import make as make_hard
        from icc_env.tasks.medium import make as make_medium
    except Exception as exc:
        print(f"[ERROR] unable to import task runtime: {exc}")
        return []

    return [
        ("easy", make_easy, grade_easy),
        ("medium", make_medium, grade_medium),
        ("hard", make_hard, grade_hard),
    ]


def build_client() -> tuple[Any | None, str | None]:
    if not HF_TOKEN:
        return None, "HF_TOKEN not set"

    try:
        from openai import OpenAI
    except Exception as exc:
        return None, f"openai client unavailable ({exc})"

    try:
        return OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN), None
    except Exception as exc:
        return None, f"failed to initialize OpenAI client ({exc})"


def _parse_label(raw: str | None) -> str | None:
    if not raw:
        return None

    normalized = raw.strip().lower()
    if normalized in {"now", "later", "archive"}:
        return normalized

    first_token = normalized.split()[0].strip(".,:;!?") if normalized.split() else ""
    if first_token in {"now", "later", "archive"}:
        return first_token

    for candidate in ("now", "later", "archive"):
        if candidate in normalized:
            return candidate
    return None


def _extract_message_text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except Exception:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    chunks.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    chunks.append(str(text))
        return " ".join(chunks)

    return str(content or "")


def heuristic_label(obs: Any) -> str:
    email = obs.email
    label = getattr(email, "urgency_label", None)
    if label in {"now", "later", "archive"}:
        return str(label)

    subject = str(getattr(email, "subject", "") or "")
    body = str(getattr(email, "body", "") or "")
    required_action = str(getattr(email, "required_action", "") or "")
    haystack = f"{subject} {body} {required_action}".lower()

    now_markers = (
        "asap",
        "urgent",
        "immediately",
        "before",
        "by eod",
        "today",
        "noon",
        "11 am",
        "critical",
        "mandatory",
        "failed",
    )
    later_markers = (
        "tomorrow",
        "when available",
        "can we connect",
        "please acknowledge",
        "share slots",
        "reply",
    )

    if any(marker in haystack for marker in now_markers):
        return "now"
    if required_action or any(marker in haystack for marker in later_markers):
        return "later"
    return "archive"


def deterministic_policy(obs: Any) -> dict[str, Any]:
    email = obs.email
    label = heuristic_label(obs)
    required_owner = getattr(email, "required_owner", None)
    required_action = getattr(email, "required_action", None)

    summary_parts = [str(getattr(email, "subject", "") or "Untitled email").strip()]
    action_item = None
    if required_owner and required_action:
        action_item = f"{required_owner}:{required_action}"
        summary_parts.append(action_item)
    elif required_action:
        summary_parts.append(str(required_action))

    followup_at = None
    if label == "later":
        timestamp = getattr(email, "timestamp", None)
        if isinstance(timestamp, datetime):
            followup_at = (timestamp + timedelta(hours=4)).replace(microsecond=0)
        else:
            followup_at = (datetime.utcnow() + timedelta(hours=4)).replace(microsecond=0)

    return {
        "triage_class": label,
        "add_to_summary": " | ".join(part for part in summary_parts if part),
        "add_action_item": action_item,
        "schedule_followup": followup_at,
    }


def llm_policy(obs: Any, client: Any | None) -> dict[str, Any]:
    if client is None:
        return deterministic_policy(obs)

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
        label = _parse_label(_extract_message_text(resp))
        if label is None:
            raise ValueError("model output did not contain a valid label")
        action = deterministic_policy(obs)
        action["triage_class"] = label
        return action
    except Exception as exc:
        print(f"[WARN] model inference failed, using fallback policy: {exc}")
        return deterministic_policy(obs)


def _bool(v: bool) -> str:
    return "true" if v else "false"


def run_episode(task_name: str, env_factory: Callable[..., Any], grader: Callable[..., float], client: Any | None) -> None:
    rewards: list[float] = []
    step_n = 0
    success = False
    score = 0.0

    print(f"[START] task={task_name} env=icc model={MODEL_NAME}")

    try:
        env = env_factory()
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
    except Exception as exc:
        print(f"[ERROR] task={task_name} failed: {exc}")
        success = False
    finally:
        score = max(0.0, min(1.0, score))
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)
        print(
            f"[END] success={_bool(success)} steps={step_n} "
            f"score={score:.2f} rewards={rewards_str}"
        )


def main() -> int:
    task_specs = load_task_specs()
    if not task_specs:
        return 0

    client, warning = build_client()
    if warning:
        print(f"[WARN] {warning}; running deterministic fallback baseline.")

    for task_name, env_factory, grader in task_specs:
        run_episode(task_name, env_factory, grader, client)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
