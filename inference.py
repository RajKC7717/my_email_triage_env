import asyncio
import os
import textwrap
from typing import List
from openai import OpenAI
import httpx

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK = os.getenv("BENCHMARK", "my_email_triage_env")
TEMPERATURE = 0.3
MAX_TOKENS = 300
SUCCESS_SCORE_THRESHOLD = 0.5

SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert email triage assistant.
    1. classify - Reply with exactly one of: billing, technical, spam, general. Add one-line reason.
    2. extract - Reply with urgency level (none/low/medium/high/critical) and bullet list of action items.
    3. draft_reply - Write a professional reply. If spam, write 'No reply needed' and explain why.
    Be concise. Reply only with what is asked.
""").strip()


def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error):
    error_val = error if error else "null"
    done_val = str(done).lower()
    action_clean = action.replace("\n", " ")[:200]
    print(f"[STEP] step={step} action={action_clean} reward={reward:.2f} done={done_val} error={error_val}", flush=True)

def log_end(success, steps, score, rewards):
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def get_agent_response(client, obs, task_name):
    instructions = {
        "classify": "Classify this email as exactly one of: billing, technical, spam, general. Give category and one-line reason.",
        "extract": "Extract: (1) urgency level — none/low/medium/high/critical, (2) list all action items.",
        "draft_reply": "Draft a professional reply. If spam, say 'No reply needed' and why.",
    }
    user_prompt = textwrap.dedent(f"""
        From: {obs.get('email_sender', '')}
        Subject: {obs.get('email_subject', '')}
        Body: {obs.get('email_body', '')}

        Task: {task_name}
        Instruction: {instructions.get(task_name, '')}

        Your response:
    """).strip()

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"[DEBUG] Model error: {e}", flush=True)
        return "general"


async def run_task(http, client, task_name):
    rewards = []
    steps_taken = 0
    score = 0.05
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Reset environment
        reset_resp = await http.post("/reset", json={})
        if reset_resp.status_code != 200:
            print(f"[DEBUG] Reset failed: {reset_resp.status_code}", flush=True)
            log_end(success=False, steps=0, score=0.05, rewards=[0.05])
            return 0.05

        reset_data = reset_resp.json()
        obs = reset_data.get("observation", reset_data)

        # Force the correct task by stepping through until we reach it
        # OR just send the task name in our response so grader knows
        # We send task_name as part of action so environment routes correctly
        response = get_agent_response(client, obs, task_name)

        step_resp = await http.post("/step", json={"action": {"response": response, "task": task_name}})

        if step_resp.status_code != 200:
            print(f"[DEBUG] Step error {step_resp.status_code}: {step_resp.text[:200]}", flush=True)
            log_end(success=False, steps=0, score=0.05, rewards=[0.05])
            return 0.05

        step_data = step_resp.json()
        obs_after = step_data.get("observation", {})
        reward = float(step_data.get("reward", obs_after.get("reward", 0.05)))
        done = step_data.get("done", obs_after.get("done", True))

        # Clamp strictly between 0 and 1
        reward = max(0.05, min(0.95, reward))
        rewards.append(reward)
        steps_taken = 1

        log_step(step=1, action=response, reward=reward, done=done, error=None)

        score = reward
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Task '{task_name}' error: {e}", flush=True)
        rewards = [0.05]
        score = 0.05
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


async def main():
    BASE_URL = os.getenv("ENV_URL", "http://localhost:8000")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as http:
        for task_name in ["classify", "extract", "draft_reply"]:
            await run_task(http, client, task_name)


if __name__ == "__main__":
    asyncio.run(main())