import asyncio
import os
import textwrap
from typing import List
from openai import OpenAI

API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME = os.getenv("TASK_NAME", "email-triage")
BENCHMARK = os.getenv("BENCHMARK", "my_email_triage_env")
MAX_STEPS = 3
TEMPERATURE = 0.3
MAX_TOKENS = 300
SUCCESS_SCORE_THRESHOLD = 0.5

SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert email triage assistant. You will be shown an email and given a specific task.
    Tasks you may receive:
    1. classify - Classify the email as: billing, technical, spam, or general. Reply with the category and a one-line reason.
    2. extract - Extract urgency level (none/low/medium/high/critical) and list all action items.
    3. draft_reply - Write a professional reply. If spam, say 'No reply needed' and why.
    Be concise and direct. Reply only with what is asked.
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


def get_agent_response(client: OpenAI, obs: dict) -> str:
    feedback_line = f"Feedback on last response: {obs.get('feedback', '')}" if obs.get("feedback") else ""
    user_prompt = textwrap.dedent(f"""
        From: {obs.get('email_sender', '')}
        Subject: {obs.get('email_subject', '')}
        Body: {obs.get('email_body', '')}

        Task: {obs.get('task_name', '')}
        Instruction: {obs.get('task_instruction', '')}
        {feedback_line}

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


async def main():
    import httpx

    BASE_URL = os.getenv("ENV_URL", "http://localhost:8000")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as http:
            # Reset
            reset_resp = await http.post("/reset", json={})
            reset_data = reset_resp.json()
            # Server returns: {"observation": {...}, "reward": 0, "done": false}
            obs = reset_data.get("observation", reset_data)

            for step in range(1, MAX_STEPS + 1):
                if obs.get("done", False):
                    break

                response = get_agent_response(client, obs)

                # Server expects: {"action": {"response": "..."}}
                step_resp = await http.post("/step", json={"action": {"response": response}})

                if step_resp.status_code != 200:
                    print(f"[DEBUG] Step {step} HTTP {step_resp.status_code}: {step_resp.text[:500]}", flush=True)
                    break

                step_data = step_resp.json()
                # Server returns: {"observation": {...}, "reward": X, "done": bool}
                obs = step_data.get("observation", {})
                reward = float(step_data.get("reward", 0.0))
                done = step_data.get("done", False)

                rewards.append(reward)
                steps_taken = step

                log_step(step=step, action=response, reward=reward, done=done, error=None)

                if done:
                    break

        score = sum(rewards) / MAX_STEPS if MAX_STEPS > 0 else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Error: {e}", flush=True)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())