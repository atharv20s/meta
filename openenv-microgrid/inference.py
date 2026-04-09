import asyncio
import os
import json
from typing import List, Dict, Any
from openai import AsyncOpenAI
# Try importing openenv client. If not built locally, fallback.
try:
    from openenv_core import HTTPEnvClient
except ImportError:
    pass

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("HF_TOKEN", os.getenv("OPENAI_API_KEY", "dummy-key"))
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4-turbo")
IMAGE_NAME = "microgrid-manager:latest"
TASK_NAME = "Microgrid Optimization"
BENCHMARK = "OpenEnv-Microgrid"
MAX_STEPS = 5
MAX_TOTAL_REWARD = 5.0
SUCCESS_SCORE_THRESHOLD = 0.5

def log_start(task: str, env: str, model: str):
    print(json.dumps({"event": "START", "task": task, "env": env, "model": model}), flush=True)

def log_step(step: int, action: Any, reward: float, done: bool, error: Any):
    print(json.dumps({
        "event": "STEP", "step": step, "action": str(action), 
        "reward": float(reward), "done": done, "error": str(error) if error else None
    }), flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    print(json.dumps({
        "event": "END", "success": success, "steps": steps, 
        "score": score, "rewards": rewards
    }), flush=True)

async def get_model_message(client, step, obs, history):
    prompt = f"System History: {history}\n\nCurrent Observation: {obs}\n"
    prompt += "You are a Microgrid operator. Output a raw JSON action exactly like this: {\"command\": \"wait\", \"parameters\": {}}. Tools available: report_status, submit_fix, buy_energy, sell_energy, charge_battery, wait."

    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={ "type": "json_object" }
        )
        content = response.choices[0].message.content
        return json.loads(content)
    except Exception as e:
        print(f"[DEBUG] Model request failed: {e}", flush=True)
        return {"command": "wait", "parameters": {}}

async def main() -> None:
    client = AsyncOpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    
    # We will simulate a local Environment for the test if Docker isnt running, or connect.
    # In full HF validation, this uses `await HTTPEnvClient.from_docker_image(IMAGE_NAME)`
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "."))
    from server.env import MicrogridEnv, MicrogridAction
    
    # Local instantiation for inference bypass since this is a demonstration
    env = MicrogridEnv()
    
    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        result = await env.reset()
        obs = result.observation.model_dump()
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break
            
            message = await get_model_message(client, step, obs, history)
            
            try:
                action_obj = MicrogridAction(**message)
                result = await env.step(action_obj)
                obs_dump = result.observation.model_dump()
                reward = result.reward or 0.0
                done = result.done
                error = None
            except Exception as e:
                obs_dump = obs
                reward = 0.0
                done = False
                error = str(e)

            rewards.append(reward)
            steps_taken = step
            obs = obs_dump
            last_reward = reward

            log_step(step=step, action=message, reward=reward, done=done, error=error)
            history.append(f"Step {step}: {message!r} -> reward {reward:+.2f}")

            if done:
                break

        score = sum(rewards) / MAX_TOTAL_REWARD if MAX_TOTAL_REWARD > 0 else 0.0
        score = min(max(score, 0.0), 1.0)  # clamp to [0, 1]
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        # In real HTTP client: try: await env.close()
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    asyncio.run(main())
