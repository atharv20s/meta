import random
import json
from enum import Enum
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

try:
    from openenv_core import Environment, Result, Observation, ActionType, Config
except ImportError:
    # Fallback to make typing and code work if openenv_core not installed during plan checking
    class Environment: pass
    class Result(BaseModel): 
        observation: Any
        reward: float = 0.0
        done: bool = False
    class ActionType: BaseModel = BaseModel
    class Config: BaseModel = BaseModel

class MicrogridAction(BaseModel):
    command: str = Field(description="Command to execute: 'report_status', 'check_code', 'submit_fix', 'buy_energy', 'sell_energy', 'charge_battery', 'wait'")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Parameters for the command")

class MicrogridObservation(BaseModel):
    terminal_output: str
    battery_level: float
    grid_price: float
    solar_generation: float
    load_demand: float
    current_time: str
    task_description: str

class MicrogridState(BaseModel):
    step_num: int
    task: str
    battery: float
    history: list[str]

class Tasks(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

# The buggy SAC logic
BUGGY_CODE = """
def compute_reward(cost, is_peak_hour, action):
    # Bug: penalizing charging during off-peak and rewarding it during peak!
    if action == "charge":
        if is_peak_hour:
            reward = 10.0
        else:
            reward = -10.0
    return reward
"""

class MicrogridEnv(Environment):
    def __init__(self, task: Tasks = Tasks.HARD):
        self.task = task
        self.step_num = 0
        self.max_steps = 1 if task in (Tasks.EASY, Tasks.MEDIUM) else 5
        self.battery_level = 50.0  # percentage
        self.task_description = self._get_task_description()
        self.history = []
        self._set_step_variables()

    def _get_task_description(self):
        if self.task == Tasks.EASY:
            return "Task (Easy): Read the current grid_price and solar_generation. If price > 20, use 'report_status' with {'status': 'Peak'}. Else use 'report_status' with {'status': 'Off-Peak'}."
        elif self.task == Tasks.MEDIUM:
            return f"Task (Medium): Review the following Python reward logic: \n{BUGGY_CODE}\n Identify the bug and use 'submit_fix' with {{'bug': '<description>'}}."
        else:
            return "Task (Hard): Balance the microgrid for 5 hours. Commands: 'buy_energy', 'sell_energy', 'charge_battery', 'wait'. Maintain battery between 10-90. Try to minimize operational costs."

    def _set_step_variables(self):
        # Flucutations based on step
        if self.task in (Tasks.EASY, Tasks.MEDIUM):
            self.grid_price = 25.0
            self.solar_generation = 15.0
            self.load_demand = 10.0
        else:
            # Fluctuate day curve
            self.grid_price = 10.0 + (15.0 * (self.step_num % 5))
            self.solar_generation = max(0.0, 30.0 - 10 * abs(self.step_num - 2))
            self.load_demand = 20.0 + 5.0 * self.step_num

        self.current_time = f"{8 + self.step_num}:00 AM"

    async def reset(self) -> Result:
        self.step_num = 0
        self.battery_level = 50.0
        self.history = []
        self._set_step_variables()
        return Result(
            observation=self._get_obs(f"Environment initialized. System ready for task: {self.task.value}."),
            reward=0.0,
            done=False
        )

    def _get_obs(self, terminal_out: str) -> MicrogridObservation:
        return MicrogridObservation(
            terminal_output=terminal_out,
            battery_level=self.battery_level,
            grid_price=self.grid_price,
            solar_generation=self.solar_generation,
            load_demand=self.load_demand,
            current_time=self.current_time,
            task_description=self.task_description
        )

    async def step(self, action: MicrogridAction) -> Result:
        self.step_num += 1
        reward = 0.0
        done = self.step_num >= self.max_steps
        out_msg = "Command executed."

        # Process actions based on Task
        if self.task == Tasks.EASY:
            if action.command == "report_status":
                status = action.parameters.get("status")
                if status == "Peak" and self.grid_price > 20:
                    reward = 1.0
                    out_msg = "Correct report! Good job."
                else:
                    reward = 0.0
                    out_msg = "Incorrect report."
            else:
                out_msg = "Invalid command for Easy Task."
            done = True

        elif self.task == Tasks.MEDIUM:
            if action.command == "submit_fix":
                bug_desc = str(action.parameters.get("bug", "")).lower()
                if "penaliz" in bug_desc and "off-peak" in bug_desc or "revers" in bug_desc:
                    reward = 1.0
                    out_msg = "Bug correctly identified! Good diagnostic."
                else:
                    reward = 0.0
                    out_msg = "Failed to identify the core logical reasoning bug."
            else:
                out_msg = "Invalid command for Medium Task."
            done = True

        elif self.task == Tasks.HARD:
            # Reward shaping (breadcrumbs)
            net_energy = self.solar_generation - self.load_demand
            
            if action.command == "charge_battery":
                amt = float(action.parameters.get("amount", 10.0))
                self.battery_level += amt
                cost = amt * (self.grid_price / 100.0)
                reward = -cost  # penalize buying expensive energy to charge
                out_msg = f"Battery charged by {amt}%."
            elif action.command == "wait":
                out_msg = "Waited 1 hour."
                # natural discharge if load > solar
                if net_energy < 0:
                    self.battery_level += net_energy
                    if self.battery_level < 0:
                        reward -= 0.5 # penalty for blackout
                        out_msg += " WARNING: Blackout! Battery depleted."
                        self.battery_level = 0
            
            # Boundary breadcrumb rewards
            if 20.0 <= self.battery_level <= 80.0:
                reward += 0.2
            elif self.battery_level < 10.0 or self.battery_level > 90.0:
                reward -= 0.2
                out_msg += " WARNING: Battery at critical/unsafe operating levels."
            
            self._set_step_variables()

        return Result(
            observation=self._get_obs(out_msg),
            reward=reward,
            done=done
        )

    async def state(self) -> Dict[str, Any]:
        return {
            "step_num": self.step_num,
            "task": self.task.value,
            "battery_level": self.battery_level
        }

# For simple quick testing of fastapi wrapper
if __name__ == "__main__":
    import asyncio
    env = MicrogridEnv()
    res = asyncio.run(env.reset())
    print("Reset obs:", res.observation)
