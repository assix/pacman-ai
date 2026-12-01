"""Gymnasium wrapper over rl_common.Stepper (thin -- all logic lives there)."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .rl_common import Stepper, OBS_DIM


class PacmanEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=0, speed_scale=0.65, max_steps=2700):
        super().__init__()
        self._stepper = Stepper(seed=seed, speed_scale=speed_scale, max_steps=max_steps)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                            shape=(OBS_DIM,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs = self._stepper.reset(seed=seed if seed is not None else self._stepper.seed)
        return obs, {}

    def step(self, action):
        obs, reward, terminated, truncated, info = self._stepper.step(action)
        return obs, float(reward), terminated, truncated, info
