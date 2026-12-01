"""Game-side RL agent: loads a trained SB3 PPO model and plays pacman.py.
Press L in game to toggle. Needs stable-baselines3 + the model file
(models/ppo_pacman.zip by default, from train_ppo.py on the DGX Spark)."""
import os

from .engine import DIRS
from .rl_common import observe

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "ppo_pacman.zip")


class RLAgent:
    def __init__(self, model_path=None):
        from stable_baselines3 import PPO
        path = model_path or DEFAULT_MODEL
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No trained model at {path} -- run train_ppo.py on the Spark first.")
        self.model = PPO.load(path)
        self.path = path

    def decide(self, game):
        action, _ = self.model.predict(observe(game), deterministic=True)
        return DIRS[int(action)]
