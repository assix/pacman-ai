#!/usr/bin/env python3
"""Evaluate a trained PPO model headless (full-game episodes, like training).
Run: python3 eval_ppo.py [model_path] [episodes]
Compare fairly: search v2's 3,640 avg is a full 3-life, 180s game --
use benchmark.py for that table; this script reports the RL agent alone."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pacman.rl_common import Stepper


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "models/ppo_pacman"
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    from stable_baselines3 import PPO
    model = PPO.load(path)
    scores, dots = [], []
    for ep in range(episodes):
        st = Stepper(seed=2000 + ep)
        obs = st.reset()
        done = trunc = False
        info = {}
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, trunc, info = st.step(int(action))
        scores.append(info["score"])
        dots.append(info["dots_eaten"])
        print(f"episode {ep}: score {info['score']}  dots {info['dots_eaten']}  clear {info['level_clear']}")
    print(f"RL avg over {episodes} full-game episodes: score {sum(scores)/len(scores):.0f}  dots {sum(dots)/len(dots):.0f}")


if __name__ == "__main__":
    main()
