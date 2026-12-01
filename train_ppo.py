#!/usr/bin/env python3
"""Train PPO on the Pac-Man engine -- run this on the DGX Spark.

Smoke test first (verifies the whole pipeline in ~1-2 min):
    python3 train_ppo.py --smoke
Full run (default 1,000,000 steps, 8 parallel envs):
    python3 train_ppo.py
Useful flags: --timesteps 2000000 --envs 16 --out models/ppo_pacman
Honest hardware note: PPO here is a small MLP on a 57-float observation;
the envs are CPU-bound Python. The GB10 GPU trains the tiny network, but
most of the wall-clock is env stepping on the Spark's Grace CPU cores --
parallel envs are what speed it up, and a 2nd Spark helps by running a
second training (different seed/settings) at the same time, not by
splitting this one.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/ppo_pacman")
    ap.add_argument("--smoke", action="store_true",
                    help="4 envs, 8000 steps, out=models/ppo_smoke -- pipeline check only")
    args = ap.parse_args()
    if args.smoke:
        args.timesteps, args.envs, args.out = 8000, 4, "models/ppo_smoke"

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from pacman.env import PacmanEnv

    print(f"torch {torch.__version__}  cuda available: {torch.cuda.is_available()}"
          + (f"  device: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    print(f"training PPO: {args.timesteps} steps, {args.envs} envs, seed {args.seed}")

    vec = make_vec_env(PacmanEnv, n_envs=args.envs, seed=args.seed,
                       env_kwargs={"seed": args.seed})
    os.makedirs("models/checkpoints", exist_ok=True)
    ckpt = CheckpointCallback(save_freq=max(1, 100_000 // args.envs),
                              save_path="models/checkpoints", name_prefix="ppo")
    model = PPO("MlpPolicy", vec, seed=args.seed, verbose=1,
                learning_rate=3e-4, n_steps=1024, batch_size=256,
                gamma=0.99, ent_coef=0.01,
                policy_kwargs={"net_arch": [256, 256]})
    model.learn(total_timesteps=args.timesteps, callback=ckpt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    print(f"saved model -> {args.out}.zip")

    # quick deterministic self-eval through the pure-Python Stepper
    from pacman.rl_common import Stepper, observe
    scores = []
    for ep in range(3):
        st = Stepper(seed=1000 + ep)
        obs = st.reset()
        done = trunc = False
        info = {}
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, trunc, info = st.step(int(action))
        scores.append(info["score"])
        print(f"eval episode {ep}: score {info['score']}  dots {info['dots_eaten']}  "
              f"clear {info['level_clear']}")
    print(f"eval avg score: {sum(scores) / len(scores):.0f}  "
          f"(episodes are full games now; search v2 tournament avg is 3,640)")


if __name__ == "__main__":
    main()
