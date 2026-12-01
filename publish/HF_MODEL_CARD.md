---
license: mit
library_name: stable-baselines3
tags:
  - reinforcement-learning
  - ppo
  - pacman
  - dgx-spark
pipeline_tag: reinforcement-learning
---

# Pac-Man PPO — trained on a clean-room engine (DGX Spark)

![Gameplay — the clean-room engine the PPO trains on](Screenshot-gameplay.png)

![Ghost-target overlay — press T in game](Screenshot-Targeting-Player.png)

In the game, press **T** to toggle this ghost-target overlay — each ghost draws a line to its live target tile.

A PPO agent (Stable-Baselines3) trained to play a clean-room Pac-Man
implementation whose ghost AI follows the arcade rules from *The Pac-Man
Dossier* — per-ghost target tiles, junction-only decisions, no reversing,
scatter/chase waves, seeded-PRNG frightened mode, dot-counter house exits,
Cruise Elroy. No Namco ROM, sprites, or sounds anywhere in this project.

## Results (deterministic benchmark, 3 full games, 180s cap, seeds 100-102)

| Agent | Avg score | Avg dots / 242 | Notes |
|---|---|---|---|
| Random | 733 | 72 | game over x3 |
| Search v1 (lookahead) | 3,430 | 240 | |
| Search v2 (deeper search) | 3,640 | 241 | 2 level clears |
| PPO v1 (1-life episodes) | 1,670 | 128 | see finding below |
| PPO v2 (full-game episodes) | 2,250 | 169 | 4M steps, DGX Spark; full-game eval avg 1,803 |

**Finding worth stealing:** v1 ended every training episode at death, so
the policy only ever saw fresh-board first-life states — its full-game
score (1,670) almost exactly equalled its single-life score (1,643):
lives 2-3 were out of distribution and contributed ~nothing. v2 trains on
full 3-life games (death = -10, play continues).

## Training

- Hardware: NVIDIA DGX Spark (GB10), ~4,300 env steps/s, 4M steps in ~16 min
- Env: custom Gymnasium wrapper, 57-float observation, 4 discrete actions
- Reward: score/10, -10 per death, +20 level clear, -0.01 per step
- PPO: MlpPolicy 256x256, lr 3e-4, n_steps 1024, batch 256, gamma 0.99, ent 0.01

## Use

    from stable_baselines3 import PPO
    model = PPO.load("ppo_pacman.zip")   # with the pacman-ai repo's pacman/ package

Code, engine, agents, benchmark: https://github.com/assix/pacman-ai
