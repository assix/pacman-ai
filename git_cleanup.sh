#!/usr/bin/env bash
# GitHub-only cleanup v2: remove checkpoints/smoke/pycache from the repo,
# land publish/HF_MODEL_CARD.md, commit + push, then PROVE it with ls-tree.
# Nothing is silenced this time. Run: bash git_cleanup.sh
set -u
cd ~/Devops/Pacman-AI || { echo "PROJECT DIR NOT FOUND"; exit 1; }
echo "== in $(pwd)"

echo "== .gitignore in place:"
printf '__pycache__/\n*.pyc\nmodels/checkpoints/\n.venv/\n' > .gitignore
cat .gitignore

echo "== model card into publish/ (rewritten, idempotent)"
mkdir -p publish
cat > publish/HF_MODEL_CARD.md <<'CARDEOF'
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
CARDEOF

echo "== untrack checkpoints / smoke model / pycache (errors visible)"
git rm -r --cached models/checkpoints
git rm --cached models/ppo_smoke.zip
git rm -r --cached --ignore-unmatch pacman/__pycache__ tests/__pycache__

echo "== stage + status"
git add -A
git status --short | head -50

echo "== commit + push"
if git diff --cached --quiet; then
  echo "nothing new to commit"
else
  git -c user.name="Anthony Assi" -c user.email="assix@users.noreply.github.com" \
      commit -m "Remove checkpoints and smoke model from repo; add publish/ model card"
  git push
fi

echo "== PROOF: what HEAD now contains"
echo "-- root:"
git ls-tree HEAD --name-only
echo "-- models/:"
git ls-tree HEAD --name-only models/
echo "== CLEANUP DONE =="
