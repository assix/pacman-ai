#!/usr/bin/env bash
# Pac-Man AI publish fix-up: GitHub cleanup + HF upload + screenshot.
# Idempotent -- safe to run more than once. Run: bash publish_fix.sh
set -u
cd ~/Devops/Pacman-AI || { echo "PROJECT DIR NOT FOUND"; exit 1; }
echo "== in $(pwd)"

echo "== 1. .gitignore + untrack checkpoints/pycache/smoke model"
printf '__pycache__/\n*.pyc\nmodels/checkpoints/\n.venv/\n' > .gitignore
git rm -r --cached --ignore-unmatch models/checkpoints models/ppo_smoke.zip pacman/__pycache__ tests/__pycache__ >/dev/null 2>&1
echo "done"

echo "== 2. HF model card (with screenshot line, correct repo name)"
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
echo "card written: $(wc -l < publish/HF_MODEL_CARD.md) lines"

echo "== 3. README: HF name + screenshot (each only if missing)"
sed -i 's#assix-research/pacman-ppo#assix-research/pacman-ai-ppo#g' README.md
grep -q "Screenshot-gameplay" README.md || sed -i '1a\\n![Gameplay — running on the DGX Spark](Screenshot-gameplay.png)' README.md
echo "done"

echo "== 4. GitHub: stage, commit (if changes), push"
git add -A
git status --short | head -30
if git diff --cached --quiet; then
  echo "nothing new to commit"
else
  git -c user.name="Anthony Assi" -c user.email="assix@users.noreply.github.com" \
      commit -m "Drop checkpoints/pycache; add HF model card + gameplay screenshot; HF name pacman-ai-ppo"
  git push
fi

echo "== 5. Hugging Face: stage files and upload"
unset HF_TOKEN
rm -rf ~/hf-pacman && mkdir -p ~/hf-pacman
cp publish/HF_MODEL_CARD.md ~/hf-pacman/README.md
cp models/ppo_pacman.zip models/ppo_pacman_1life.zip ~/hf-pacman/
cp Screenshot-gameplay.png ~/hf-pacman/
ls -la ~/hf-pacman
hf upload assix-research/pacman-ai-ppo ~/hf-pacman . --repo-type model

echo "== ALL DONE =="

