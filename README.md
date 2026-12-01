# Pac-Man — clean-room build with faithful ghost AI

Pac-Man AI project: a playable Pac-Man whose ghosts use the
**actual arcade algorithm** (from The Pac-Man Dossier / disassembly), built
clean-room in Python.

![Pacman gameplay screenshot](Screenshot-gameplay.png)

![Ghost-target overlay — press T in game](Screenshot-Targeting-Player.png)

Press **T** in game to toggle the ghost-target overlay: every ghost draws a line to its current target tile. Above, in CHASE mode, Blinky's line lands exactly on Pac-Man (his target is Pac-Man's tile), Pinky's marker sits ahead of Pac-Man, and Inky's target is computed from Blinky's position.

## The algorithm (what makes it "proper")

- Each ghost has **one target tile**. At a junction it picks the legal exit
  (never a reversal) whose next tile is closest in squared distance to that
  target. No pathfinding. Tie-break: **up, left, down, right**.
- **Blinky** targets Pac-Man's tile. **Pinky** 4 tiles ahead (with the arcade
  UP overflow bug: 4 up *and* 4 left — toggle `Game(up_bug=False)`).
  **Inky** doubles the vector from Blinky through the tile 2 ahead of Pac-Man.
  **Clyde** targets Pac-Man beyond 8 tiles, his scatter corner within 8.
- **Scatter/Chase** alternate on the Level-1 schedule (7/20/7/20/5/20/5/∞);
  mode changes and entering Frightened force a reversal — leaving Frightened
  does **not**.
- **Frightened** ghosts pick **pseudo-random** turns (seeded PRNG) — they do
  *not* flee or invert targeting (a common myth in explainer videos).
- Plus: scatter corners, no-up zones, tunnel slowdown, Cruise Elroy,
  dot-counter ghost-house exits (Pinky 0 / Inky 30 / Clyde 60 on Level 1)
  with the no-dot fallback timer, eyes returning to the house after being
  eaten, fruit at 70/170 dots, and Pac-Man's 1-frame dot pause.

## Run it

```bash
unzip pacman-ai.zip && cd pacman-ai
python3 -m pip install -r requirements.txt   # or: sudo apt install python3-pygame
python3 pacman.py
```
![Pacman gameplay_targeting screenshot](Screenshot-Targeting-Player.png)


Keys: **Arrows/WASD** move · **P** pause · **Q** quit · **R** reset (fresh game;
next level after a clear) · **A** AI player on/off · **T** debug overlay (shows
each ghost's live target tile + line — the best way to *see* the algorithm) ·
**-/+** speed (default 0.65x)

## Tests

```bash
python3 tests/test_ghosts.py     # no pytest needed
# or: python3 -m pytest tests/ -q
```

Tests cover each ghost's targeting (including both UP-bug cases), Clyde's
8-tile switch, no-reversal, frightened-as-PRNG, maze dot reachability, and a
30-second headless simulation.

## Layout

- `pacman/engine.py` — pure game logic, no pygame (this is what the AI/ML
  agents will drive: `Game.step(dt)`, state is plain attributes)
- `pacman.py` — pygame front-end, all art drawn from primitives
- `tests/test_ghosts.py` — algorithm tests

## AI player

Press **A** in game: a search agent plays Pac-Man. Every decision it
simulates the real engine forward for each first move (so ghost behaviour
is predicted by the faithful algorithm itself) and grades the outcome.
v2 deepens v1: horizon 0.55s → 0.9s, the closest ghost approach over the
*whole* simulated trajectory is penalised (not just the end distance),
end positions in low-exit trap tiles score less, and precomputed
all-pairs tile distances replace per-candidate BFS. In frightened mode
it hunts ghosts. Measured honestly: a fancier version with heuristic
steering inside the simulation played *worse* (corner deaths) and was
rejected — the benchmarks below are the shipped algorithm.

Headless benchmarks (`python3 benchmark.py <seconds> <games>`):

| agent | 60s games x3 | 180s games x3 |
|---|---|---|
| random | avg 657 pts, 64 dots | avg 733 pts, 72 dots, game over x3 |
| search v1 | avg 2,073 pts, 178 dots | avg 3,430 pts, 240 dots, 1 clear |
| **search v2** | **avg 2,267 pts**, 149 dots | **avg 3,640 pts, 241 dots, 2 clears, no game over** |

Code: `pacman/agents.py` (`SearchAgent` = v2, `LegacySearchAgent` = v1).

## RL player

PPO (Stable-Baselines3) on a Gymnasium wrapper of this same engine.

- `pacman/rl_common.py` — shared core, pure NumPy: a 57-float observation
  (Pac-Man, all 4 ghosts with states/directions, nearest dot / energizer,
  mode, frightened timer, fruit) and `Stepper`, the episode runner
  (reward = score/10, -10 and episode ends on death, +20 on level clear).
- `pacman/env.py` — thin Gymnasium wrapper over `Stepper`.
- `train_ppo.py` — training (MLP 256x256, 8 parallel envs by default).
- `eval_ppo.py` — headless 1-life episode evaluation of a trained model.
- In game: press **L** to let the trained PPO model play (needs
  `models/ppo_pacman.zip`); **A** is the search agent.

### On the DGX Spark (aarch64 / GB10)

```bash
cd ~/Devops/Pacman-AI
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python3 -m pip install -r requirements.txt -r requirements-rl.txt
python3 tests/test_ghosts.py && python3 tests/test_rl.py
python3 train_ppo.py --smoke     # 8k steps: verifies the whole pipeline
python3 train_ppo.py             # full run: 1M steps, checkpoints in models/
python3 eval_ppo.py              # how good is it? (1-life episodes)
```

## Tournament results (deterministic: 3 full games, 180s cap, seeds 100-102)

| Agent | Avg score | Avg dots / 242 | End |
|---|---|---|---|
| Random | 733 | 72 | game over x3 |
| Search v1 (lookahead) | 3,430 | 240 | |
| Search v2 (deeper search) | 3,640 | 241 | 2 level clears |
| PPO v1 (1-life training episodes) | 1,670 | 128 | game over x3 |
| PPO v2 (full-game training episodes) | 2,250 | 169 | game over x3 |

Reproduce: `python3 benchmark.py 180 3` — the benchmark is deterministic,
so these numbers reproduce exactly on any machine.

**The interesting finding:** PPO v1's training episodes ended at death, so
the policy only ever saw fresh-board first-life states — its full-game
score (1,670) almost exactly equalled its single-life score (1,643);
lives 2-3 were out of distribution. Retraining on full-game episodes
(death = -10, play continues) lifted the tournament score to 2,250
(+35%) and dots to 169. The search agents still win — they play with a
perfect simulator of the true engine; the PPO is a reactive MLP over a
57-float observation. Closing that gap (more steps, richer observations,
or search-distillation) is the open problem this repo leaves on the table.

## Published

- Code: https://github.com/assix/pacman-ai
- Model: https://huggingface.co/assix-research/pacman-ai-ppo
