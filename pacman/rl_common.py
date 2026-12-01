"""
RL core shared by training (Gymnasium env) and by the in-game RL agent.

Pure NumPy + engine only -- no gymnasium / torch needed here, so this file
is fully testable anywhere. The Gymnasium env in env.py is a thin wrapper
over Stepper; the game-side agent in rl_agent.py uses observe() directly.

Observation (57 floats, all roughly in [-1, 1] or [0, 1]):
  [0:2]   Pac-Man tile x/27, y/30
  [2:6]   Pac-Man direction one-hot (UP, LEFT, DOWN, RIGHT)
  [6]     frightened time remaining / 6s
  [7]     1 if mode == scatter else 0
  [8]     dots remaining fraction
  [9]     fruit active
  per ghost (blinky, pinky, inky, clyde), 10 each, [10:50]:
          dx/27, dy/30 (ghost - pac, tiles), euclidean dist / 35,
          is_active, is_eyes, is_in_house, direction one-hot (4)
  [50:53] nearest dot: dx/27, dy/30, tile-dist / 40
  [53:57] nearest power pellet: dx/27, dy/30, tile-dist / 40, exists

Actions: 0=UP 1=LEFT 2=DOWN 3=RIGHT (same order as engine.DIRS).
Reward: score delta / 10, -10 per death, +20 on level clear,
        -0.01 per step. Episodes are FULL GAMES (up to 3 lives):
        a death costs 10 but does not end the episode -- v1 of this
        Stepper ended episodes at death, which trained a policy that
        only ever saw fresh-board first-life states and collapsed on
        lives 2-3 of a real game (tournament: 1,670 total).
One env step = 1/15s of game time.
"""
import numpy as np

from .engine import Game, DIRS, W, H
from .agents import tile_dist

ACTIONS = DIRS
OBS_DIM = 57
GHOST_ORDER = ("blinky", "pinky", "inky", "clyde")


def _onehot(d):
    return [1.0 if d == dd else 0.0 for dd in DIRS]


def _nearest(pac_tile, targets):
    if not targets:
        return None, None
    best = min(targets, key=lambda t: tile_dist(pac_tile, t))
    return best, tile_dist(pac_tile, best)


def observe(game):
    pac_tile = (int(round(game.pac_x)), int(round(game.pac_y)))
    obs = [game.pac_x / (W - 1), game.pac_y / (H - 1)]
    obs += _onehot(game.pac_dir)
    obs.append(min(game.fright_clock, 6.0) / 6.0 if game.frightened else 0.0)
    obs.append(1.0 if (not game.frightened and game.mode == "scatter") else 0.0)
    obs.append((len(game.dots) + len(game.powers)) / max(game.total_dots, 1))
    obs.append(1.0 if game.fruit_active else 0.0)
    for name in GHOST_ORDER:
        g = game.ghost(name)
        dx = (g.x - game.pac_x) / (W - 1)
        dy = (g.y - game.pac_y) / (H - 1)
        dist = ((g.x - game.pac_x) ** 2 + (g.y - game.pac_y) ** 2) ** 0.5 / 35.0
        obs += [dx, dy, dist,
                1.0 if g.state == "active" else 0.0,
                1.0 if g.state in ("eyes", "entering") else 0.0,
                1.0 if g.state in ("house", "leaving") else 0.0]
        obs += _onehot(g.direction)
    nd, ndd = _nearest(pac_tile, game.dots | game.powers)
    if nd is None:
        obs += [0.0, 0.0, 1.0]
    else:
        obs += [(nd[0] - pac_tile[0]) / (W - 1), (nd[1] - pac_tile[1]) / (H - 1), ndd / 40.0]
    npow, npowd = _nearest(pac_tile, game.powers)
    if npow is None:
        obs += [0.0, 0.0, 1.0, 0.0]
    else:
        obs += [(npow[0] - pac_tile[0]) / (W - 1), (npow[1] - pac_tile[1]) / (H - 1),
                npowd / 40.0, 1.0]
    arr = np.asarray(obs, dtype=np.float32)
    assert arr.shape == (OBS_DIM,), f"obs shape {arr.shape} != ({OBS_DIM},)"
    return arr


class Stepper:
    """One RL episode over the engine. No gymnasium needed."""

    def __init__(self, dt=1 / 15, max_steps=2700, speed_scale=0.65, seed=0):
        self.dt, self.max_steps = dt, max_steps
        self.speed_scale, self.seed = speed_scale, seed
        self.game = None
        self.steps = 0
        self._prev_score, self._prev_lives = 0, 3

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.game = Game(seed=self.seed, speed_scale=self.speed_scale)
        self.game.ready_clock = 0.0
        self.steps = 0
        self._prev_score, self._prev_lives = self.game.score, self.game.lives
        return observe(self.game)

    def step(self, action):
        g = self.game
        g.pac_want = ACTIONS[int(action)]
        g.step(self.dt)
        self.steps += 1
        reward = (g.score - self._prev_score) / 10.0 - 0.01
        self._prev_score = g.score
        done, truncated = False, False
        if g.lives < self._prev_lives:
            reward -= 10.0          # death costs, but the game (episode) goes on
        self._prev_lives = g.lives
        if g.level_clear:
            reward += 20.0
            done = True
        if g.game_over:
            done = True
        if self.steps >= self.max_steps:
            truncated = True
        info = {"score": g.score,
                "dots_eaten": g.total_dots - len(g.dots) - len(g.powers),
                "lives": g.lives, "level_clear": g.level_clear}
        return observe(g), reward, done, truncated, info
