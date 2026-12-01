"""
AI players for the clean-room Pac-Man engine.

SearchAgent v2 (option A, smarter): commit-and-grade search, deepened.
At each decision it tries every first move and simulates the *actual*
engine forward 0.9s with that move held (ghosts predicted by the faithful
algorithm itself), then grades: points scored, death penalty, closest
ghost approach over the whole trajectory, end-position dot progress /
ghost safety / escape-route count, fruit routing. Precomputed all-pairs
tile distances (BFS once at import) replace per-candidate BFS, which is
what affords the deeper horizon. In frightened mode the safety terms
flip and ghosts become prey.
Note (measured, see benchmark.py): heuristic steering *inside* the
simulation played worse -- the commit-and-grade core is what works.

LegacySearchAgent: the v1 agent (same core, 0.55s horizon, end-state
shaping only, fresh BFS per candidate) -- kept for comparison.
RandomAgent: uniform-random baseline.
"""
import copy
import math
import random
from collections import deque

from .engine import DIRS, MAZE, W, H, HOUSE_TILES, is_wall

WALKABLE = [(x, y) for y in range(H) for x in range(W)
            if MAZE[y][x] not in "#-" and (x, y) not in HOUSE_TILES]


def _bfs_distances(start):
    dist = {start: 0}
    dq = deque([start])
    while dq:
        x, y = dq.popleft()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if ny == 14:
                nx %= W
            if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in dist \
                    and MAZE[ny][nx] not in "#-" and (nx, ny) not in HOUSE_TILES:
                dist[(nx, ny)] = dist[(x, y)] + 1
                dq.append((nx, ny))
    return dist


# All-pairs tile distances + per-tile exit counts, computed once.
TILE_DIST = {t: _bfs_distances(t) for t in WALKABLE}
TILE_DEGREE = {t: sum(1 for d in DIRS
                      if (t[0] + d[0], t[1] + d[1]) in TILE_DIST[t] or
                      (t[1] == 14 and d in ((1, 0), (-1, 0)))) for t in WALKABLE}
INF = 99


def tile_dist(a, b):
    if a == b:
        return 0
    da = TILE_DIST.get(a)
    if da is None:
        return INF
    return da.get(b, INF)


class RandomAgent:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self._n = 0

    def decide(self, game):
        self._n += 1
        if self._n % 20 == 0:
            return self.rng.choice(DIRS)
        return game.pac_dir


# --------------------------------------------------------------------- v1
class LegacySearchAgent:
    """v1: one fixed first move per candidate, 0.55s flat sim, end shaping."""

    def __init__(self, horizon=0.55, dt=1 / 30):
        self.horizon, self.dt = horizon, dt
        self._cached_dir, self._cache_steps = None, 0

    def decide(self, game):
        self._cache_steps += 1
        at_center = abs(game.pac_x - round(game.pac_x)) < 1e-6 and \
            abs(game.pac_y - round(game.pac_y)) < 1e-6
        if self._cached_dir is not None and not at_center and self._cache_steps < 4:
            return self._cached_dir
        self._cache_steps = 0
        best_dir, best_val = game.pac_dir, None
        for d in DIRS:
            val = self._simulate(game, d)
            if best_val is None or val > best_val:
                best_dir, best_val = d, val
        self._cached_dir = best_dir
        return best_dir

    def _simulate(self, game, first_dir):
        sim = copy.deepcopy(game)
        sim.ready_clock = 0.0
        sim.pac_want = first_dir
        start_score, start_lives = sim.score, sim.lives
        died = False
        for _ in range(int(self.horizon / self.dt)):
            sim.step(self.dt)
            if sim.lives < start_lives or sim.game_over:
                died = True
                break
            if sim.level_clear:
                break
        value = (sim.score - start_score) * 1.0
        if died:
            return value - 1500.0
        pac_tile = (int(round(sim.pac_x)), int(round(sim.pac_y)))
        dists = _bfs_distances(pac_tile)
        remaining = sim.dots | sim.powers
        if remaining:
            value -= 2.0 * min((dists.get(t, 60) for t in remaining), default=60)
        active = [g for g in sim.ghosts if g.state == "active"]
        if active:
            gd = min(math.hypot(g.x - sim.pac_x, g.y - sim.pac_y) for g in active)
            if sim.frightened:
                value += max(0.0, 6.0 - gd) * 8.0
            else:
                value += min(gd, 6.0) * 6.0
                if gd < 1.2:
                    value -= 250.0
        if sim.fruit_active:
            value -= 1.0 * dists.get(sim.fruit_tile, 60)
        return value


# --------------------------------------------------------------------- v2
class SearchAgent:
    """v2: deeper search on the v1-proven core.

    Diagnosis that shaped v2 (from benchmarks): v1's strength is that it
    *commits* to a first move and lets the real engine play it out, then
    grades the end position. A fancier heuristic steering inside the rollout
    played measurably worse (corner deaths, dot progress stalled). So v2
    keeps the commit-and-grade core and deepens it:
      * horizon 0.55s -> 0.9s (sees further into ghost traps)
      * trajectory danger: the closest a ghost gets during the WHOLE
        simulated run is penalised, not just the end distance
      * trap-aware end position: ending in a low-exit tile scores less
      * precomputed tile distances (TILE_DIST) instead of a fresh BFS per
        candidate -- same values, much faster, which is what affords the
        deeper horizon at the same re-plan rate (every few frames)
    """

    def __init__(self, horizon=0.9, dt=1 / 30):
        self.horizon, self.dt = horizon, dt
        self._cached_dir, self._cache_steps = None, 0

    def decide(self, game):
        self._cache_steps += 1
        at_center = abs(game.pac_x - round(game.pac_x)) < 1e-6 and \
            abs(game.pac_y - round(game.pac_y)) < 1e-6
        if self._cached_dir is not None and not at_center and self._cache_steps < 4:
            return self._cached_dir
        self._cache_steps = 0
        best_dir, best_val = game.pac_dir, None
        for d in DIRS:
            val = self._simulate(game, d)
            if best_val is None or val > best_val:
                best_dir, best_val = d, val
        self._cached_dir = best_dir
        return best_dir

    def _simulate(self, game, first_dir):
        sim = copy.deepcopy(game)
        sim.ready_clock = 0.0
        sim.pac_want = first_dir
        start_score, start_lives = sim.score, sim.lives
        died = False
        traj_min = 99.0
        for _ in range(int(self.horizon / self.dt)):
            sim.step(self.dt)
            if sim.lives < start_lives or sim.game_over:
                died = True
                break
            if sim.level_clear:
                break
            if not sim.frightened:
                for g in sim.ghosts:
                    if g.state == "active":
                        traj_min = min(traj_min, math.hypot(g.x - sim.pac_x, g.y - sim.pac_y))
        value = (sim.score - start_score) * 1.0
        if died:
            return value - 1500.0
        if traj_min < 1.5:
            value -= (1.5 - traj_min) * 100.0
        pac_tile = (int(round(sim.pac_x)), int(round(sim.pac_y)))
        remaining = sim.dots | sim.powers
        if remaining:
            value -= 2.0 * min(tile_dist(pac_tile, t) for t in remaining)
        active = [g for g in sim.ghosts if g.state == "active"]
        if active:
            gd = min(math.hypot(g.x - sim.pac_x, g.y - sim.pac_y) for g in active)
            if sim.frightened:
                value += max(0.0, 6.0 - gd) * 8.0
            else:
                value += min(gd, 6.0) * 6.0
                if gd < 1.2:
                    value -= 250.0
        value += TILE_DEGREE.get(pac_tile, 2) * 2.0   # trap-aware end position
        if sim.fruit_active:
            value -= 1.0 * tile_dist(pac_tile, sim.fruit_tile)
        return value
