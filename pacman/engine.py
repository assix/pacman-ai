"""
Clean-room Pac-Man engine with faithful (arcade-documented) ghost behaviour.

No Namco ROM, sprites, sounds or assets. The maze layout is a functional
28x31 tile grid; all rendering is drawn from primitives by pacman.py.

Ghost rules implemented (source: The Pac-Man Dossier / arcade disassembly):
  * One target tile per ghost. At a tile centre a ghost picks, among legal
    exits (never a reversal), the next tile with the smallest squared
    Euclidean distance to its target. No pathfinding / BFS / A*.
  * Tie-break priority: UP, LEFT, DOWN, RIGHT.
  * Chase targets:
      Blinky: Pac-Man's tile
      Pinky : 4 tiles ahead of Pac-Man (UP bug: 4 up AND 4 left)
      Inky  : pivot = 2 tiles ahead of Pac-Man (same UP bug on the pivot),
              target = pivot + (pivot - Blinky)   [vector doubled]
      Clyde : Pac-Man's tile if Euclidean distance > 8 tiles,
              else his scatter corner
  * Scatter targets: fixed corners.
  * Modes alternate Scatter/Chase on a per-level schedule. Entering
    Scatter/Chase (from each other) and entering Frightened force a reversal.
    Leaving Frightened does NOT force a reversal.
  * Frightened: pseudo-random direction at each junction (seeded PRNG),
    ghosts slow down, Pac-Man can eat them (200/400/800/1600 chain).
  * Eaten ghosts become Eyes, target the ghost-house door, then revive.
  * Ghost-house exit by dot counters (level 1: Pinky 0, Inky 30, Clyde 60),
    with a no-dot-eaten fallback timer, as in the arcade.
  * No-up zones: ghosts may not choose UP at the marked tiles (normal modes).
  * Tunnel: ghosts slow down on the tunnel row.
  * Cruise Elroy: Blinky speeds up (2 steps) as dots run out.
  * Pac-Man pauses briefly per dot eaten (1 frame dot / 3 frames energizer,
    modelled here as a short speed dip timer).
"""
import math
import random
from dataclasses import dataclass, field

UP = (0, -1)
LEFT = (-1, 0)
DOWN = (0, 1)
RIGHT = (1, 0)
DIRS = [UP, LEFT, DOWN, RIGHT]          # tie-break priority order
DIR_NAMES = {UP: "up", LEFT: "left", DOWN: "down", RIGHT: "right"}

MAZE = [
    "############################",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#o####.#####.##.#####.####o#",
    "#.####.#####.##.#####.####.#",
    "#..........................#",
    "#.####.##.########.##.####.#",
    "#.####.##.########.##.####.#",
    "#......##....##....##......#",
    "######.##### ## #####.######",
    "######.##### ## #####.######",
    "######.##          ##.######",
    "######.## ###--### ##.######",
    "######.## #      # ##.######",
    "          #      #          ",
    "######.## #      # ##.######",
    "######.## ######## ##.######",
    "######.##          ##.######",
    "######.## ######## ##.######",
    "######.## ######## ##.######",
    "#............##............#",
    "#.####.#####.##.#####.####.#",
    "#.####.#####.##.#####.####.#",
    "#o..##.......  .......##..o#",
    "###.##.##.########.##.##.###",
    "###.##.##.########.##.##.###",
    "#......##....##....##......#",
    "#.##########.##.##########.#",
    "#.##########.##.##########.#",
    "#..........................#",
    "############################",
]
W = len(MAZE[0])
H = len(MAZE)
WALL = "#"
DOOR = "-"
HOUSE_TILES = {(x, y) for y in (13, 14, 15) for x in range(11, 17)}
DOOR_TILES = {(13, 12), (14, 12)}
DOOR_FRONT = (13, 11)                    # tile just above the door
NO_UP_TILES = {(12, 11), (15, 11), (12, 17), (15, 17)}
TUNNEL_ROW = 14

# Level 1 Scatter/Chase schedule (seconds); later levels shorten scatter
# and frightened time -- see level_config().
SCHEDULE_L1 = [("scatter", 7), ("chase", 20), ("scatter", 7), ("chase", 20),
               ("scatter", 5), ("chase", 20), ("scatter", 5), ("chase", float("inf"))]

SCATTER_TARGET = {"blinky": (25, 0), "pinky": (2, 0), "inky": (27, 30), "clyde": (0, 30)}
HOUSE_POS = {"inky": (11, 14), "pinky": (13, 14), "clyde": (15, 14)}
DOT_LIMIT_L1 = {"pinky": 0, "inky": 30, "clyde": 60}
FRUIT_SCORES = [100, 300, 500, 700, 1000, 2000, 3000, 5000]


def level_config(level):
    if level == 1:
        return dict(fright=6.0, pac=0.80, pac_fright=0.90, ghost=0.75,
                    ghost_fright=0.50, tunnel=0.40, dot_limits=dict(DOT_LIMIT_L1),
                    schedule=SCHEDULE_L1)
    if level <= 4:
        sched = [("scatter", 7), ("chase", 20), ("scatter", 7), ("chase", 20),
                 ("scatter", 5), ("chase", 1033), ("scatter", 1 / 60), ("chase", float("inf"))]
        return dict(fright=max(1.0, 5.0 - level), pac=0.90, pac_fright=0.95, ghost=0.85,
                    ghost_fright=0.55, tunnel=0.45,
                    dot_limits={"pinky": 0, "inky": 0, "clyde": 50 if level == 2 else 0},
                    schedule=sched)
    sched = [("scatter", 5), ("chase", 20), ("scatter", 5), ("chase", 20),
             ("scatter", 5), ("chase", 1037), ("scatter", 1 / 60), ("chase", float("inf"))]
    return dict(fright=0.0 if level >= 21 else max(0.5, 3.0 - level * 0.2),
                pac=1.00 if level < 21 else 0.90, pac_fright=1.00, ghost=0.95,
                ghost_fright=0.60, tunnel=0.50,
                dot_limits={"pinky": 0, "inky": 0, "clyde": 0}, schedule=sched)


def is_wall(x, y, for_ghost=False, ghost_state=None):
    if y == TUNNEL_ROW and (x < 0 or x >= W):
        return False
    if not (0 <= x < W and 0 <= y < H):
        return True
    ch = MAZE[y][x]
    if ch == WALL:
        return True
    if ch == DOOR:
        # Only a leaving / entering (eyes) ghost may pass the door.
        return not (for_ghost and ghost_state in ("leaving", "entering"))
    if (x, y) in HOUSE_TILES:
        return not (for_ghost and ghost_state in ("house", "leaving", "entering"))
    return False


def offset_ahead(tile, direction, n, up_bug=True):
    """Tile n ahead of `tile` facing `direction`, with the arcade UP overflow bug."""
    x, y = tile
    dx, dy = direction
    if up_bug and direction == UP:
        return (x - n, y - n)
    return (x + dx * n, y + dy * n)


def chase_target(name, pac_tile, pac_dir, blinky_tile, ghost_tile, up_bug=True):
    if name == "blinky":
        return pac_tile
    if name == "pinky":
        return offset_ahead(pac_tile, pac_dir, 4, up_bug)
    if name == "inky":
        pivot = offset_ahead(pac_tile, pac_dir, 2, up_bug)
        return (2 * pivot[0] - blinky_tile[0], 2 * pivot[1] - blinky_tile[1])
    if name == "clyde":
        d = math.hypot(ghost_tile[0] - pac_tile[0], ghost_tile[1] - pac_tile[1])
        return pac_tile if d > 8 else SCATTER_TARGET["clyde"]
    raise ValueError(name)


def choose_direction(tile, current_dir, target, rng=None, frightened=False,
                     ghost_state="active"):
    """The whole ghost 'brain': greedy argmin over legal exits at a junction."""
    options = []
    for d in DIRS:  # already in tie-break priority order
        if current_dir is not None and d == (-current_dir[0], -current_dir[1]):
            continue  # reversing is forbidden
        nx, ny = tile[0] + d[0], tile[1] + d[1]
        if ghost_state == "active" and d == UP and tile in NO_UP_TILES:
            continue
        if is_wall(nx, ny, for_ghost=True, ghost_state=ghost_state):
            continue
        options.append(d)
    if not options:
        return (-current_dir[0], -current_dir[1]) if current_dir else UP
    if frightened:
        return rng.choice(options)
    best, best_d2 = None, None
    for d in options:
        nx, ny = tile[0] + d[0], tile[1] + d[1]
        d2 = (target[0] - nx) ** 2 + (target[1] - ny) ** 2
        if best_d2 is None or d2 < best_d2:   # strict <: first (priority) wins ties
            best, best_d2 = d, d2
    return best


@dataclass
class Ghost:
    name: str
    color: tuple
    x: float
    y: float
    direction: tuple = LEFT
    state: str = "active"       # house | leaving | active | eyes | entering
    dot_counter: int = 0
    counter_active: bool = False
    house_timer: float = 0.0
    wp_index: int = 0

    @property
    def tile(self):
        return (int(round(self.x)), int(round(self.y)))


@dataclass
class Game:
    seed: int = 12345
    up_bug: bool = True
    speed_scale: float = 0.65  # global pace: 1.0 = original build, 0.65 = Anthony's chosen pace (play tests 2026-11-29: 1.0 too fast, 0.7 a little fast, 0.6 -> settled 0.65)
    rng: random.Random = field(init=False)
    level: int = 1
    score: int = 0
    lives: int = 3
    dots: set = field(default_factory=set)
    powers: set = field(default_factory=set)
    total_dots: int = 0
    pac_x: float = 13.0
    pac_y: float = 23.0
    pac_dir: tuple = LEFT
    pac_want: tuple = LEFT
    ghosts: list = field(default_factory=list)
    mode_index: int = 0
    mode_clock: float = 0.0
    fright_clock: float = 0.0
    ghost_chain: int = 0
    dots_since_death_global: int = 0
    no_dot_clock: float = 0.0
    use_global_counter: bool = False
    fruit_tile: tuple = (13, 17)
    fruit_clock: float = 0.0
    fruit_active: bool = False
    game_over: bool = False
    level_clear: bool = False
    ready_clock: float = 1.5
    death_clock: float = 0.0
    pac_pause: float = 0.0        # dot-eating frame pause
    events: list = field(default_factory=list)

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self._load_dots()
        self.reset_positions()

    # ------------------------------------------------------------- setup
    def _load_dots(self):
        self.dots, self.powers = set(), set()
        for y, row in enumerate(MAZE):
            for x, ch in enumerate(row):
                if ch == ".":
                    self.dots.add((x, y))
                elif ch == "o":
                    self.powers.add((x, y))
        self.total_dots = len(self.dots) + len(self.powers)

    def cfg(self):
        return level_config(self.level)

    @property
    def mode(self):
        return self.cfg()["schedule"][self.mode_index][0]

    @property
    def frightened(self):
        return self.fright_clock > 0

    def reset_positions(self):
        self.pac_x, self.pac_y = 13.0, 23.0
        self.pac_dir = self.pac_want = LEFT
        cols = {"blinky": (255, 60, 50), "pinky": (255, 150, 200),
                "inky": (60, 220, 255), "clyde": (255, 170, 60)}
        self.ghosts = [Ghost("blinky", cols["blinky"], 13.0, 11.0, LEFT, "active")]
        order = ["pinky", "inky", "clyde"]
        for i, n in enumerate(order):
            hx, hy = HOUSE_POS[n]
            self.ghosts.append(Ghost(n, cols[n], float(hx), float(hy), UP, "house",
                                     counter_active=(n == "pinky")))
        self.mode_index, self.mode_clock = 0, 0.0
        self.fright_clock, self.ghost_chain = 0.0, 0
        self.no_dot_clock = 0.0
        self.fruit_active, self.fruit_clock = False, 0.0
        self.ready_clock = 1.5
        self.death_clock = 0.0

    def ghost(self, name):
        return next(g for g in self.ghosts if g.name == name)

    # ------------------------------------------------------------- targets
    def ghost_target(self, g):
        if g.state == "eyes" or g.state == "entering":
            return DOOR_FRONT
        if self.frightened:
            return g.tile  # unused; frightened picks PRNG direction
        if self.mode == "scatter":
            return SCATTER_TARGET[g.name]
        blinky = self.ghost("blinky")
        return chase_target(g.name, (int(round(self.pac_x)), int(round(self.pac_y))),
                            self.pac_dir, blinky.tile, g.tile, self.up_bug)

    # ------------------------------------------------------------- house
    def _preferred_house_ghost(self):
        for n in ("pinky", "inky", "clyde"):
            g = self.ghost(n)
            if g.state == "house":
                return g
        return None

    def _on_dot_eaten(self):
        self.no_dot_clock = 0.0
        if self.use_global_counter:
            self.dots_since_death_global += 1
            g = self._preferred_house_ghost()
            if g is not None:
                limit = {("pinky"): 7, ("inky"): 17, ("clyde"): 32}[g.name]
                if self.dots_since_death_global >= limit:
                    g.state = "leaving"
                    self.dots_since_death_global = 0
            return
        g = self._preferred_house_ghost()
        if g is not None and g.counter_active:
            g.dot_counter += 1
            if g.dot_counter >= self.cfg()["dot_limits"][g.name]:
                g.state = "leaving"
                g.counter_active = False
                nxt = self._preferred_house_ghost()
                if nxt is not None:
                    nxt.counter_active = True

    # ------------------------------------------------------------- main step
    def step(self, dt):
        if self.game_over or self.level_clear:
            return
        if self.ready_clock > 0:
            self.ready_clock -= dt
            return
        if self.death_clock > 0:
            self.death_clock -= dt
            if self.death_clock <= 0:
                if self.lives <= 0:
                    self.game_over = True
                else:
                    self.use_global_counter = True
                    self.dots_since_death_global = 0
                    self.reset_positions()
            return

        cfg = self.cfg()
        # --- mode schedule (paused while frightened, as in the arcade)
        if not self.frightened:
            self.mode_clock += dt
            sched = cfg["schedule"]
            if self.mode_index < len(sched) - 1 and self.mode_clock >= sched[self.mode_index][1]:
                self.mode_index += 1
                self.mode_clock = 0.0
                self._force_reverse()
        else:
            self.fright_clock -= dt
            if self.fright_clock <= 0:
                self.fright_clock = 0.0
                self.ghost_chain = 0
                # NOTE: no reversal on frightened exit (arcade-correct).

        # --- fruit
        eaten = self.total_dots - len(self.dots) - len(self.powers)
        if not self.fruit_active and eaten in (70, 170):
            if self.fruit_clock == 0.0:
                self.fruit_active, self.fruit_clock = True, 9.0
        if self.fruit_active:
            self.fruit_clock -= dt
            if self.fruit_clock <= 0:
                self.fruit_active, self.fruit_clock = False, 0.0

        # --- house fallback timer (arcade: release if no dots for a while)
        self.no_dot_clock += dt
        pref = self._preferred_house_ghost()
        if pref is not None and self.no_dot_clock > 4.0:
            pref.state = "leaving"
            pref.counter_active = False
            nxt = self._preferred_house_ghost()
            if nxt is not None:
                nxt.counter_active = True
            self.no_dot_clock = 0.0

        self._move_pac(dt, cfg)
        for g in self.ghosts:
            self._move_ghost(dt, g, cfg)
        self._check_collisions()

    def _force_reverse(self):
        for g in self.ghosts:
            if g.state == "active":
                g.direction = (-g.direction[0], -g.direction[1])

    # ------------------------------------------------------------- movement
    def _at_center(self, x, y):
        return abs(x - round(x)) < 1e-6 and abs(y - round(y)) < 1e-6

    def _move_pac(self, dt, cfg):
        if self.pac_pause > 0:
            self.pac_pause -= dt
            return
        speed = 8.0 * (cfg["pac_fright"] if self.frightened else cfg["pac"]) * self.speed_scale
        remaining = speed * dt
        while remaining > 1e-9:
            if self._at_center(self.pac_x, self.pac_y):
                tile = (int(round(self.pac_x)), int(round(self.pac_y)))
                self._eat_at(tile)
                # buffered turn, or keep going, or stop at a wall
                for cand in (self.pac_want, self.pac_dir):
                    nx, ny = tile[0] + cand[0], tile[1] + cand[1]
                    if not is_wall(nx, ny):
                        self.pac_dir = cand
                        break
                else:
                    return  # facing a wall
            step = min(remaining, self._dist_to_next_center(self.pac_x, self.pac_y, self.pac_dir))
            if step <= 1e-9:
                step = remaining
            self.pac_x += self.pac_dir[0] * step
            self.pac_y += self.pac_dir[1] * step
            remaining -= step
            self._wrap_tunnel_pac()

    def _dist_to_next_center(self, x, y, d):
        if d == RIGHT:
            return (math.floor(x) + 1) - x if x != math.floor(x) else 1.0
        if d == LEFT:
            return x - (math.ceil(x) - 1) if x != math.ceil(x) else 1.0
        if d == DOWN:
            return (math.floor(y) + 1) - y if y != math.floor(y) else 1.0
        return y - (math.ceil(y) - 1) if y != math.ceil(y) else 1.0

    def _wrap_tunnel_pac(self):
        if int(round(self.pac_y)) == TUNNEL_ROW:
            if self.pac_x < -0.6:
                self.pac_x = W - 0.4
            elif self.pac_x > W - 0.4:
                self.pac_x = -0.6

    def _eat_at(self, tile):
        if tile in self.dots:
            self.dots.discard(tile)
            self.score += 10
            self.pac_pause = 1 / 60
            self._on_dot_eaten()
        elif tile in self.powers:
            self.powers.discard(tile)
            self.score += 50
            self.pac_pause = 3 / 60
            self._on_dot_eaten()
            if self.cfg()["fright"] > 0:
                was = self.frightened
                self.fright_clock = self.cfg()["fright"]
                self.ghost_chain = 0
                if not was:
                    self._force_reverse()   # reversal on ENTERING frightened only
        if self.fruit_active and tile == self.fruit_tile:
            self.score += FRUIT_SCORES[min(self.level - 1, len(FRUIT_SCORES) - 1)]
            self.fruit_active, self.fruit_clock = False, 0.0
            self.events.append("fruit")
        if not self.dots and not self.powers:
            self.level_clear = True
            self.score += 0
            self.events.append("level_clear")

    def _ghost_speed(self, g, cfg):
        if g.state == "eyes":
            return 12.0 * self.speed_scale
        if g.state in ("house", "leaving", "entering"):
            return 4.0 * self.speed_scale
        base = 8.0
        if self.frightened:
            return base * cfg["ghost_fright"] * self.speed_scale
        if g.tile[1] == TUNNEL_ROW:
            return base * cfg["tunnel"] * self.speed_scale
        s = cfg["ghost"]
        if g.name == "blinky":  # Cruise Elroy
            left = len(self.dots) + len(self.powers)
            if left < 10:
                s += 0.10
            elif left < 20:
                s += 0.05
        return base * s * self.speed_scale

    def _move_ghost(self, dt, g, cfg):
        remaining = self._ghost_speed(g, cfg) * dt
        guard = 0
        while remaining > 1e-9 and guard < 20:
            guard += 1
            if g.state == "house":
                # bob in place until released (state flipped by dot counters)
                g.house_timer += dt
                g.y = HOUSE_POS[g.name][1] + 0.25 * math.sin(g.house_timer * 4)
                return
            if g.state == "leaving":
                # path: centre x=13 -> up through the door -> DOOR_FRONT
                if self._scripted_move(g, [(13, 14), DOOR_FRONT], remaining):
                    g.state = "active"
                    g.direction = LEFT
                return
            if g.state == "entering":
                if self._scripted_move(g, [(13, 14)], remaining):
                    g.wp_index = 0
                    g.state = "leaving"   # revive and come straight back out
                return
            if self._at_center(g.x, g.y):
                tile = g.tile
                if g.state == "eyes" and tile == DOOR_FRONT:
                    g.state = "entering"
                    g.wp_index = 0
                    g.direction = DOWN
                    continue
                target = self.ghost_target(g)
                g.direction = choose_direction(
                    tile, g.direction, target, rng=self.rng,
                    frightened=(self.frightened and g.state == "active"),
                    ghost_state=g.state)
            step = min(remaining, self._dist_to_next_center(g.x, g.y, g.direction))
            if step <= 1e-9:
                step = remaining
            g.x += g.direction[0] * step
            g.y += g.direction[1] * step
            remaining -= step
            if int(round(g.y)) == TUNNEL_ROW:
                if g.x < -0.6:
                    g.x = W - 0.4
                elif g.x > W - 0.4:
                    g.x = -0.6

    def _scripted_move(self, g, waypoints, dist):
        """Move a ghost toward waypoints[g.wp_index] (house exit/entry).
        True when the final waypoint is reached. The index is per-ghost and
        only advances, so a passed waypoint is never re-targeted."""
        while g.wp_index < len(waypoints):
            wx, wy = waypoints[g.wp_index]
            dx, dy = wx - g.x, wy - g.y
            d = math.hypot(dx, dy)
            if d < 1e-6:
                g.wp_index += 1
                continue
            if dx != 0 and dy != 0:
                # move horizontally to the waypoint column first
                step = min(dist, abs(dx))
                g.x += math.copysign(step, dx)
                g.direction = RIGHT if dx > 0 else LEFT
                if abs(wx - g.x) < 1e-6:
                    g.x = wx
                return False
            step = min(dist, d)
            g.x += (dx / d) * step if d else 0
            g.y += (dy / d) * step if d else 0
            if dy < 0:
                g.direction = UP
            elif dy > 0:
                g.direction = DOWN
            elif dx > 0:
                g.direction = RIGHT
            elif dx < 0:
                g.direction = LEFT
            if math.hypot(wx - g.x, wy - g.y) < 1e-6:
                g.wp_index += 1
                return g.wp_index >= len(waypoints)
            return False
        return True

    # ------------------------------------------------------------- collisions
    def _check_collisions(self):
        pac_tile = (int(round(self.pac_x)), int(round(self.pac_y)))
        for g in self.ghosts:
            if g.state not in ("active",):
                continue
            if math.hypot(g.x - self.pac_x, g.y - self.pac_y) < 0.5:
                if self.frightened:
                    pts = 200 * (2 ** self.ghost_chain)
                    self.score += pts
                    self.ghost_chain = min(self.ghost_chain + 1, 3)
                    g.state = "eyes"
                    self.events.append(f"eat_ghost:{g.name}:{pts}")
                else:
                    self.lives -= 1
                    self.death_clock = 1.5
                    self.events.append("death")
                    return
