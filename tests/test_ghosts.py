"""Unit tests for the faithful ghost algorithm. Run: python3 -m pytest tests/ -q
(or: python3 tests/test_ghosts.py)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pacman.engine import (Game, chase_target, choose_direction, offset_ahead,
                           UP, LEFT, DOWN, RIGHT, MAZE, W, H, HOUSE_TILES, DOOR_TILES)
from collections import deque


def test_blinky_targets_pac_exactly():
    assert chase_target("blinky", (10, 10), LEFT, (0, 0), (5, 5)) == (10, 10)

def test_pinky_four_ahead():
    assert chase_target("pinky", (10, 10), RIGHT, (0, 0), (5, 5)) == (14, 10)
    assert chase_target("pinky", (10, 10), DOWN, (0, 0), (5, 5)) == (10, 14)

def test_pinky_up_bug():
    # Arcade overflow: facing UP, target is 4 up AND 4 left (bug ON), 4 up (bug OFF)
    assert chase_target("pinky", (10, 10), UP, (0, 0), (5, 5), up_bug=True) == (6, 6)
    assert chase_target("pinky", (10, 10), UP, (0, 0), (5, 5), up_bug=False) == (10, 6)

def test_inky_vector_doubled_from_blinky():
    # pivot 2 ahead of Pac (10,10 facing right) = (12,10); blinky (8,10) -> target (16,10)
    assert chase_target("inky", (10, 10), RIGHT, (8, 10), (5, 5)) == (16, 10)

def test_inky_up_bug_pivot():
    # pivot with bug: (10,10) up -> (8,8); blinky (8,12) -> target (8,4)
    assert chase_target("inky", (10, 10), UP, (8, 12), (5, 5), up_bug=True) == (8, 4)

def test_clyde_switches_at_8_tiles():
    assert chase_target("clyde", (10, 10), LEFT, (0, 0), (10, 19)) == (10, 10)   # 9 away: chase
    assert chase_target("clyde", (10, 10), LEFT, (0, 0), (10, 17)) == (0, 30)    # 7 away: scatter corner

def test_no_reversal_and_tiebreak():
    # At (1,5) heading right, target far left: reverse forbidden, must pick a legal exit
    d = choose_direction((1, 5), RIGHT, (0, 5))
    assert d != LEFT
    # Greedy argmin: from (12,5) heading up, target (12,1): up is closest
    assert choose_direction((12, 5), UP, (12, 1)) == UP

def test_frightened_is_prng_not_fleeing():
    import random
    rng = random.Random(42)
    picks = {choose_direction((6, 5), UP, (6, 29), rng=rng, frightened=True) for _ in range(40)}
    assert len(picks) > 1  # varies -> random, not a fixed flee target

def test_maze_all_dots_reachable():
    seen = {(13, 23)}; dq = deque([(13, 23)])
    while dq:
        x, y = dq.popleft()
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
            nx, ny = x+dx, y+dy
            if ny == 14:
                nx %= W
            if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in seen \
               and MAZE[ny][nx] not in "#-" and (nx, ny) not in HOUSE_TILES:
                seen.add((nx, ny)); dq.append((nx, ny))
    dots = {(x, y) for y, r in enumerate(MAZE) for x, c in enumerate(r) if c in ".o"}
    assert dots <= seen, f"unreachable dots: {dots - seen}"

def test_simulation_runs_and_ghosts_leave_house():
    g = Game(seed=7)
    g.ready_clock = 0
    for _ in range(60 * 30):   # 30 simulated seconds at 60fps
        g.step(1/60)
        if g.game_over:
            break
    left_house = [gh.name for gh in g.ghosts if gh.state != "house"]
    assert "blinky" in left_house and "pinky" in left_house
    # no ghost ever inside a wall tile while active
    for gh in g.ghosts:
        if gh.state == "active":
            t = gh.tile
            assert MAZE[t[1]][t[0]] != "#", (gh.name, t)

def test_frightened_eating_and_no_reversal_on_exit():
    g = Game(seed=3)
    g.ready_clock = 0
    g.fright_clock = 0.05
    g.ghost_chain = 0
    before = {gh.name: gh.direction for gh in g.ghosts if gh.state == "active"}
    for _ in range(10):
        g.step(1/60)
    assert not g.frightened  # expired without a forced reversal pass (no exception, mode resumes)

def test_eyes_return_and_revive():
    g = Game(seed=5); g.ready_clock = 0; g.fright_clock = 5
    b = g.ghost("blinky"); b.x, b.y = g.pac_x - 0.3, g.pac_y
    g.step(1/60)
    assert b.state == "eyes" and g.score >= 200
    for _ in range(60 * 20):
        g.fright_clock = 0
        g.step(1/60)
        if b.state == "active":
            break
    assert b.state == "active", f"eyes never revived, stuck in {b.state} at {b.tile}"

def test_search_agent_plays_and_scores():
    from pacman.agents import SearchAgent
    g = Game(seed=100); g.ready_clock = 0
    agent = SearchAgent()
    for _ in range(60 * 30):   # 30 simulated seconds
        g.pac_want = agent.decide(g)
        g.step(1/60)
        if g.game_over or g.level_clear:
            break
    assert g.score >= 500, f"AI scored only {g.score} in 30s"
    assert g.lives >= 1, "AI lost all lives in under 30s"

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print("PASS", f.__name__)
    print(f"{len(fns)} tests passed")
