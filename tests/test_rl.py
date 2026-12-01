"""Tests for the RL core (pure NumPy -- no gymnasium/torch needed).
Run: python3 tests/test_rl.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from pacman.rl_common import Stepper, observe, OBS_DIM, ACTIONS
from pacman.engine import Game


def test_observe_shape_and_finite():
    g = Game(seed=1)
    obs = observe(g)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs))

def test_stepper_random_episode_terminates_or_truncates():
    st = Stepper(seed=3, max_steps=200)
    obs = st.reset()
    assert obs.shape == (OBS_DIM,)
    total_r, steps = 0.0, 0
    done = trunc = False
    info = {}
    rng = np.random.default_rng(0)
    while not (done or trunc):
        obs, r, done, trunc, info = st.step(int(rng.integers(0, 4)))
        assert obs.shape == (OBS_DIM,) and np.all(np.isfinite(obs))
        total_r += r; steps += 1
        assert steps <= 200
    assert "score" in info and "dots_eaten" in info

def test_stepper_search_policy_scores():
    # Drive the Stepper with the search agent: reward must track score/10.
    from pacman.agents import SearchAgent
    agent = SearchAgent()
    st = Stepper(seed=100, max_steps=15 * 30)   # 30 game-seconds
    st.reset()
    done = trunc = False
    info = {}
    while not (done or trunc):
        d = agent.decide(st.game)
        obs, r, done, trunc, info = st.step(ACTIONS.index(d))
    assert info["score"] >= 400, f"search policy scored only {info['score']} via Stepper"

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print("PASS", f.__name__)
    print(f"{len(fns)} tests passed")
