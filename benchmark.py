#!/usr/bin/env python3
"""Headless benchmark: SearchAgent (AI) vs RandomAgent baseline.
Run: python3 benchmark.py [seconds_per_game] [games]
No pygame needed -- this drives the pure engine."""
import sys
sys.path.insert(0, ".")
from pacman.engine import Game
from pacman.agents import SearchAgent, LegacySearchAgent, RandomAgent


def run(agent, seconds, seed):
    g = Game(seed=seed)
    g.ready_clock = 0
    steps = int(seconds * 60)
    for _ in range(steps):
        g.pac_want = agent.decide(g)
        g.step(1 / 60)
        if g.game_over or g.level_clear:
            break
    return g


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    agents = [("random", lambda s: RandomAgent(seed=s)),
              ("v1", lambda s: LegacySearchAgent()),
              ("v2", lambda s: SearchAgent())]
    try:
        from pacman.rl_agent import RLAgent
        rl = RLAgent()
        agents.append(("ppo", lambda s: rl))
        print(f"including PPO agent (model: {rl.path})")
    except Exception as ex:
        print(f"PPO agent not included ({ex})")
    for name, make in agents:
        scores, dots_eaten, survived = [], [], []
        for i in range(games):
            g = run(make(100 + i), seconds, seed=100 + i)
            scores.append(g.score)
            dots_eaten.append(g.total_dots - len(g.dots) - len(g.powers))
            survived.append("clear" if g.level_clear else ("over" if g.game_over else f"{seconds:.0f}s cap"))
        print(f"{name:7s} avg score {sum(scores)/len(scores):8.0f}  scores {scores}  "
              f"avg dots {sum(dots_eaten)/len(dots_eaten):5.0f}/{g.total_dots}  end: {survived}")


if __name__ == "__main__":
    main()
