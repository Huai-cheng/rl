"""Companion to ../04_rl_core.md: a policy that LEARNS in the corridor. python3 04_learn_corridor.py"""
import math
import random

from importlib import import_module

env = import_module("04_gridworld")
random.seed(0)
theta = [0.0] * 4          # one number per non-goal cell
V = [0.0] * 4              # baseline: running estimate of the return from each cell
sig = lambda z: 1 / (1 + math.exp(-z))

lengths = []
for ep in range(1, 501):
    s, traj = 0, []
    for _ in range(100):
        a = 1 if random.random() < sig(theta[s]) else 0   # 1 = right
        s2, r, done = env.step(s, a)
        traj.append((s, a, r))
        s = s2
        if done:
            break
    lengths.append(len(traj))
    G = 0.0
    for s, a, r in reversed(traj):
        G = r + env.GAMMA * G
        adv = G - V[s]                                    # better or worse than usual?
        theta[s] += 0.5 * adv * (a - sig(theta[s]))       # gradient of log pi is (a - p)
        V[s] += 0.1 * (G - V[s])
    if ep in (1, 10, 50, 200, 500):
        last = lengths[-10:]
        print(f"episode {ep:>3}: P(right)={[round(sig(t), 2) for t in theta]} "
              f"avg steps (last {len(last)})={sum(last) / len(last):.1f}")
