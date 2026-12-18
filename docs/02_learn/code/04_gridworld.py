"""Companion to docs/02_learn/04_rl_core.md. No dependencies: python3 04_gridworld.py

A 1-D corridor of 5 cells (0..4). Start at 0. Reaching cell 4 gives reward +1 and ends the episode.
Actions: 0 = left, 1 = right. Walls: moving left from cell 0 keeps you at 0.
"""
import math

N_STATES, GOAL, GAMMA = 5, 4, 0.9


def step(s, a):
    """The environment: (state, action) -> (next_state, reward, done)."""
    s2 = max(0, s - 1) if a == 0 else min(GOAL, s + 1)
    done = s2 == GOAL
    return s2, (1.0 if done else 0.0), done


def rollout(policy, start=0, max_steps=20):
    """Run one episode; return the list of rewards."""
    s, rewards = start, []
    for _ in range(max_steps):
        s, r, done = step(s, policy(s))
        rewards.append(r)
        if done:
            break
    return rewards


def discounted_return(rewards, gamma=GAMMA):
    return sum(gamma**t * r for t, r in enumerate(rewards))


def policy_values(policy, gamma=GAMMA, sweeps=100):
    """V(s) = r + gamma * V(s')  (Bellman equation for a fixed deterministic policy)."""
    V = [0.0] * N_STATES
    for _ in range(sweeps):
        for s in range(GOAL):
            s2, r, done = step(s, policy(s))
            V[s] = r + (0.0 if done else gamma * V[s2])
    return V


def q_value(V, s, a, gamma=GAMMA):
    s2, r, done = step(s, a)
    return r + (0.0 if done else gamma * V[s2])


always_right = lambda s: 1

if __name__ == "__main__":
    rewards = rollout(always_right)
    print("rewards along 'always right':", rewards)
    print("return G0 =", round(discounted_return(rewards), 4), "(expect 0.9^3 = 0.729)")

    V = policy_values(always_right)
    print("V(s) for 'always right':", [round(v, 3) for v in V])
    for s in (2, 3):
        qr, ql = q_value(V, s, 1), q_value(V, s, 0)
        print(f"state {s}: Q(right)={qr:.3f}  Q(left)={ql:.3f}  "
              f"A(right)={qr - V[s]:.3f}  A(left)={ql - V[s]:.3f}")

    # Gaussian policy log-probability (needed for PPO in file 03)
    mu, sigma, a = 0.4, 0.2, 0.5
    logp = -0.5 * ((a - mu) / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2 * math.pi)
    print("log N(0.5 | 0.4, 0.2^2) =", round(logp, 4))

    # Horizon of a discount factor at 50 Hz
    for g in (0.9, 0.97, 0.99):
        print(f"gamma={g}: horizon 1/(1-g)={1 / (1 - g):.0f} steps = {0.02 / (1 - g):.2f} s at 50 Hz")
