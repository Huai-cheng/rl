"""Companion to ../05_ppo.md. Standard library only: python3 05_ppo_toy.py"""
import math

GAMMA, LAM, EPS = 0.97, 0.95, 0.3

print("== GAE for three steps ending in a fall ==")
deltas = [0.01, 0.02, -0.50]
adv, out = 0.0, []
for d in reversed(deltas):
    adv = d + GAMMA * LAM * adv
    out.append(round(adv, 4))
print("advantages:", out[::-1], " gamma*lambda =", round(GAMMA * LAM, 4))

print("== clipping ==")
for ratio, A in ((1.8, 1), (0.5, 1), (1.8, -1), (0.5, -1)):
    plain = ratio * A
    clipped = min(max(ratio, 1 - EPS), 1 + EPS) * A
    obj = min(plain, clipped)
    flat = obj == clipped and clipped != plain
    print(f"ratio={ratio} A={A:+d}: objective={obj:+.2f} {'gradient cut' if flat else 'gradient flows'}")
print("ratio for log-probs 0.5655 -> 0.8:", round(math.exp(0.8 - 0.5655), 3))

print("== batch arithmetic of the baseline run ==")
num_envs, batch, unroll, mini, updates, total, seconds = 1024, 256, 20, 32, 4, 206_438_400, 1748.5
per_iter = batch * unroll * mini
print("env steps per iteration:", per_iter)
print("unrolls per env:", batch * mini // num_envs, "-> steps per env:", per_iter // num_envs)
print("transitions per minibatch:", batch * unroll)
print("gradient steps per iteration:", mini * updates)
print("iterations:", total / per_iter, " first eval at:", 22_937_600 / per_iter)
print("total gradient steps:", total // per_iter * mini * updates)
print("steps per second:", round(total / seconds))
print("simulated days:", round(total * 0.02 / 86400, 1))
