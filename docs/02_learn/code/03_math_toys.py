"""Companion to ../03_math_and_nets.md. Standard library only: python3 03_math_toys.py"""
import math
import random

sig = lambda z: 1 / (1 + math.exp(-z))
swish = lambda z: z * sig(z)

print("== 1. a 2-2-1 network by hand ==")
x = (1.0, 0.5)
z1 = 0.8 * x[0] - 0.4 * x[1] + 0.1
z2 = 0.2 * x[0] + 0.6 * x[1] - 0.1
h1, h2 = swish(z1), swish(z2)
y = 1.5 * h1 - 1.0 * h2 + 0.2
print(f"z=({z1:.3f}, {z2:.3f}) h=({h1:.4f}, {h2:.4f}) y={y:.4f} tanh(y)={math.tanh(y):.4f}")

print("== 2. gradient descent on L(w) = (2w - 6)^2 ==")
w, lr = 0.0, 0.05
for k in range(5):
    g = 4 * (2 * w - 6)
    print(f"k={k} w={w:.4f} L={(2 * w - 6) ** 2:.4f} grad={g:.3f}")
    w -= lr * g

print("== 3. parameter counts ==")
def count(sizes):
    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))
print("policy", count([48, 512, 256, 128, 24]), " value", count([123, 512, 256, 128, 1]))

reward = lambda a: math.exp(-((a - 0.7) ** 2) / 0.25)

print("== 4. policy gradient from two samples (mu=0, sigma=0.3) ==")
mu, sigma, actions = 0.0, 0.3, (0.3, -0.3)
R = [reward(a) for a in actions]
b = sum(R) / 2
g = sum((r - b) * (a - mu) / sigma**2 for a, r in zip(actions, R)) / 2
print(f"R=({R[0]:.4f}, {R[1]:.4f}) baseline={b:.4f} grad={g:.4f} new mu={mu + 0.1 * g:.4f}")

print("== 5. learning mu by trial and error (best action is 0.7, never told) ==")
random.seed(0)
mu = 0.0
for it in range(101):
    a = [random.gauss(mu, sigma) for _ in range(64)]
    R = [reward(v) for v in a]
    b = sum(R) / len(R)
    if it % 20 == 0:
        print(f"iter={it:>3} mu={mu:.3f} mean reward={b:.3f}")
    mu += 0.05 * sum((r - b) * (v - mu) / sigma**2 for v, r in zip(a, R)) / len(a)
