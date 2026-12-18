"""Companion to docs/02_learn/01_meet_the_problem.md.

Loads the real Go1 environment on the CPU (so it does not disturb a GPU training run) and prints
everything the guide quotes: sizes, joint order, default pose, limits, timing.

Run from the repo root:
    .venv/bin/python docs/02_learn/code/01_probe_env.py
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import mujoco
from mujoco_playground import registry

# impl="jax" avoids needing the GPU-only backend; the default config says "warp".
env = registry.load("Go1JoystickFlatTerrain", config_overrides={"impl": "jax"})
m = env.mj_model

print("action_size      :", env.action_size)
state = jax.jit(env.reset)(jax.random.PRNGKey(0))
print("observation sizes:", {k: int(v.shape[0]) for k, v in state.obs.items()})

# Joint 0 is the free "floating base"; the 12 leg joints follow.
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
print()
print(f"{'#':>2} {'joint':<16}{'default q':>10}{'q min':>8}{'q max':>8}{'max torque':>12}")
for i, n in enumerate(names):
    lo, hi = m.jnt_range[i + 1]
    tmax = m.actuator_forcerange[i][1]
    print(f"{i:>2} {n:<16}{float(env._default_pose[i]):>10.2f}{lo:>8.2f}{hi:>8.2f}{tmax:>12.2f}")

# Observation layout: copied from joystick.py `_get_obs`, `state = jp.hstack([...])`.
layout = [("base linear velocity", 3), ("gyro", 3), ("gravity", 3), ("joint angle - default", 12),
          ("joint velocity", 12), ("last action", 12), ("command", 3)]
print("\nstate layout:")
start = 0
for name, n in layout:
    print(f"  [{start:>2}:{start + n:<2}] {name}")
    start += n
print("  total", start, "(matches the printed size above)" if start == state.obs["state"].shape[0] else "MISMATCH")

print("\ncontrol dt       :", env.dt, "s  ->", round(1 / env.dt), "Hz")
print("physics substeps :", env.n_substeps, "(sim_dt = 0.004 s)")
print("total mass       :", round(float(m.body_mass.sum()), 2), "kg")
print("first command    :", [round(float(x), 2) for x in state.info["command"]], "(vx, vy, yaw rate)")
