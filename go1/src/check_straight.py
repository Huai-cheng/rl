"""Does the robot run straight? Per-robot path and heading, seen from above.

open : yaw-rate command fixed at 0 (what eval_fixed does)
hold : outer loop yaw_cmd = clip(0.5 * heading_error, -1, 1), the same gain as
       legged_gym's heading command mode. No retraining.
Forward command is ramped over 3 s; rollout 10 s; 128 robots.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco_playground import registry

import eval_fixed as ef

N, T = 128, 500
RUNS = [
    ("baseline", "logs/baseline/Go1JoystickFlatTerrain-20261206-225957-baseline_s0/checkpoints", (1.0, 2.5)),
    ("B", "logs/exp_warm35/Go1JoystickFlatTerrain-20261207-015937-warm35_s0/checkpoints", (1.0, 3.0)),
]


def heading(q):
  w, x, y, z = q[..., 3], q[..., 4], q[..., 5], q[..., 6]
  return jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
  env = registry.load("Go1JoystickFlatTerrain", config_overrides={"impl": "jax"})
  make_inf = ef.build_network(ef.resolve_ckpt(RUNS[0][1]))
  reset = jax.jit(jax.vmap(env.reset))
  vstep = jax.vmap(env.step)

  @jax.jit
  def run(params, vx, gain, key):
    keys = jax.random.split(key, N + 1)
    state = reset(keys[:N])
    policy = jax.vmap(make_inf(params, deterministic=True))
    h0 = heading(state.data.qpos)

    def step(carry, v):
      st, k = carry
      k, sub = jax.random.split(k)
      err = jnp.angle(jnp.exp(1j * (h0 - heading(st.data.qpos))))
      cmd = jnp.stack(
          [jnp.full(N, v), jnp.zeros(N), jnp.clip(gain * err, -1, 1)], axis=1)
      info = dict(st.info)
      info["command"] = cmd
      info["steps_until_next_cmd"] = jnp.full_like(info["steps_until_next_cmd"], 10**9)
      st = st.replace(info=info)
      st = vstep(st, policy(st.obs, jax.random.split(sub, N))[0])
      return (st, k), (st.data.qpos[:, :2], heading(st.data.qpos))

    _, (xy, h) = jax.lax.scan(step, (state, keys[-1]), vx)
    return xy, h, state.data.qpos[:, :2], h0

  os.makedirs("runs/straightness", exist_ok=True)
  fig, axes = plt.subplots(len(RUNS), 2, figsize=(14, 7), sharex=True, sharey=True)
  for row, (name, path, cmds) in enumerate(RUNS):
    params = ppo_ckpt.load(ef.resolve_ckpt(path))
    for cmd in cmds:
      vx = np.full(T, cmd, np.float32)
      vx[:150] = np.linspace(0, cmd, 150)
      for col, (mode, gain) in enumerate((("open", 0.0), ("hold", 0.5))):
        xy, h, xy0, h0 = run(params, jnp.asarray(vx), gain, jax.random.PRNGKey(0))
        xy, h, xy0, h0 = map(np.asarray, (xy, h, xy0, h0))
        d = xy - xy0
        ahead = d[..., 0] * np.cos(h0) + d[..., 1] * np.sin(h0)
        side = -d[..., 0] * np.sin(h0) + d[..., 1] * np.cos(h0)
        turn = np.degrees(np.angle(np.exp(1j * (h[-1] - h0))))
        print(f"{name:8s} cmd={cmd:.1f} {mode:4s} forward={ahead[-1].mean():5.1f} m  "
              f"sideways |median|={np.median(np.abs(side[-1])):5.2f} m (worst 5%: {np.percentile(np.abs(side[-1]),95):5.2f})  "
              f"heading change |median|={np.median(np.abs(turn)):5.1f} deg (worst 5%: {np.percentile(np.abs(turn),95):5.1f})  "
              f"left/right={int((turn>0).sum())}/{int((turn<0).sum())}")
        if cmd == cmds[-1]:
          ax = axes[row, col]
          ax.plot(ahead[:, :30], side[:, :30], lw=0.8)
          ax.set_title(f"{name}, {cmd} m/s, {'no steering correction' if mode == 'open' else 'with heading hold'}")
          ax.axhline(0, color="k", lw=0.5, ls="--")
          ax.set_xlabel("forward (m)")
          ax.set_ylabel("sideways (m)")
  fig.suptitle("Top-down paths of 30 robots over 10 s (vertical scale stretched)")
  fig.tight_layout()
  fig.savefig("runs/straightness/paths.png", dpi=100)


if __name__ == "__main__":
  main()
