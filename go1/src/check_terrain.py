"""How tall can the bumps get before the flat-trained policies fail? No training.

Scales the stock 20 x 20 m height field from 5 cm to 10 and 15 cm. Robots spawn
higher by the same amount. Height is measured above the ground under the robot
(eval_fixed's rule assumes flat ground). 128 robots, 10 s, ramped command.

Usage: python src/check_terrain.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import jax
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco import mjx
from mujoco_playground import registry

import eval_fixed as ef
from check_payload import CKPTS


def terrain_env(height):
  env = registry.load("Go1JoystickRoughTerrain", config_overrides={"impl": "jax"})
  m = env.mj_model
  m.hfield_size[0, 2] = height
  env._mjx_model = mjx.put_model(m, impl="jax")
  env._init_q = env._init_q.at[2].add(height)
  return env


def ground_under(m, xy):
  """Terrain height at world positions xy (..., 2), nearest grid point."""
  rows, cols = m.hfield_nrow[0], m.hfield_ncol[0]
  half_x, half_y, top = m.hfield_size[0, :3]
  grid = m.hfield_data.reshape(rows, cols) * top
  col = np.clip(np.round((xy[..., 0] + half_x) / (2 * half_x) * (cols - 1)), 0, cols - 1)
  row = np.clip(np.round((xy[..., 1] + half_y) / (2 * half_y) * (rows - 1)), 0, rows - 1)
  return grid[row.astype(int), col.astype(int)]


def main():
  cks = {k: ef.resolve_ckpt(v) for k, v in CKPTS.items()}
  make_inf = ef.build_network(cks["baseline"])
  results = []
  for h in (0.05, 0.10, 0.15):
    env = terrain_env(h)
    run = ef.build_rollout(env, make_inf, 128)
    for name, ck in cks.items():
      out, alive_end = run(ppo_ckpt.load(ck), ef.schedule((1.0, 0, 0), "ramp", 500),
                           jax.random.PRNGKey(0))
      qpos = np.asarray(out["qpos_all"])
      above = qpos[..., 2] - ground_under(env.mj_model, qpos[..., :2])
      alive = np.asarray(out["alive"])
      low = ((above < ef.LOW_HEIGHT) & alive)[ef.SKIP:].mean(axis=0)
      failed = ~np.asarray(alive_end) | (low > 0.1)
      vx = np.asarray(out["vx"])[ef.SKIP:][:, ~failed]
      r = dict(bump_height=h, policy=name, fail_rate=float(failed.mean()),
               vx_of_survivors=float(vx.mean()) if vx.size else None)
      results.append(r)
      print(f"bumps {h * 100:.0f} cm  {name:8s} cmd=1.0 fail={failed.mean() * 100:3.0f}% "
            f"speed of survivors={r['vx_of_survivors']}", flush=True)
  os.makedirs("runs/terrain", exist_ok=True)
  with open("runs/terrain/results.json", "w") as f:
    json.dump(results, f, indent=2)


if __name__ == "__main__":
  main()
