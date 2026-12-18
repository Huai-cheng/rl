"""One scorecard per policy: the same tests for every model, on the STOCK
simulator settings (never the training variant). 128 robots, 10 s, ramped.

  python src/evaluate.py --ckpt name=path [name=path ...] --out file.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import jax
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt

import check_payload
import check_robustness as rb
import check_terrain
import eval_fixed as ef


def tests():
  return [
      ("flat", lambda: rb.make_env(), [(1, 0, 0), (2, 0, 0), (-1, 0, 0), (0, 0.5, 0), (0, 0, 1)]),
      ("delay20", lambda: rb.Delayed(rb.make_env(), 1), [(2, 0, 0)]),
      ("delay40", lambda: rb.Delayed(rb.make_env(), 2), [(2, 0, 0)]),
      ("push1.0", lambda: rb.make_env(overrides=rb.push(1.0)), [(2, 0, 0)]),
      ("load6kg", lambda: check_payload.loaded_env(6), [(2, 0, 0)]),
      ("bump5", lambda: check_terrain.terrain_env(0.05), [(1, 0, 0)]),
      ("bump10", lambda: check_terrain.terrain_env(0.10), [(1, 0, 0)]),
  ]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", nargs="+", required=True)
  p.add_argument("--out", required=True)
  a = p.parse_args()
  ckpts = {k: ef.resolve_ckpt(v) for k, v in (i.split("=", 1) for i in a.ckpt)}
  make_inf = ef.build_network(next(iter(ckpts.values())))
  params = {k: ppo_ckpt.load(v) for k, v in ckpts.items()}
  results = {k: {} for k in ckpts}
  for label, build, commands in tests():
    env = build()
    run = ef.build_rollout(env, make_inf, 128)
    model = getattr(env, "env", env).mj_model
    for name in ckpts:
      for cmd in commands:
        out, alive_end = run(params[name], ef.schedule(cmd, "ramp", 500), jax.random.PRNGKey(0))
        s = ef.summarise(out, alive_end, cmd, float(np.sum(model.body_mass)))
        if label.startswith("bump"):  # height above the ground, not above zero
          q = np.asarray(out["qpos_all"])
          above = q[..., 2] - check_terrain.ground_under(model, q[..., :2])
          low = ((above < ef.LOW_HEIGHT) & np.asarray(out["alive"]))[ef.SKIP:].mean(axis=0)
          s["fail_rate"] = float((~np.asarray(alive_end) | (low > 0.1)).mean())
        key = label if len(commands) == 1 else f"{label}_{cmd[0]:g}_{cmd[1]:g}_{cmd[2]:g}"
        results[name][key] = {k: s[k] for k in (
            "fail_rate", "mean_vx", "mean_vy", "mean_yaw", "rmse_all", "joint_speed_violation")}
        print(f"{name:14s} {key:14s} fail={s['fail_rate'] * 100:3.0f}% vx={s['mean_vx']:5.2f} "
              f"vy={s['mean_vy']:5.2f} yaw={s['mean_yaw']:5.2f}", flush=True)
  os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
  with open(a.out, "w") as f:
    json.dump(results, f, indent=2)


if __name__ == "__main__":
  main()
