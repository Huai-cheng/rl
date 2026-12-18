"""Can the existing policies carry a load they never trained with?

A rigid box is approximated as extra mass on the trunk, 10 cm above its centre
(mass and centre of mass change; the box's own rotational inertia is ignored,
and it cannot slide off). Forward command ramped, 128 robots, 10 s.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import jax
import mujoco
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco import mjx
from mujoco_playground import registry

import eval_fixed as ef

BOX_HEIGHT = 0.10  # m above trunk body origin
CKPTS = dict(
    baseline="logs/baseline/Go1JoystickFlatTerrain-20261206-225957-baseline_s0/checkpoints",
    B="logs/exp_warm35/Go1JoystickFlatTerrain-20261207-015937-warm35_s0/checkpoints",
)


def loaded_env(kg):
  env = registry.load("Go1JoystickFlatTerrain", config_overrides={"impl": "jax"})
  m = env.mj_model
  trunk = m.body("trunk").id
  m0, com = m.body_mass[trunk], m.body_ipos[trunk].copy()
  m.body_ipos[trunk] = (m0 * com + kg * np.array([0, 0, BOX_HEIGHT])) / (m0 + kg)
  m.body_mass[trunk] = m0 + kg
  mujoco.mj_setConst(m, mujoco.MjData(m))
  env._mjx_model = mjx.put_model(m, impl="jax")
  return env


def main():
  cks = {k: ef.resolve_ckpt(v) for k, v in CKPTS.items()}
  make_inf = ef.build_network(cks["baseline"])
  params = {k: ppo_ckpt.load(v) for k, v in cks.items()}
  results = []
  for kg in (0, 2, 4, 6):
    env = loaded_env(kg)
    run = ef.build_rollout(env, make_inf, 128)
    mass = float(np.sum(env.mj_model.body_mass))
    for name in CKPTS:
      for cmd in (1.0, 2.0, 2.5):
        c = (cmd, 0.0, 0.0)
        out, alive_end = run(params[name], ef.schedule(c, "ramp", 500), jax.random.PRNGKey(0))
        s = ef.summarise(out, alive_end, c, mass)
        s.update(policy=name, payload_kg=kg)
        results.append(s)
        print(f"box {kg} kg (total {mass:4.1f})  {name:8s} cmd={cmd:.1f} vx={s['mean_vx']:5.2f} "
              f"fail={s['fail_rate']*100:3.0f}% height={s['height']:.2f} "
              f"joint-speed over={s['joint_speed_violation']*100:.0f}%", flush=True)
  os.makedirs("runs/payload", exist_ok=True)
  json.dump(results, open("runs/payload/results.json", "w"), indent=2)


if __name__ == "__main__":
  main()
