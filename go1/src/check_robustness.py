"""How do the existing policies cope with conditions they were not trained on?

One change at a time against the nominal flat-ground setup. No training.
128 robots, 10 s, forward command ramped over 3 s, same failure rule as
eval_fixed.py. Rough terrain is only run at 0.5 and 1.0 m/s because the stock
height field is 20 x 20 m and faster robots would leave it within 10 s.

Pushes: the env's `velocity_kick` value m gives an impulse of mass*m/pi, so the
real speed change is about m/3.14. The labels below state the real speed change.

Usage: python src/check_robustness.py            (all conditions, about 10 min)
       python src/check_robustness.py --speed    (also time flat vs rough steps)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco import mjx
from mujoco_playground import registry

import eval_fixed as ef
from check_payload import CKPTS

FLAT, ROUGH = "Go1JoystickFlatTerrain", "Go1JoystickRoughTerrain"
PI = 3.14159


class Delayed:
  """Actuator latency: the motors get the policy's action `steps` ticks late."""

  def __init__(self, env, steps):
    self.env, self.n, self.dt = env, steps, env.dt
    self.get_local_linvel, self.get_gyro = env.get_local_linvel, env.get_gyro

  def reset(self, rng):
    st = self.env.reset(rng)
    st.info["delay"] = jnp.zeros((self.n, self.env.action_size))
    return st

  def step(self, st, action):
    buf = st.info["delay"]
    applied = buf[0]
    new_buf = jnp.concatenate([buf[1:], action[None]])
    st = self.env.step(st, applied)
    # keep the observation's "last action" equal to what the policy output
    st.info["last_act"] = action
    st.info["delay"] = new_buf
    return st


def make_env(name=FLAT, overrides=None, friction=None):
  env = registry.load(name, config_overrides={"impl": "jax", **(overrides or {})})
  if friction is not None:
    m = env.mj_model
    m.geom_friction[m.geom("floor").id, 0] = friction
    env._mjx_model = mjx.put_model(m, impl="jax")
  return env


def push(speed_change):
  m = speed_change * PI
  return {"pert_config.enable": True, "pert_config.velocity_kick": [m, m]}


CONDITIONS = [
    ("nominal (as trained)", lambda: make_env(), (1.0, 2.0)),
    ("floor friction 0.4", lambda: make_env(friction=0.4), (1.0, 2.0)),
    ("floor friction 0.2", lambda: make_env(friction=0.2), (1.0, 2.0)),
    ("sensor noise x2", lambda: make_env(overrides={"noise_config.level": 2.0}), (1.0, 2.0)),
    ("motor stiffness Kp -20%", lambda: make_env(overrides={"Kp": 28.0}), (1.0, 2.0)),
    ("action delay 20 ms", lambda: Delayed(make_env(), 1), (1.0, 2.0)),
    ("action delay 40 ms", lambda: Delayed(make_env(), 2), (1.0, 2.0)),
    ("pushes of 0.5 m/s", lambda: make_env(overrides=push(0.5)), (1.0, 2.0)),
    ("pushes of 1.0 m/s", lambda: make_env(overrides=push(1.0)), (1.0, 2.0)),
    ("rough terrain (5 cm)", lambda: make_env(ROUGH), (0.5, 1.0)),
]


def step_speed(name, num_envs=1024, steps=100):
  env = make_env(name)
  reset = jax.jit(jax.vmap(env.reset))
  state = reset(jax.random.split(jax.random.PRNGKey(0), num_envs))
  zero = jnp.zeros((num_envs, env.action_size))

  @jax.jit
  def run(st):
    return jax.lax.scan(lambda s, _: (jax.vmap(env.step)(s, zero), None), st, None, steps)[0]

  jax.block_until_ready(run(state))  # compile
  t = time.time()
  jax.block_until_ready(run(state))
  return num_envs * steps / (time.time() - t)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--speed", action="store_true")
  a = p.parse_args()

  m = make_env().mj_model
  floor = m.geom("floor").id
  print(f"check: contact pairs={m.npair}, floor priority={m.geom_priority[floor]}, "
        f"foot priority={m.geom_priority[m.geom('FR').id]}, "
        f"floor friction={m.geom_friction[floor, 0]}, "
        f"Kp nominal={m.actuator_gainprm[0, 0]}, "
        f"Kp overridden={make_env(overrides={'Kp': 28.0}).mj_model.actuator_gainprm[0, 0]}",
        flush=True)

  cks = {k: ef.resolve_ckpt(v) for k, v in CKPTS.items()}
  make_inf = ef.build_network(cks["baseline"])
  params = {k: ppo_ckpt.load(v) for k, v in cks.items()}
  results = []
  for label, build, speeds in CONDITIONS:
    env = build()
    run = ef.build_rollout(env, make_inf, 128)
    mass = float(np.sum(getattr(env, "env", env).mj_model.body_mass))
    for name in CKPTS:
      for v in speeds:
        cmd = (v, 0.0, 0.0)
        out, alive_end = run(params[name], ef.schedule(cmd, "ramp", 500), jax.random.PRNGKey(0))
        s = ef.summarise(out, alive_end, cmd, mass)
        s.update(condition=label, policy=name)
        results.append(s)
        print(f"{label:24s} {name:8s} cmd={v:.1f} vx={s['mean_vx']:5.2f} "
              f"fail={s['fail_rate'] * 100:3.0f}%", flush=True)

  os.makedirs("runs/robustness", exist_ok=True)
  out = dict(results=results)
  if a.speed:
    out["env_steps_per_s"] = {n: step_speed(n) for n in (FLAT, ROUGH)}
    print("env steps/s (1024 robots, physics only):", out["env_steps_per_s"])
  with open("runs/robustness/results.json", "w") as f:
    json.dump(out, f, indent=2)
  print("saved runs/robustness/results.json")


if __name__ == "__main__":
  main()
