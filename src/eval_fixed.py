"""Evaluate Go1 joystick PPO checkpoints at FIXED velocity commands (harness v2).

v1 only jumped to the full command from standstill. That reported experiment B
as "cannot run above 1.5 m/s" although it runs 2.9 m/s when the command rises
gradually. v2 therefore tests both, and no longer trusts the env's termination
(which fires only when the robot is flipped past 90 degrees).

Modes   step : full command from the first step
        ramp : command rises linearly from 0 over 3 s (as a joystick would)
Stats use steps >= 200 (after 4 s) of a 500-step (10 s) rollout.
fail_rate = envs that flipped, or spent >10 % of measured time below 0.2 m.

Usage (from ~/rl_robot, venv active, MUJOCO_GL=egl for --video):
  python src/eval_fixed.py --ckpt base=logs/<run>/checkpoints b=logs/<run2>/checkpoints \
      --out runs/eval_<name> [--video]
"""
import argparse
import json
import os
import re

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco_playground import registry

SKIP, RAMP, LOW_HEIGHT = 200, 150, 0.2
# Go1 joint speed limits (rad/s) from unitree_ros go1.urdf, order hip,thigh,calf x4.
# The simulator enforces torque limits but NOT these, so we report violations.
JOINT_SPEED_LIMIT = np.array([30.1, 30.1, 20.06] * 4)
DEFAULT_COMMANDS = "0,0,0;1,0,0;2,0,0;2.5,0,0;3,0,0;-1,0,0;0,0.5,0;0,0,1"


def resolve_ckpt(path):
  """Accept a step folder or a 'checkpoints' folder (then take the latest step)."""
  path = os.path.abspath(os.path.expanduser(path))
  if os.path.exists(os.path.join(path, "ppo_network_config.json")):
    return path
  steps = [d for d in os.listdir(path) if re.fullmatch(r"\d+", d)]
  if not steps:
    raise FileNotFoundError(f"no numbered checkpoint folders in {path}")
  return os.path.join(path, max(steps, key=int))


def build_network(ckpt):
  """Rebuild the PPO networks from a Brax checkpoint's JSON config.

  brax's own load_policy crashes on the saved `mean_kernel_init_fn: null`
  (KeyError: None), so we rebuild the networks ourselves.
  """
  from brax.training import networks
  from brax.training.acme import running_statistics
  from brax.training.agents.ppo import networks as ppo_networks

  with open(os.path.join(ckpt, "ppo_network_config.json")) as f:
    cfg = json.load(f)
  kw = {k: v for k, v in cfg["network_factory_kwargs"].items() if v is not None}
  kw["activation"] = networks.ACTIVATION[kw["activation"]]
  for k in ("policy_network_kernel_init_fn", "value_network_kernel_init_fn"):
    if k in kw:
      kw[k] = networks.KERNEL_INITIALIZER[kw[k]]
  obs_size = {k: tuple(v["shape"]) for k, v in cfg["observation_size"].items()}
  preprocess = (
      running_statistics.normalize
      if cfg["normalize_observations"]
      else (lambda x, _: x)
  )
  net = ppo_networks.make_ppo_networks(
      obs_size, cfg["action_size"], preprocess_observations_fn=preprocess, **kw
  )
  return ppo_networks.make_inference_fn(net)


def load_policy(ckpt, deterministic=True):
  return build_network(ckpt)(ppo_ckpt.load(ckpt), deterministic=deterministic)


def parse_commands(text):
  return [tuple(float(x) for x in c.split(",")) for c in text.split(";") if c]


def schedule(cmd, mode, steps):
  scale = np.ones(steps, np.float32)
  if mode == "ramp":
    scale[:RAMP] = np.linspace(0, 1, RAMP)
  return jnp.asarray(scale[:, None] * np.asarray(cmd, np.float32))


def build_rollout(env, make_inference, num_envs):
  reset = jax.jit(jax.vmap(env.reset))
  vstep = jax.vmap(env.step)

  def run(params, cmds, key):
    keys = jax.random.split(key, num_envs + 1)
    state = reset(keys[:num_envs])
    policy = jax.vmap(make_inference(params, deterministic=True))

    def with_cmd(st, c):
      info = dict(st.info)
      info["command"] = jnp.broadcast_to(c, (num_envs, 3))
      info["steps_until_next_cmd"] = jnp.full_like(
          info["steps_until_next_cmd"], 10**9)
      return st.replace(info=info)

    def step(carry, c):
      st, alive, k = carry
      k, sub = jax.random.split(k)
      st = with_cmd(st, c)
      st = vstep(st, policy(st.obs, jax.random.split(sub, num_envs))[0])
      lin = jax.vmap(env.get_local_linvel)(st.data)
      out = dict(
          vx=lin[:, 0], vy=lin[:, 1],
          yaw=jax.vmap(env.get_gyro)(st.data)[:, 2],
          height=st.data.qpos[:, 2],
          power=jnp.sum(jnp.abs(
              st.data.qfrc_actuator[:, 6:] * st.data.qvel[:, 6:]), axis=-1),
          reward=st.reward / env.dt,
          qd=jnp.abs(st.data.qvel[:, 6:]),
          alive=alive, qpos=st.data.qpos[0], qpos_all=st.data.qpos,
      )
      return (st, alive & (st.done < 0.5), k), out

    init = (with_cmd(state, cmds[0]), jnp.ones(num_envs, bool), keys[-1])
    (_, alive_end, _), out = jax.lax.scan(step, init, cmds)
    return out, alive_end

  return jax.jit(run)


def summarise(out, alive_end, cmd, mass):
  o = {k: np.asarray(v)[SKIP:] for k, v in out.items() if k != "qpos"}
  alive = o.pop("alive")
  n = max(int(alive.sum()), 1)

  def mean(x):
    return float((x * alive).sum() / n)

  err = ((o["vx"] - cmd[0]) ** 2 + (o["vy"] - cmd[1]) ** 2
         + (o["yaw"] - cmd[2]) ** 2) / 3
  low = ((o["height"] < LOW_HEIGHT) & alive).mean(axis=0)  # per env
  flipped = ~np.asarray(alive_end)
  ratio = (o["qd"] / JOINT_SPEED_LIMIT).max(axis=-1)  # worst joint, per step
  speed = abs(complex(mean(o["vx"]), mean(o["vy"])))
  return dict(
      command=list(cmd),
      mean_vx=mean(o["vx"]), mean_vy=mean(o["vy"]), mean_yaw=mean(o["yaw"]),
      rmse_vx=float(np.sqrt(mean((o["vx"] - cmd[0]) ** 2))),
      rmse_all=float(np.sqrt(mean(err))),
      fail_rate=float((flipped | (low > 0.1)).mean()),
      flip_rate=float(flipped.mean()),
      height=mean(o["height"]),
      joint_speed_p99=float(np.percentile(ratio[alive], 99)) if alive.any() else None,
      joint_speed_violation=mean(ratio > 1.0),
      reward_per_s=mean(o["reward"]),
      # cost of transport is meaningless when hardly moving
      cot=float(mean(o["power"]) / (mass * 9.81 * speed)) if speed > 0.3 else None,
  )


def render_video(env, out, cmd, summary, path):
  import mediapy
  import mujoco
  from PIL import Image, ImageDraw

  data = mujoco.MjData(env.mj_model)
  renderer = mujoco.Renderer(env.mj_model, height=480, width=640)
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  camera.trackbodyid = env.mj_model.body("trunk").id
  camera.distance, camera.azimuth, camera.elevation = 1.8, 90, -15
  qpos, vx = np.asarray(out["qpos"]), np.asarray(out["vx"])[:, 0]
  frames = []
  for t in range(0, qpos.shape[0], 2):
    data.qpos[:] = qpos[t]
    mujoco.mj_forward(env.mj_model, data)
    renderer.update_scene(data, camera=camera)
    img = Image.fromarray(renderer.render())
    d = ImageDraw.Draw(img)
    d.text((8, 8), f"command vx={cmd[0]:.2f} vy={cmd[1]:.2f} yaw={cmd[2]:.2f}", fill=(0, 0, 0))
    d.text((8, 22), f"t={t * env.dt:4.1f}s  vx now={vx[t]:.2f} m/s", fill=(0, 0, 0))
    frames.append(np.asarray(img))
  mediapy.write_video(path, frames, fps=1.0 / env.dt / 2)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", nargs="+", required=True, help="name=path (or path)")
  p.add_argument("--env", default="Go1JoystickFlatTerrain")
  p.add_argument("--commands", default=DEFAULT_COMMANDS)
  p.add_argument("--modes", default="step,ramp")
  p.add_argument("--num_envs", type=int, default=128)
  p.add_argument("--steps", type=int, default=500)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--out", default="runs/eval")
  p.add_argument("--video", action="store_true", help="ramp-mode videos")
  a = p.parse_args()

  ckpts = {}
  for item in a.ckpt:
    name, _, path = item.rpartition("=")
    ckpts[name or "policy"] = resolve_ckpt(path)
  env = registry.load(a.env, config_overrides={"impl": "jax"})
  mass = float(np.sum(env.mj_model.body_mass))
  run = build_rollout(env, build_network(next(iter(ckpts.values()))), a.num_envs)

  os.makedirs(a.out, exist_ok=True)
  results = []
  for name, ckpt in ckpts.items():
    params = ppo_ckpt.load(ckpt)
    print(f"== {name}: {ckpt}")
    for i, cmd in enumerate(parse_commands(a.commands)):
      for mode in a.modes.split(","):
        out, alive_end = run(params, schedule(cmd, mode, a.steps),
                             jax.random.PRNGKey(a.seed + i))
        s = summarise(out, alive_end, cmd, mass)
        s.update(policy=name, mode=mode, checkpoint=ckpt)
        results.append(s)
        print(f"{name:9s} cmd=({cmd[0]:4.1f},{cmd[1]:4.1f},{cmd[2]:4.1f}) {mode:4s} "
              f"vx={s['mean_vx']:5.2f} vy={s['mean_vy']:5.2f} yaw={s['mean_yaw']:5.2f} "
              f"rmse={s['rmse_all']:.2f} fail={s['fail_rate']*100:3.0f}% h={s['height']:.2f} "
              f"qd/limit(p99)={s['joint_speed_p99']:.2f} over={s['joint_speed_violation']*100:.0f}%")
        if a.video and mode == "ramp":
          render_video(env, out, cmd, s, os.path.join(
              a.out, f"{name}_vx{cmd[0]:g}_vy{cmd[1]:g}_yaw{cmd[2]:g}.mp4"))

  with open(os.path.join(a.out, "metrics.json"), "w") as f:
    json.dump(dict(num_envs=a.num_envs, steps=a.steps, skip=SKIP, seed=a.seed,
                   results=results), f, indent=2)
  print("saved", os.path.join(a.out, "metrics.json"))


if __name__ == "__main__":
  main()
