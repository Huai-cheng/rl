"""Drive a trained Go1 policy live in a MuJoCo window.

  python src/play_live.py                      # best policy so far (B)
  python src/play_live.py --ckpt <dir> --box 4 # carry 4 kg

Keys (click the window first):
  Up / Down      forward speed target +/- 0.5 m/s
  Left / Right   turn rate target +/- 0.5 rad/s
  Space          stop
The command moves towards the target gradually (1 m/s per second), because B
cannot start from standstill into a high speed. With zero turn target, a small
heading-hold loop keeps it running straight. The robot resets if it flips.
"""
import argparse
import os
import sys
import time

os.environ["MUJOCO_GL"] = "glfw"          # a window, even if egl was exported
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # 1 robot: CPU is ~10x faster
sys.path.insert(0, os.path.dirname(__file__))

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

import check_payload
import eval_fixed as ef

BEST = "logs/exp_warm35/Go1JoystickFlatTerrain-20261207-015937-warm35_s0/checkpoints"
UP, DOWN, LEFT, RIGHT, SPACE = 265, 264, 263, 262, 32


def heading(q):
  w, x, y, z = q[3:7]
  return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ckpt", default=BEST)
  p.add_argument("--box", type=float, default=0.0, help="payload in kg")
  p.add_argument("--test", action="store_true", help="no window; measure speed")
  a = p.parse_args()

  env = check_payload.loaded_env(a.box)
  policy = jax.jit(ef.load_policy(ef.resolve_ckpt(a.ckpt)))
  reset, step = jax.jit(env.reset), jax.jit(env.step)
  key = jax.random.PRNGKey(0)
  target = np.zeros(2)   # forward speed, turn rate
  cmd = np.zeros(2)

  def on_key(code):
    if code == UP:
      target[0] = min(target[0] + 0.5, 4.0)
    elif code == DOWN:
      target[0] = max(target[0] - 0.5, -1.0)
    elif code == LEFT:
      target[1] = min(target[1] + 0.5, 1.0)
    elif code == RIGHT:
      target[1] = max(target[1] - 0.5, -1.0)
    elif code == SPACE:
      target[:] = 0
    print(f"target: speed {target[0]:+.1f} m/s, turn {target[1]:+.1f} rad/s")

  def advance(state, ref):
    nonlocal key
    cmd[:] += np.clip(target - cmd, -env.dt, env.dt)
    qpos = np.asarray(state.data.qpos)
    yaw = cmd[1]
    if target[1] == 0 and abs(cmd[1]) < 1e-6:
      err = np.angle(np.exp(1j * (ref - heading(qpos))))
      yaw = float(np.clip(0.5 * err, -1, 1))
    else:
      ref = heading(qpos)
    info = dict(state.info)
    info["command"] = jnp.array([cmd[0], 0.0, yaw], jnp.float32)
    info["steps_until_next_cmd"] = jnp.full_like(info["steps_until_next_cmd"], 10**9)
    state = state.replace(info=info)
    key, sub = jax.random.split(key)
    state = step(state, policy(state.obs, sub)[0])
    if float(state.done) > 0.5:
      state = reset(sub)
      cmd[:] = 0
      ref = heading(np.asarray(state.data.qpos))
    return state, ref

  print("loading and compiling (about a minute)...", flush=True)
  state = reset(key)
  ref = heading(np.asarray(state.data.qpos))
  state, ref = advance(state, ref)

  if a.test:
    target[0] = 2.0
    for _ in range(50):
      state, ref = advance(state, ref)
    start = time.time()
    for _ in range(300):
      state, ref = advance(state, ref)
    ms = (time.time() - start) / 300 * 1000
    print(f"{ms:.1f} ms per control step (real time needs <= {env.dt*1000:.0f} ms); "
          f"device {jax.devices()[0].platform}; command now {cmd[0]:.1f} m/s")
    return

  data = mujoco.MjData(env.mj_model)
  with mujoco.viewer.launch_passive(env.mj_model, data, key_callback=on_key) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = env.mj_model.body("trunk").id
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 120, -20
    print("ready: click the window, press Up a few times")
    while viewer.is_running():
      t0 = time.time()
      state, ref = advance(state, ref)
      data.qpos[:] = np.asarray(state.data.qpos)
      mujoco.mj_forward(env.mj_model, data)
      viewer.sync()
      time.sleep(max(0.0, env.dt - (time.time() - t0)))


if __name__ == "__main__":
  main()
