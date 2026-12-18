"""Side-by-side video: baseline vs B carrying a box, same command.

The box is DRAWN for viewing. In the physics it is extra mass fixed to the trunk
(see check_payload.py), so it cannot slide or fall off. The robot shown is a
typical one: a failing one if more than half of 128 failed, else a succeeding one.

Usage: python src/box_video.py [--kg 6] [--speed 2.5]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import jax
import mediapy
import mujoco
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from PIL import Image, ImageDraw

import eval_fixed as ef
from check_payload import BOX_HEIGHT, CKPTS, loaded_env


def frames_for(env, qpos, title):
  m = env.mj_model
  data = mujoco.MjData(m)
  renderer = mujoco.Renderer(m, height=480, width=640)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = trunk = m.body("trunk").id
  cam.distance, cam.azimuth, cam.elevation = 2.2, 110, -15
  frames = []
  for t in range(0, qpos.shape[0], 2):
    data.qpos[:] = qpos[t]
    mujoco.mj_forward(m, data)
    renderer.update_scene(data, camera=cam)
    scene = renderer.scene
    rot = data.xmat[trunk].reshape(3, 3)
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
        np.array([0.11, 0.08, 0.045]),
        data.xpos[trunk] + rot @ np.array([0, 0, BOX_HEIGHT]),
        data.xmat[trunk], np.array([0.85, 0.45, 0.1, 1], np.float32))
    scene.ngeom += 1
    img = Image.fromarray(renderer.render())
    d = ImageDraw.Draw(img)
    d.text((8, 8), title, fill=(0, 0, 0))
    d.text((8, 22), f"t={t * env.dt:4.1f}s  distance={np.linalg.norm(qpos[t, :2] - qpos[0, :2]):5.1f} m", fill=(0, 0, 0))
    frames.append(np.asarray(img))
  renderer.close()
  return frames


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--kg", type=float, default=6.0)
  p.add_argument("--speed", type=float, default=2.5)
  a = p.parse_args()

  cks = {k: ef.resolve_ckpt(v) for k, v in CKPTS.items()}
  env = loaded_env(a.kg)
  run = ef.build_rollout(env, ef.build_network(cks["baseline"]), 128)
  cmds = ef.schedule((a.speed, 0.0, 0.0), "ramp", 500)
  columns = []
  for name, ck in cks.items():
    out, alive_end = run(ppo_ckpt.load(ck), cmds, jax.random.PRNGKey(0))
    low = ((np.asarray(out["height"]) < ef.LOW_HEIGHT) & np.asarray(out["alive"]))[ef.SKIP:].mean(axis=0)
    failed = ~np.asarray(alive_end) | (low > 0.1)
    rate = failed.mean()
    robot = int(np.flatnonzero(failed == (rate > 0.5))[0])
    title = (f"{name}: {a.kg:g} kg box, command {a.speed:g} m/s | "
             f"{rate * 100:.0f}% of 128 robots failed")
    print(title, f"(showing robot {robot})", flush=True)
    columns.append(frames_for(env, np.asarray(out["qpos_all"])[:, robot], title))

  os.makedirs("runs/videos", exist_ok=True)
  path = f"runs/videos/box_{a.kg:g}kg_{a.speed:g}ms.mp4"
  mediapy.write_video(path, [np.hstack(f) for f in zip(*columns)], fps=1.0 / env.dt / 2)
  print("saved", path)


if __name__ == "__main__":
  main()
