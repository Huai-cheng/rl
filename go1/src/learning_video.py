"""One video of the dog learning: saved checkpoints, all told "forward 1.0 m/s".

Early stages come from the short smoke-test run, later ones from the baseline
run (same settings and seed, but two separate runs).
"""
import glob
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(__file__))

import jax
import mediapy
import mujoco
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco_playground import registry
from PIL import Image, ImageDraw, ImageFont

import eval_fixed as ef

CMD, STEPS = (1.0, 0.0, 0.0), 250  # 5 s per stage


def main():
  smoke = glob.glob("logs/smoke/*211045*/checkpoints")[0]
  base = glob.glob("logs/baseline/*baseline_s0/checkpoints")[0]
  stages = [(smoke, s) for s in (1638400, 4915200, 6553600, 9830400, 14745600)]
  stages += [(base, s) for s in (45875200, 206438400)]

  env = registry.load("Go1JoystickFlatTerrain", config_overrides={"impl": "jax"})
  paths = [os.path.abspath(f"{d}/{s:012d}") for d, s in stages]
  run = ef.build_rollout(env, ef.build_network(paths[0]), 1)
  data = mujoco.MjData(env.mj_model)
  renderer = mujoco.Renderer(env.mj_model, height=480, width=640)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
  cam.trackbodyid = env.mj_model.body("trunk").id
  cam.distance, cam.azimuth, cam.elevation = 1.8, 90, -15
  font = ImageFont.load_default(size=22)

  frames = []
  for (_, step), path in zip(stages, paths):
    out, _ = run(ppo_ckpt.load(path), ef.schedule(CMD, "step", STEPS), jax.random.PRNGKey(0))
    qpos, vx = np.asarray(out["qpos"]), np.asarray(out["vx"])[:, 0]
    for t in range(0, STEPS, 2):
      data.qpos[:] = qpos[t]
      mujoco.mj_forward(env.mj_model, data)
      renderer.update_scene(data, camera=cam)
      img = Image.fromarray(renderer.render())
      d = ImageDraw.Draw(img)
      d.text((12, 10), f"trained for {step/1e6:.0f}M steps", fill=(0, 0, 0), font=font)
      d.text((12, 38), f"told: 1.0 m/s   doing: {vx[t]:+.1f} m/s", fill=(0, 0, 0), font=font)
      frames.append(np.asarray(img))
    print(f"{step/1e6:6.1f}M steps: mean speed last 3 s = {vx[100:].mean():+.2f} m/s", flush=True)

  os.makedirs("runs/videos", exist_ok=True)
  mediapy.write_video("runs/videos/learning_progress.mp4", frames, fps=25)
  print("saved runs/videos/learning_progress.mp4")


if __name__ == "__main__":
  main()
