"""Obstacle course demo for trained Go1 policies, in plain (CPU) MuJoCo.

The policies were trained in MJX. Here they run in the C simulator with the
48-number observation rebuilt by hand, so this is also a sim-to-sim check.

Course (straight, 24 m): flat -> bumps 4, 6, 8, 10 cm -> finish. A loose box
rides on a shallow tray and can really fall off. Balls are thrown from the side.
The straight line comes from a small steering loop on top of the policy; it uses
the simulator's true position (a real robot would need localisation).

  python src/demo_course.py --check            # sim-to-sim check on flat ground
  python src/demo_course.py --trials 20        # success counts, both policies
  python src/demo_course.py --video            # side-by-side video
  python src/demo_course.py --live             # drive it in a window
Options: --box <kg> (0 = no box), --speed <m/s>, --no-balls

Live keys: Up/Down speed, Left/Right change lane, Enter throw a ball,
Delete restart.
"""
import argparse
import json
import os
import sys
import time

LIVE = "--live" in sys.argv
os.environ["MUJOCO_GL"] = "glfw" if LIVE else "egl"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(__file__))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

import eval_fixed as ef
from check_payload import CKPTS

DT, SUBSTEPS, ACTION_SCALE = 0.02, 5, 0.5
DEFAULT_POSE = np.array([0.1, 0.9, -1.8, -0.1, 0.9, -1.8] * 2)
NOISE = dict(linvel=0.1, gyro=0.2, gravity=0.05, joint_pos=0.03, joint_vel=1.5)
X0, X1, HALF_Y, TOP = -3.0, 29.0, 3.0, 0.10
FINISH = 24.0
SECTIONS = [(3.0, 0.04), (8.0, 0.06), (13.0, 0.08), (18.0, 0.10), (23.0, 0.0)]
COLOURS = [(0.3, 0.8, 0.3), (0.95, 0.85, 0.2), (1.0, 0.55, 0.1), (0.9, 0.2, 0.15),
           (0.2, 0.5, 1.0)]
BALL_AT = (2.0, 10.5, 24.5)  # throw when the dog passes these x positions
NBALLS, BALL_MASS = 4, 1.5

SCENE = f"""
<mujoco model="go1 course">
  <include file="go1_mjx_feetonly.xml"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <rgba haze="0.78 0.85 0.92 1"/>
    <map fogstart="8" fogend="30"/>
  </visual>
  <statistic center="0 0 0.1" extent="3"/>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.36 0.58 0.88" rgb2="0.85 0.9 0.96" width="512" height="3072"/>
    <texture type="2d" name="sand" builtin="flat" rgb1="0.80 0.70 0.52" mark="random" markrgb="0.55 0.45 0.30" random="0.12" width="512" height="512"/>
    <material name="ground" texture="sand" texuniform="true" texrepeat="1 1" reflectance="0"/>
    <hfield name="course" nrow="77" ncol="411" size="{(X1 - X0) / 2} {HALF_Y} {TOP} 0.2"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 5" dir="0.55 0.35 -0.6" diffuse="0.7 0.66 0.58" castshadow="true"/>
    <geom name="floor" type="hfield" hfield="course" pos="{(X0 + X1) / 2} 0 0" material="ground"
          contype="1" conaffinity="0" priority="1" friction="0.6"/>
  </worldbody>
  <include file="sensor_feet.xml"/>
</mujoco>
"""


def amplitude(x):
  """Bump height at x, blended over 0.5 m at each section start."""
  amp = np.zeros_like(x)
  for start, height in SECTIONS:
    w = np.clip((x - start) / 0.5, 0, 1)
    amp = amp * (1 - w) + height * w
  return amp


def box_geom(size, pos, rgba, name="", contype=0, conaffinity=0, mass=0.0):
  fmt = lambda v: " ".join(f"{x:g}" for x in v)
  name = f' name="{name}"' if name else ""
  return (f'<geom{name} type="box" size="{fmt(size)}" pos="{fmt(pos)}" rgba="{fmt(rgba)}" '
          f'contype="{contype}" conaffinity="{conaffinity}" mass="{mass:g}" group="1" '
          f'condim="3" friction="1 0.005 0.0001"/>')


def build_model(box_kg, flat=False):
  assets = go1_base.get_assets()

  # Added to the trunk. The robot's inertia comes from its <inertial> tag, so
  # these geoms add no mass. The shell touches ground and balls only.
  extra = [box_geom([0.18, 0.09, 0.055], [0, 0, 0], [0, 0, 0, 0], "shell", contype=4, conaffinity=1)]
  world = []
  if box_kg > 0:
    tray = [0.75, 0.75, 0.78, 1]
    for size, pos in [([0.13, 0.09, 0.005], [0, 0, 0.065]),
                      ([0.13, 0.004, 0.012], [0, 0.09, 0.08]), ([0.13, 0.004, 0.012], [0, -0.09, 0.08]),
                      ([0.004, 0.09, 0.012], [0.13, 0, 0.08]), ([0.004, 0.09, 0.012], [-0.13, 0, 0.08])]:
      extra.append(box_geom(size, pos, tray, contype=2))
    world.append('<body name="cargo" pos="0 0 1"><freejoint name="cargo_joint"/>'
                 + box_geom([0.09, 0.065, 0.045], [0, 0, 0], [0.9, 0.45, 0.08, 1],
                            conaffinity=3, mass=box_kg) + "</body>")
  robot = assets["go1_mjx_feetonly.xml"].decode()
  assert robot.count("<freejoint/>") == 1
  assets["go1_course_robot.xml"] = robot.replace("<freejoint/>", "<freejoint/>" + "".join(extra)).encode()

  for i in range(NBALLS):
    world.append(f'<body name="ball{i}" pos="{-30 - i} 0 1" gravcomp="1"><freejoint name="ball{i}_joint"/>'
                 f'<geom type="sphere" size="0.09" mass="{BALL_MASS}" rgba="0.85 0.12 0.1 1" '
                 f'contype="0" conaffinity="5" condim="3"/></body>')

  def deco(size, pos, rgba):  # scenery, no collisions
    world.append(box_geom(size, pos, rgba))

  if not flat:
    for x in range(0, int(FINISH) + 1):
      for side in (-1.4, 1.4):
        deco([0.025, 0.025, 0.16], [x, side, 0.16], [0.95, 0.95, 0.95, 1])
    for (start, _), colour in zip(SECTIONS, COLOURS):
      deco([0.05, 0.05, 0.45], [start, 1.4, 0.45], [*colour, 1])
      deco([0.28, 0.012, 0.13], [start + 0.3, 1.4, 0.8], [*colour, 1])
      deco([0.06, 1.4, 0.004], [start, 0, 0.004], [*colour, 0.85])
    for side in (-1.4, 1.4):
      deco([0.05, 0.05, 0.9], [FINISH, side, 0.9], [0.1, 0.1, 0.1, 1])
    for i in range(14):
      for j in range(2):
        shade = 0.95 if (i + j) % 2 else 0.05
        deco([0.04, 0.1, 0.1], [FINISH, -1.3 + 0.2 * i, 1.55 + 0.2 * j], [shade, shade, shade, 1])

  xml = SCENE.replace("go1_mjx_feetonly.xml", "go1_course_robot.xml").replace(
      "  </worldbody>", "".join(world) + "\n  </worldbody>")
  m = mujoco.MjModel.from_xml_string(xml, assets=assets)
  m.opt.timestep = 0.004
  m.opt.ccd_iterations = 20
  # more accurate contact solver than the training setting (1 iteration)
  m.opt.iterations, m.opt.ls_iterations = 20, 20
  m.dof_damping[6:18] = 0.5
  m.actuator_gainprm[:, 0] = 35.0
  m.actuator_biasprm[:, 1] = -35.0

  # Bumps: tile the stock rough-terrain map and scale it section by section.
  stock = mujoco.MjModel.from_xml_string(
      consts.task_to_xml("rough_terrain").read_text(), assets=assets)
  base = stock.hfield_data.reshape(stock.hfield_nrow[0], stock.hfield_ncol[0])
  nrow, ncol = m.hfield_nrow[0], m.hfield_ncol[0]
  bumps = base[np.ix_(np.arange(nrow) % base.shape[0], np.arange(ncol) % base.shape[1])]
  xs = np.linspace(X0, X1, ncol)
  height = np.zeros_like(bumps) if flat else bumps * amplitude(xs)[None, :]
  m.hfield_data[:] = (height / TOP).ravel()
  return m, height


class Run:
  """One robot on the course."""

  def __init__(self, model, height, policy, box_kg, speed, seed, balls=True):
    self.m, self.height, self.policy = model, height, policy
    self.box_kg, self.speed, self.balls = box_kg, speed, balls
    self.d = mujoco.MjData(model)
    self.imu = model.site("imu").id
    self.reset(seed)

  def reset(self, seed):
    m, d = self.m, self.d
    self.rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    y, yaw = self.rng.uniform(-0.15, 0.15, 2)
    d.qpos[:3] = [0, y, 0.30]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qpos[7:19] = DEFAULT_POSE
    d.ctrl[:] = DEFAULT_POSE
    if self.box_kg > 0:
      adr = m.joint("cargo_joint").qposadr[0]
      d.qpos[adr:adr + 7] = [0, y, 0.30 + 0.117, *d.qpos[3:7]]
    for i in range(NBALLS):
      adr = m.joint(f"ball{i}_joint").qposadr[0]
      d.qpos[adr:adr + 7] = [-30 - i, 0, 1, 1, 0, 0, 0]
      m.body_gravcomp[m.body(f"ball{i}").id] = 1.0
    mujoco.mj_forward(m, d)
    self.acts = [np.zeros(12), np.zeros(12)]  # a(t-2), a(t-1)
    self.cmd_vx, self.lane, self.thrown, self.next_ball = 0.0, 0.0, 0, 0
    self.low_steps, self.fell, self.box_lost, self.finished = 0, False, False, False
    self.max_x, self.t = 0.0, 0.0

  def ground(self, x, y):
    nrow, ncol = self.height.shape
    col = int(np.clip(round((x - X0) / (X1 - X0) * (ncol - 1)), 0, ncol - 1))
    row = int(np.clip(round((y + HALF_Y) / (2 * HALF_Y) * (nrow - 1)), 0, nrow - 1))
    return self.height[row, col]

  def throw(self):
    m, d = self.m, self.d
    i = self.thrown % NBALLS
    side = self.rng.choice([-1.0, 1.0])
    flight = 0.28
    pos, vel = d.qpos[:3].copy(), d.qvel[:3].copy()
    start = np.array([pos[0] + vel[0] * flight, pos[1] + 1.7 * side, pos[2] + 0.05])
    qadr = m.joint(f"ball{i}_joint").qposadr[0]
    vadr = m.joint(f"ball{i}_joint").dofadr[0]
    d.qpos[qadr:qadr + 7] = [*start, 1, 0, 0, 0]
    d.qvel[vadr:vadr + 6] = [0, -side * 1.7 / flight, 9.81 * flight / 2, 0, 0, 0]
    m.body_gravcomp[m.body(f"ball{i}").id] = 0.0
    self.thrown += 1

  def observe(self, command):
    d = self.d

    def noisy(x, key):
      return x + self.rng.uniform(-1, 1, x.shape) * NOISE[key]

    gravity = d.site_xmat[self.imu].reshape(3, 3).T @ np.array([0, 0, -1.0])
    state = np.concatenate([
        noisy(d.sensor("local_linvel").data, "linvel"),
        noisy(d.sensor("gyro").data, "gyro"),
        noisy(gravity, "gravity"),
        noisy(d.qpos[7:19], "joint_pos") - DEFAULT_POSE,
        noisy(d.qvel[6:18], "joint_vel"),
        self.acts[0],  # the training env's "last action" is two decisions old
        command,
    ])
    return {"state": jnp.asarray(state, jnp.float32),
            "privileged_state": jnp.zeros(123, jnp.float32)}

  def step(self):
    d = self.d
    w, x, y, z = d.qpos[3:7]
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    wanted = np.clip(-0.8 * (d.qpos[1] - self.lane), -0.5, 0.5)
    yaw_cmd = np.clip(1.5 * np.angle(np.exp(1j * (wanted - heading))), -1, 1)
    self.cmd_vx += np.clip(self.speed - self.cmd_vx, -DT, DT)
    command = np.array([self.cmd_vx, 0.0, 0.0 if self.fell else yaw_cmd])
    action = np.asarray(self.policy(self.observe(command), jax.random.PRNGKey(0))[0])
    self.acts = [self.acts[1], action]
    d.ctrl[:] = DEFAULT_POSE + ACTION_SCALE * action
    for _ in range(SUBSTEPS):
      mujoco.mj_step(self.m, d)
    self.t += DT
    self.judge()

  def judge(self):
    d = self.d
    pos = d.qpos[:3]
    if self.balls and self.next_ball < len(BALL_AT) and pos[0] > BALL_AT[self.next_ball]:
      self.throw()
      self.next_ball += 1
    low = pos[2] - self.ground(pos[0], pos[1]) < 0.15
    self.low_steps = self.low_steps + 1 if low else 0
    if d.sensor("upvector").data[2] < 0.4 or self.low_steps > 25:
      self.fell = True
    if self.box_kg > 0:
      rot = d.xmat[self.m.body("trunk").id].reshape(3, 3)
      rel = rot.T @ (d.xpos[self.m.body("cargo").id] - d.xpos[self.m.body("trunk").id])
      if abs(rel[0]) > 0.2 or abs(rel[1]) > 0.16 or rel[2] < 0.03:
        self.box_lost = True
    if not self.fell:
      self.max_x = max(self.max_x, float(pos[0]))
      self.finished = self.finished or pos[0] >= FINISH + 1.0


def load_policies(items=None):
  ckpts = dict(item.split("=", 1) for item in items) if items else CKPTS
  return {name: jax.jit(ef.load_policy(ef.resolve_ckpt(path))) for name, path in ckpts.items()}


def episode(run, limit=45.0, on_step=None):
  end = None
  while run.t < limit:
    run.step()
    if on_step:
      on_step(run)
    if end is None and (run.fell or run.finished):
      end = run.t + 2.0  # keep going a little so a fall is visible
    if end is not None and run.t >= end:
      break


def check(policies, speed):
  m, height = build_model(0.0, flat=True)
  for name, policy in policies.items():
    run = Run(m, height, policy, 0.0, speed, seed=0, balls=False)
    for _ in range(500):
      run.step()
    x0, t0 = run.d.qpos[0], run.t
    for _ in range(500):
      run.step()
    print(f"{name:8s} flat, command {speed} m/s: {(run.d.qpos[0] - x0) / (run.t - t0):.2f} m/s, "
          f"sideways offset {run.d.qpos[1]:+.2f} m, fell={run.fell}")


def trials(policies, a):
  m, height = build_model(a.box)
  results = {}
  for name, policy in policies.items():
    rows = []
    for seed in range(a.seed_start, a.seed_start + a.trials):
      run = Run(m, height, policy, a.box, a.speed, seed, balls=not a.no_balls)
      episode(run)
      rows.append(dict(seed=seed, finished=bool(run.finished), fell=bool(run.fell),
                       box_lost=bool(run.box_lost), distance=min(run.max_x, FINISH)))
    results[name] = rows
    n = len(rows)
    delivered = sum(r["finished"] and not r["box_lost"] for r in rows)
    print(f"{name:8s} box={a.box:g} kg speed={a.speed} balls={not a.no_balls}: "
          f"finished {sum(r['finished'] for r in rows)}/{n}, delivered with box {delivered}/{n}, "
          f"fell {sum(r['fell'] for r in rows)}/{n}, box dropped {sum(r['box_lost'] for r in rows)}/{n}, "
          f"median distance {np.median([r['distance'] for r in rows]):.1f} m", flush=True)
  return results


def video(policies, a):
  import mediapy
  from PIL import Image, ImageDraw, ImageFont

  m, height = build_model(a.box)
  renderer = mujoco.Renderer(m, height=480, width=1280, max_geom=3000)
  big, small = ImageFont.load_default(size=26), ImageFont.load_default(size=20)
  results = trials(policies, a)
  titles = dict(baseline="STOCK MODEL", B="MODEL B (trained longer, faster commands)")
  columns = []
  paint = dict(baseline=[0.86, 0.87, 0.9, 1], B=[0.2, 0.5, 0.95, 1])
  for name, policy in policies.items():
    m.mat_rgba[m.material("dark").id] = paint.get(name, paint["B"])
    rows = results[name]
    # Show a typical run: if at least half of the tries succeeded, the middle
    # successful one; otherwise the middle run by distance (a typical failure).
    wins = [r for r in rows if r["finished"] and not r["fell"] and not r["box_lost"]]
    if len(wins) * 2 >= len(rows):
      seed = wins[len(wins) // 2]["seed"]
    else:
      seed = sorted(rows, key=lambda r: (r["distance"], r["finished"], not r["box_lost"]))[len(rows) // 2]["seed"]
    done = sum(r["finished"] for r in rows)
    frames = []
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.3, 55, -18

    def grab(run, frames=frames, cam=cam, name=name, done=done):
      if int(round(run.t / DT)) % 2:
        return
      x = run.d.qpos[0]
      cam.lookat[:] = [x + 0.5, 0.0, 0.22]
      renderer.update_scene(run.d, camera=cam)
      img = Image.fromarray(renderer.render())
      draw = ImageDraw.Draw(img)
      bump = amplitude(np.array(x)) * 100
      draw.rectangle([0, 0, 1280, 66], fill=(15, 20, 30))
      draw.text((14, 4), titles.get(name, "OURS: " + name), font=big, fill=(255, 255, 255))
      status = "FELL" if run.fell else "FINISHED" if run.finished else "running"
      box = ("  box DROPPED" if run.box_lost else
             f"  box {run.box_kg:g} kg on board" if run.box_kg and not run.fell else "")
      draw.text((14, 36), f"{min(x, FINISH):4.1f} / {FINISH:.0f} m   bumps {bump:2.0f} cm   {status}{box}",
                font=small, fill=(255, 120, 110) if run.fell else (200, 230, 255))
      draw.text((860, 36), f"completes the course {done}/{len(results[name])} tries",
                font=small, fill=(255, 220, 130))
      frames.append(np.asarray(img))

    episode(Run(m, height, policy, a.box, a.speed, seed, balls=not a.no_balls), on_step=grab)
    columns.append(frames)

  longest = max(len(c) for c in columns)
  for c in columns:
    c.extend([c[-1]] * (longest - len(c)))
  os.makedirs("runs/videos", exist_ok=True)
  path = a.out or "runs/videos/obstacle_course.mp4"
  mediapy.write_video(path, [np.vstack(f) for f in zip(*columns)], fps=25)
  print("saved", path)


def live(policies, a):
  import mujoco.viewer

  m, height = build_model(a.box)
  m.mat_rgba[m.material("dark").id] = [0.2, 0.5, 0.95, 1]
  run = Run(m, height, policies[a.policy], a.box, 0.0, seed=0, balls=not a.no_balls)
  restart = [False]

  def on_key(code):
    if code == 265:
      run.speed = min(run.speed + 0.5, 2.5)
    elif code == 264:
      run.speed = max(run.speed - 0.5, 0.0)
    elif code == 263:
      run.lane = min(run.lane + 0.4, 0.8)
    elif code == 262:
      run.lane = max(run.lane - 0.4, -0.8)
    elif code == 257:
      run.throw()
    elif code == 261:
      restart[0] = True
    print(f"speed {run.speed:.1f} m/s, lane {run.lane:+.1f} m")

  with mujoco.viewer.launch_passive(m, run.d, key_callback=on_key) as viewer:
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.0, 52, -18
    print("ready: click the window, press Up twice. Enter = throw a ball, Delete = restart")
    while viewer.is_running():
      t0 = time.time()
      with viewer.lock():
        if restart[0]:
          speed = run.speed
          run.reset(0)
          run.speed, restart[0] = speed, False
        run.step()
        viewer.cam.lookat[:] = [run.d.qpos[0] + 0.4, 0, 0.2]
      viewer.sync()
      time.sleep(max(0.0, DT - (time.time() - t0)))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--check", action="store_true")
  p.add_argument("--video", action="store_true")
  p.add_argument("--live", action="store_true")
  p.add_argument("--trials", type=int, default=20)
  p.add_argument("--box", type=float, default=3.0)
  p.add_argument("--speed", type=float, default=1.0)
  p.add_argument("--no-balls", action="store_true")
  p.add_argument("--policy", default="B")
  p.add_argument("--ckpt", nargs="+", help="name=path, replaces the default two models")
  p.add_argument("--seed-start", type=int, default=0)
  p.add_argument("--out", help="output file (JSON for trials, mp4 for --video)")
  a = p.parse_args()

  policies = load_policies(a.ckpt)
  if a.check:
    check(policies, a.speed)
  elif a.live:
    live(policies, a)
  elif a.video:
    video(policies, a)
  else:
    out = trials(policies, a)
    tag = f"box{a.box:g}_v{a.speed:g}{'_noballs' if a.no_balls else ''}"
    path = a.out or f"runs/course/{tag}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
      json.dump(out, f, indent=2)


if __name__ == "__main__":
  main()
