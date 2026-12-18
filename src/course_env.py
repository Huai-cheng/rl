"""Training variants of the Go1 joystick task, switched on by a dict.

Keys (all optional):
  bump       terrain bump height in m (0 = flat). 60 x 60 m map tiled from the
             stock rough map, so robots cannot walk off within an episode.
  delay      True: half of the robots get their actions one step (20 ms) late.
  load_max   extra trunk mass U(0, load_max) kg, 10 cm above the trunk centre.
  dr         True: also apply the stock Playground domain randomisation.
  qd_penalty weight of a penalty on joint speed above 90 % of the Go1 limit
             (added into the `dof_pos_limits` term, whose weight is -1).
Pushes are the stock `pert_config`, set with --playground_config_overrides.

On terrain, foot clearance is measured above the local ground and the
`feet_height` term (which uses world height) is switched off.

`install(variant)` replaces the stock Go1JoystickFlatTerrain entry in this
process only.
"""
import functools
import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco_playground._src import locomotion
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import go1_constants as consts
from mujoco_playground._src.locomotion.go1 import joystick
from mujoco_playground._src.locomotion.go1 import randomize

NAME = "Go1JoystickFlatTerrain"
HALF, CELLS = 30.0, 768
QD_LIMIT = jp.array([30.1, 30.1, 20.06] * 4)
XML_PATH = os.path.join(os.path.dirname(__file__), "..", "runs", "auto", "terrain.xml")


def terrain_xml(height):
  text = consts.task_to_xml("rough_terrain").read_text()
  old = '<hfield name="hfield" file="assets/hfield.png" size="10 10 .05 1.0"/>'
  assert old in text
  return text.replace(old, f'<hfield name="hfield" nrow="{CELLS}" ncol="{CELLS}" '
                           f'size="{HALF} {HALF} {height} 1.0"/>')


def terrain_data():
  stock = mujoco.MjModel.from_xml_string(
      consts.task_to_xml("rough_terrain").read_text(), assets=go1_base.get_assets())
  base = stock.hfield_data.reshape(stock.hfield_nrow[0], stock.hfield_ncol[0])
  pad = CELLS - base.shape[0]
  return np.pad(base, ((pad // 2, pad - pad // 2),) * 2, mode="reflect")


class CourseJoystick(joystick.Joystick):

  def __init__(self, config=None, config_overrides=None, variant=None):
    self.variant = dict(variant or {})
    config = config if config is not None else joystick.default_config()
    bump = float(self.variant.get("bump", 0.0))
    if bump:
      os.makedirs(os.path.dirname(XML_PATH), exist_ok=True)
      with open(XML_PATH, "w") as f:
        f.write(terrain_xml(bump))
      original = consts.task_to_xml
      from etils import epath
      consts.task_to_xml = lambda task: (
          epath.Path(XML_PATH) if task == "rough_course" else original(task))
      try:
        super().__init__("rough_course", config, config_overrides)
      finally:
        consts.task_to_xml = original
      data = terrain_data()
      self._mj_model.hfield_data[:] = data.ravel()
      self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
      self._ground = jp.asarray(data * bump)
      self._init_q = self._init_q.at[2].add(bump)
      self._config.reward_config.scales.feet_height = 0.0
    else:
      super().__init__("flat_terrain", config, config_overrides)
      self._ground = None

  def reset(self, rng):
    rng, key = jax.random.split(rng)
    state = super().reset(rng)
    late = jax.random.bernoulli(key, 0.5) & bool(self.variant.get("delay"))
    state.info["delayed"] = late
    state.info["new_action"] = jp.zeros(self.action_size)
    return state

  def step(self, state, action):
    applied = jp.where(state.info["delayed"], state.info["last_act"], action)
    state.info["new_action"] = action
    state = super().step(state, applied)
    # the observation's "last action" stays what the policy actually output
    state.info["last_act"] = action
    return state

  def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
    r = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
    r["action_rate"] = jp.sum(jp.square(info["new_action"] - info["last_act"]))
    weight = self.variant.get("qd_penalty", 0.0)
    if weight:
      excess = jp.clip(jp.abs(data.qvel[6:]) - 0.9 * QD_LIMIT, 0.0, None)
      r["dof_pos_limits"] = r["dof_pos_limits"] + weight * jp.sum(excess)
    return r

  def _cost_feet_clearance(self, data):
    if self._ground is None:
      return super()._cost_feet_clearance(data)
    feet_vel = data.sensordata[self._foot_linvel_sensor_adr]
    vel_norm = jp.sqrt(jp.linalg.norm(feet_vel[..., :2], axis=-1))
    pos = data.site_xpos[self._feet_site_id]
    idx = jp.clip(jp.round((pos[..., :2] + HALF) / (2 * HALF) * (CELLS - 1)),
                  0, CELLS - 1).astype(jp.int32)
    above = pos[..., 2] - self._ground[idx[..., 1], idx[..., 0]]
    delta = jp.abs(above - self._config.reward_config.max_foot_height)
    return jp.sum(delta * vel_norm)


def make_randomizer(variant):
  use_dr, load_max = bool(variant.get("dr")), float(variant.get("load_max", 0.0))

  def randomizer(model, rng):
    keys = jax.vmap(lambda k: jax.random.split(k, 2))(rng)
    n = rng.shape[0]
    if use_dr:
      model_v, in_axes = randomize.domain_randomize(model, keys[:, 0])
      mass, ipos = model_v.body_mass, model_v.body_ipos
    else:
      in_axes = jax.tree_util.tree_map(lambda x: None, model).tree_replace(
          {"body_mass": 0, "body_ipos": 0})
      mass = jp.broadcast_to(model.body_mass, (n,) + model.body_mass.shape)
      ipos = jp.broadcast_to(model.body_ipos, (n,) + model.body_ipos.shape)
      model_v = model
    if load_max:
      load = jax.vmap(lambda k: jax.random.uniform(k, maxval=load_max))(keys[:, 1])
      m0 = mass[:, 1]
      com = (m0[:, None] * ipos[:, 1] + load[:, None] * jp.array([0.0, 0.0, 0.1])) \
          / (m0 + load)[:, None]
      mass = mass.at[:, 1].set(m0 + load)
      ipos = ipos.at[:, 1].set(com)
    return model_v.tree_replace({"body_mass": mass, "body_ipos": ipos}), in_axes

  return randomizer


def install(variant):
  locomotion._envs[NAME] = functools.partial(CourseJoystick, variant=variant)
  locomotion._randomizer[NAME] = make_randomizer(variant)
  print(f"course_env variant: {variant}", flush=True)
