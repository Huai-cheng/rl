"""Launcher for MuJoCo Playground 0.2.0 training on a new JAX.

Brax 0.14.2 calls jax.device_put_replicated, which JAX 0.12 removed.
This shim re-creates it (the documented drop-in: stack along a new leading axis,
shard that axis across the devices), then runs the unchanged upstream script.

Usage: python src/run_train.py [same flags as train_jax_ppo.py]
"""
import os
import runpy
import sys

import jax
import jax.numpy as jnp
import numpy as np

SCRIPT = os.path.expanduser(
    "~/rl_robot/third_party/mujoco_playground/rss2025/learning/train_jax_ppo.py"
)


def _device_put_replicated(tree, devices):
  devices = list(devices)
  mesh = jax.sharding.Mesh(np.array(devices), ("d",))
  sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))

  def put(x):
    x = jnp.asarray(x)
    stacked = jnp.broadcast_to(x, (len(devices),) + x.shape)
    return jax.device_put(stacked, sharding)

  return jax.tree_util.tree_map(put, tree)


jax.device_put_replicated = _device_put_replicated

if __name__ == "__main__":
  if os.environ.get("GO1_VARIANT"):  # training variants, see course_env.py
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import json

    import course_env
    course_env.install(json.loads(os.environ["GO1_VARIANT"]))
  sys.path.insert(0, os.path.dirname(SCRIPT))
  sys.argv[0] = SCRIPT
  runpy.run_path(SCRIPT, run_name="__main__")
