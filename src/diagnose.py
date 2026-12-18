"""Why does a policy stand still? Reward accounting + behaviour checks.

For each (checkpoint, forward command, mode) it reports achieved speed, torso
height, uprightness and every scaled reward term, all with the STOCK reward
(tracking_sigma 0.25) so that different policies are directly comparable.

  mode step      : full command from standstill (what eval_fixed does)
  mode ramp      : command rises 0 -> target over 3 s
  mode sampled   : like step, but stochastic actions (as during training)
Statistics use steps >= 200 (after 4 s) of a 500-step (10 s) rollout.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco_playground import registry

import eval_fixed as ef

N, T, SKIP, RAMP = 64, 500, 200, 150
BASE = "logs/baseline/Go1JoystickFlatTerrain-20261206-225957-baseline_s0/checkpoints"


def main():
  names = dict(
      baseline=BASE,
      A_scratch4=sys.argv[1],
      B_warm35=sys.argv[2],
  )
  cks = {k: ef.resolve_ckpt(v) for k, v in names.items()}
  env = registry.load("Go1JoystickFlatTerrain", config_overrides={"impl": "jax"})
  make_inf = ef.build_network(cks["baseline"])
  params = {k: ppo_ckpt.load(v) for k, v in cks.items()}
  reset = jax.jit(jax.vmap(env.reset))
  vstep = jax.vmap(env.step)

  def make_run(deterministic):
    def run(p, cmds, key):
      keys = jax.random.split(key, N + 1)
      state = reset(keys[:N])
      policy = jax.vmap(make_inf(p, deterministic=deterministic))

      def with_cmd(st, c):
        info = dict(st.info)
        info["command"] = jnp.broadcast_to(c, (N, 3))
        info["steps_until_next_cmd"] = jnp.full_like(
            info["steps_until_next_cmd"], 10**9)
        return st.replace(info=info)

      def body(carry, c):
        st, alive, k = carry
        k, sub = jax.random.split(k)
        st = with_cmd(st, c)
        act = policy(st.obs, jax.random.split(sub, N))[0]
        st = vstep(st, act)
        out = {m[7:]: v for m, v in st.metrics.items() if m.startswith("reward/")}
        out.update(
            _vx=jax.vmap(env.get_local_linvel)(st.data)[:, 0],
            _height=st.data.qpos[:, 2],
            _upz=jax.vmap(env.get_upvector)(st.data)[:, 2],
            _reward=st.reward / env.dt,
            _alive=alive,
        )
        return (st, alive & (st.done < 0.5), k), out

      init = (with_cmd(state, cmds[0]), jnp.ones(N, bool), keys[-1])
      return jax.lax.scan(body, init, cmds)[1]
    return jax.jit(run)

  runs = {True: make_run(True), False: make_run(False)}
  results = []
  for cmd in (1.0, 2.0, 2.5, 3.0):
    for name in names:
      for mode in ("step", "ramp", "sampled"):
        vx = np.full(T, cmd, np.float32)
        if mode == "ramp":
          vx[:RAMP] = np.linspace(0, cmd, RAMP)
        cmds = jnp.stack([jnp.asarray(vx), jnp.zeros(T), jnp.zeros(T)], axis=1)
        out = runs[mode != "sampled"](params[name], cmds, jax.random.PRNGKey(0))
        alive = np.asarray(out.pop("_alive"))[SKIP:]
        n = max(alive.sum(), 1)
        row = {k: float((np.asarray(v)[SKIP:] * alive).sum() / n) for k, v in out.items()}
        row.update(policy=name, cmd=cmd, mode=mode,
                   low=float(((np.asarray(out["_height"])[SKIP:] < 0.2) * alive).sum() / n))
        results.append(row)
        print(f"cmd {cmd:.1f} {name:11s} {mode:8s} vx={row['_vx']:5.2f} "
              f"height={row['_height']:.2f} upz={row['_upz']:.2f} low={row['low']*100:3.0f}% "
              f"reward/s={row['_reward']:.2f}", flush=True)
  os.makedirs("runs/diagnose", exist_ok=True)
  json.dump(results, open("runs/diagnose/results.json", "w"), indent=1)

  print("\nPer-term reward (scaled, per unit time), mode=step")
  terms = [k for k in results[0] if not k.startswith("_") and k not in ("policy", "cmd", "mode", "low")]
  for cmd in (2.0, 3.0):
    cols = [r for r in results if r["cmd"] == cmd and r["mode"] == "step"]
    print(f"\ncommand {cmd} m/s      " + "".join(f"{r['policy']:>12s}" for r in cols))
    for t in terms:
      print(f"  {t:18s}" + "".join(f"{r[t]:12.3f}" for r in cols))
    print(f"  {'SUM (unclipped)':18s}" + "".join(f"{sum(r[t] for t in terms):12.3f}" for r in cols))


if __name__ == "__main__":
  main()
