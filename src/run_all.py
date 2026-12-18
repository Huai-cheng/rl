"""Run every planned training and test, one after another, unattended.

  python src/run_all.py            # the full queue (several hours)
  python src/run_all.py --smoke    # same queue with tiny trainings, to find bugs

Rules: a failed step is recorded and the queue continues. A run whose parent
failed starts from the nearest ancestor that worked. Finished steps are skipped,
so running the command again resumes. All warm starts keep the policy, critic
and observation normaliser.

Outputs: runs/auto/status.md (live progress and results), runs/auto/<run>/,
runs/auto/final_course.mp4, logs/auto/.
"""
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PY = sys.executable
CHECK_EVERY = 300  # seconds between status lines
BASELINE = "logs/baseline/Go1JoystickFlatTerrain-20261206-225957-baseline_s0/checkpoints"
B_CKPT = "logs/exp_warm35/Go1JoystickFlatTerrain-20261207-015937-warm35_s0/checkpoints"
PUSH = {"pert_config.enable": True}
COMBO = dict(dr=True, delay=True, load_max=5.0)

# name, parent, variant, config overrides, seed, question
RUNS = [
    ("control", "baseline", {}, {}, 0, "AB-0: is more training alone enough?"),
    ("dr", "baseline", dict(dr=True), {}, 0, "AB-2: stock randomisation"),
    ("delay", "baseline", dict(delay=True), {}, 0, "AB-6: 20 ms action delay"),
    ("push", "baseline", {}, PUSH, 0, "pushes only"),
    ("load", "baseline", dict(load_max=6.0), {}, 0, "AB-8: random load 0-6 kg"),
    ("qdlimit", "baseline", dict(qd_penalty=0.1), {}, 0, "AB-4: joint-speed penalty"),
    ("combo", "baseline", COMBO, PUSH, 0, "all of dr, delay, load, pushes (flat)"),
    ("course6", "combo", dict(COMBO, bump=0.06), PUSH, 0, "combo on 6 cm bumps"),
    ("course8", "course6", dict(COMBO, bump=0.08), PUSH, 0, "then 8 cm"),
    ("course10", "course8", dict(COMBO, bump=0.10), PUSH, 0, "then 10 cm"),
    ("course10b", "course10", dict(COMBO, bump=0.10), PUSH, 0, "more training on 10 cm"),
    ("combo_s1", "baseline", COMBO, PUSH, 1, "repeat with seed 1"),
    ("course6_s1", "combo_s1", dict(COMBO, bump=0.06), PUSH, 1, "repeat with seed 1"),
    ("course8_s1", "course6_s1", dict(COMBO, bump=0.08), PUSH, 1, "repeat with seed 1"),
    ("course10_s1", "course8_s1", dict(COMBO, bump=0.10), PUSH, 1, "repeat with seed 1"),
]


def log(msg):
  print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def progress(logfile):
  """Latest training step and reward printed in a log, if any."""
  try:
    with open(logfile, errors="replace") as f:
      found = re.findall(r"^(\d+): reward=(-?[\d.]+)", f.read(), re.M)
  except OSError:
    return ""
  return f", step {int(found[-1][0]) / 1e6:.0f}M, reward {found[-1][1]}" if found else ", starting up"


def gpu():
  try:
    return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                           "--format=csv,noheader"], capture_output=True, text=True,
                          timeout=30).stdout.strip()
  except (OSError, subprocess.TimeoutExpired):
    return "unknown"


def call(cmd, logfile, env=None, timeout=5400):
  """Run one step. The next step starts as soon as this one ends. Every 5 minutes
  print a status line; kill the step if it passes the time limit or if its log
  has not grown for 6 checks in a row (30 minutes: it is hung)."""
  os.makedirs(os.path.dirname(logfile), exist_ok=True)
  full = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", MUJOCO_GL="egl",
              PYTHONUNBUFFERED="1", **(env or {}))
  with open(logfile, "w") as f:
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=full)
    start = last_check = time.monotonic()
    size, quiet = -1, 0
    while proc.poll() is None:
      time.sleep(10)
      now = time.monotonic()
      if now - last_check >= CHECK_EVERY:
        last_check = now
        new_size = os.path.getsize(logfile)
        quiet = quiet + 1 if new_size == size else 0
        size = new_size
        log(f"  status: {logfile} running {(now - start) / 60:.0f} min"
            f"{progress(logfile)}; GPU {gpu()}")
      if quiet >= 6 or now - start > timeout:
        log(f"  killing {logfile}: {'hung' if quiet >= 6 else 'over time limit'}")
        proc.kill()
        proc.wait()
        return False
    return proc.returncode == 0


def finished_ckpt(out, name):
  marker = f"{out}/{name}/done.json"
  if os.path.exists(marker):
    with open(marker) as f:
      return json.load(f)["checkpoint"]
  return None


def train(name, start, variant, overrides, seed, a):
  logdir = f"{a.logs}/{name}"
  steps = 1_000_000 if a.smoke else 100_000_000
  cmd = [PY, "-u", "src/run_train.py", "--env_name=Go1JoystickFlatTerrain",
         f"--num_timesteps={steps}", "--num_envs=1024", f"--seed={seed}", "--use_tb=True",
         "--num_videos=0", f"--logdir={logdir}", f"--suffix={name}",
         f"--load_checkpoint_path={start}"]
  if a.smoke:
    cmd.append("--num_evals=2")
  if overrides:
    cmd.append(f"--playground_config_overrides={json.dumps(overrides)}")
  if variant.get("dr") or variant.get("load_max"):
    cmd.append("--domain_randomization=True")
  # every run goes through the variant env (empty variant = stock behaviour)
  ok = call(cmd, f"{a.logs}/{name}.log", env={"GO1_VARIANT": json.dumps(variant)})
  runs = sorted(glob.glob(f"{logdir}/*/checkpoints"), key=os.path.getmtime)
  with open(f"{a.logs}/{name}.log") as f:
    ok = ok and "Done training." in f.read()
  if ok and runs and any(d.isdigit() for d in os.listdir(runs[-1])):
    return runs[-1]
  return None


def course(name, ckpt, a, box, balls, trials, seed_start=0):
  tag = f"box{box:g}{'' if balls else '_noballs'}{'_fresh' if seed_start else ''}"
  path = f"{a.out}/{name}/course_{tag}.json"
  cmd = [PY, "src/demo_course.py", f"--ckpt={name}={ckpt}", f"--box={box}",
         f"--trials={trials}", f"--seed-start={seed_start}", f"--out={path}"]
  if not balls:
    cmd.append("--no-balls")
  call(cmd, f"{a.out}/{name}/course_{tag}.log", timeout=1800)


def test(name, ckpt, a):
  call([PY, "src/evaluate.py", "--ckpt", f"{name}={ckpt}", "--out", f"{a.out}/{name}/scorecard.json"],
       f"{a.out}/{name}/scorecard.log", timeout=1800)
  trials = 2 if a.smoke else 20
  course(name, ckpt, a, 0, False, trials)
  course(name, ckpt, a, 3, True, trials)


def load_json(path):
  try:
    with open(path) as f:
      return json.load(f)
  except (OSError, ValueError):
    return None


def deliveries(a, name, tag):
  data = load_json(f"{a.out}/{name}/course_{tag}.json")
  if not data:
    return None
  rows = data[name]
  return (sum(r["finished"] and not r["box_lost"] for r in rows), len(rows),
          sorted(r["distance"] for r in rows)[len(rows) // 2])


def report(a, state):
  cols = [("flat 2 m/s", "flat_2_0_0"), ("delay 20ms", "delay20"), ("delay 40ms", "delay40"),
          ("push", "push1.0"), ("6 kg", "load6kg"), ("bumps 5", "bump5"), ("bumps 10", "bump10")]
  lines = ["# Unattended queue: status and results", "",
           f"Updated {datetime.datetime.now():%Y-%m-%d %H:%M}. Failure rates: lower is better. "
           "Course columns count successes (higher is better). Each run adds 100M steps to "
           "its parent. One seed unless the name ends in _s1." + (" **SMOKE TEST: numbers are meaningless.**" if a.smoke else ""), "",
           "| Run | Parent | Status | min | " + " | ".join(c for c, _ in cols)
           + " | joint over at 2 m/s | course, no box | course, box+balls |",
           "|" + "---|" * (len(cols) + 7)]
  for name, info in state.items():
    card = (load_json(f"{a.out}/{name}/scorecard.json") or {}).get(name, {})
    cells = [f"{card[k]['fail_rate'] * 100:.0f}%" if k in card else "-" for _, k in cols]
    over = card.get("flat_2_0_0", {}).get("joint_speed_violation")
    cells.append("-" if over is None else f"{over * 100:.0f}%")
    for tag in ("box0_noballs", "box3"):
      d = deliveries(a, name, tag)
      cells.append("-" if d is None else f"{d[0]}/{d[1]} (median {d[2]:.0f} m)")
    lines.append(f"| {name} | {info['parent']} | {info['status']} | {info['minutes']} | "
                 + " | ".join(cells) + " |")
  lines += ["", "## What each run tests", ""] + [f"- **{r[0]}**: {r[5]}" for r in RUNS]
  os.makedirs(a.out, exist_ok=True)
  with open(f"{a.out}/status.md", "w") as f:
    f.write("\n".join(lines) + "\n")


def keep_awake():
  """Ask Windows not to sleep while this script runs. Changes no settings."""
  script = ("$s='[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);';"
            "$k=Add-Type -MemberDefinition $s -Name P -PassThru;"
            "while($true){[void]$k::SetThreadExecutionState([uint32]'0x80000001'); Start-Sleep 30}")
  try:
    return subprocess.Popen(["powershell.exe", "-NoProfile", "-Command", script],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  except OSError:
    return None


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--smoke", action="store_true")
  a = p.parse_args()
  a.out = "runs/auto_smoke" if a.smoke else "runs/auto"
  a.logs = "logs/auto_smoke" if a.smoke else "logs/auto"
  awake = keep_awake()
  state, ckpts, parents = {}, {"baseline": BASELINE, "B": B_CKPT}, {}
  try:
    for name, path in (("baseline", BASELINE), ("B", B_CKPT)):
      state[name] = dict(parent="-", status="reference", minutes="-")
      if not os.path.exists(f"{a.out}/{name}/course_box3.json"):
        log(f"testing reference {name}")
        test(name, path, a)
      report(a, state)

    runs = RUNS
    if a.smoke:  # one run per code path is enough to find bugs
      runs = [r for r in RUNS if r[0] in ("load", "delay", "qdlimit", "combo", "course6", "course8")]
    for name, parent, variant, overrides, seed, _ in runs:
      parents[name] = parent
      used = parent
      while used not in ckpts:
        used = parents[used]
      state[name] = dict(parent=used, status="running", minutes="-")
      report(a, state)
      t0 = time.time()
      ckpt = finished_ckpt(a.out, name)
      if ckpt is None:
        for attempt in (1, 2):
          log(f"training {name} from {used} (attempt {attempt})")
          try:
            ckpt = train(name, ckpts[used], variant, overrides, seed, a)
          except Exception as e:  # keep the queue alive whatever happens
            log(f"{name}: {e!r}")
          if ckpt:
            break
          if os.path.exists(f"{a.logs}/{name}.log"):
            os.replace(f"{a.logs}/{name}.log", f"{a.logs}/{name}.attempt{attempt}.log")
            state[name]["log"] = f"{a.logs}/{name}.attempt{attempt}.log"
          time.sleep(60)
        if ckpt is None:
          state[name].update(status=f"FAILED (see {state[name].get('log')})")
          log(f"{name} FAILED, continuing")
          report(a, state)
          continue
        log(f"testing {name}")
        try:
          if not a.smoke or name == "course8":
            test(name, ckpt, a)
        except Exception as e:
          log(f"testing {name}: {e!r}")
        os.makedirs(f"{a.out}/{name}", exist_ok=True)
        with open(f"{a.out}/{name}/done.json", "w") as f:
          json.dump(dict(checkpoint=ckpt, parent=used, variant=variant,
                         overrides=overrides, seed=seed), f, indent=2)
      ckpts[name] = ckpt
      state[name].update(status="done", minutes=round((time.time() - t0) / 60))
      report(a, state)

    # Final comparison: pick by course deliveries (then distance), then re-test
    # the pick on course attempts it was not selected on.
    scored = [(d[0], d[2], n) for n in ckpts if n not in ("baseline", "B")
              for d in [deliveries(a, n, "box3")] if d]
    if scored:
      best = max(scored)[2]
      trials = 2 if a.smoke else 40
      log(f"best on the course: {best}; fresh test and video")
      for name in ("baseline", best):
        course(name, ckpts[name], a, 3, True, trials, seed_start=1000)
      call([PY, "src/demo_course.py", "--video", "--box=3", f"--trials={2 if a.smoke else 20}",
            "--seed-start=2000", "--ckpt", f"baseline={BASELINE}", f"{best}={ckpts[best]}",
            f"--out={a.out}/final_course.mp4"], f"{a.out}/final_video.log", timeout=1800)
      report(a, state)
      with open(f"{a.out}/status.md", "a") as f:
        f.write(f"\n## Final\nPicked **{best}** (most box deliveries). Fresh attempts it was not "
                "picked on:\n\n")
        for name in ("baseline", best):
          d = deliveries(a, name, "box3_fresh")
          if d:
            f.write(f"- {name}: delivered {d[0]}/{d[1]}, median distance {d[2]:.1f} m\n")
        f.write(f"\nVideo: `{a.out}/final_course.mp4`\n")
    log("QUEUE FINISHED")
  finally:
    if awake:
      awake.terminate()


if __name__ == "__main__":
  main()
