# Project: Fast-Running Quadruped with RL

> Correction 2026-12-06: the Go1 tasks only exist in **`playground==0.2.0`** (the unpinned latest is a different framework without them). Install with `uv pip install "playground==0.2.0"` (see `docs/journal/2026-12-06_environment-setup-and-first-smoke-test.md`). The training script is at `third_party/mujoco_playground/rss2025/learning/train_jax_ppo.py`, not `learning/`. Robot model files are fetched on first use, so a resumable download may be needed on a slow link. Steps 0.6–0.8 below are otherwise unchanged.

**Goal:** Train a quadruped (Unitree Go1/Go2 model) in simulation to track commanded velocities and run as fast as possible while staying stable and robust, evaluated with seeded, pre-registered ablations.

**Stack:** WSL2 Ubuntu · Python 3.12 · uv · JAX (CUDA 12) · MuJoCo + MJX · MuJoCo Playground · Brax PPO · TensorBoard
**Hardware:** RTX 4060 Laptop (8 GB VRAM) · cloud budget 100 AED (kept for the final multi-seed runs)

---

## Milestones overview

| Phase | Time | Outcome / "done" check |
|---|---|---|
| 0. Setup | Day 1–2 | JAX sees GPU; stock quadruped task trains for 5 min; video renders |
| 1. Baseline | Week 1 | Stock flat-terrain joystick policy trained, video + curves, clean repo |
| 2. Run fast | Weeks 2–3 | Speed curriculum + reward shaping + domain randomization; top speed ≥ 2.5 m/s in sim with < 5% falls |
| 3. Evaluate | Week 4 | Multi-seed ablations, plots, 30 s demo video, README/report |
| 4. Stretch | Week 5+ | Rough terrain, push recovery, sim-to-sim transfer (MJX → MuJoCo CPU) |

---

## Phase 0 — Environment setup (step by step)

Every step below has three parts: **Run** (the command), **Expect** (what correct output looks like) and **If it fails** (how to debug).

### Step 0.1 — Give WSL enough RAM (in Windows)
JAX compiles (XLA) the whole simulator + PPO graph; with 5 GB of RAM it will get OOM-killed.

**Run (in Windows):** create the file `C:\Users\<YourWindowsUser>\.wslconfig`:
```ini
[wsl2]
memory=12GB
swap=8GB
```
Then in **PowerShell**: `wsl --shutdown`, and reopen your Ubuntu terminal.

**Check (in WSL):**
```bash
free -h
```
**Expect:** `Mem: total` ≈ 11–12Gi, `Swap` ≈ 8Gi.
**If it fails:** the file must be in your Windows *user home* (type `%UserProfile%` in Explorer), named exactly `.wslconfig` (not `.wslconfig.txt`; turn on "show file extensions"). Re-run `wsl --shutdown`.

### Step 0.2 — Check that the GPU is visible
```bash
nvidia-smi
```
**Expect:** a table showing `NVIDIA GeForce RTX 4060 Laptop GPU`, `8188MiB`, and a `CUDA Version: 12.x` or higher.
**If it fails:** update the **Windows** NVIDIA driver (never install a Linux driver inside WSL). Then run `wsl --update` in PowerShell.

### Step 0.3 — Install system packages and uv
```bash
sudo apt update && sudo apt install -y git build-essential ffmpeg libgl1 libegl1 libosmesa6
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc        # or: source $HOME/.local/bin/env
uv --version
```
**Expect:** something like `uv 0.x.y`.
**If it fails:** `uv: command not found` means `~/.local/bin` is not on PATH. Run `export PATH="$HOME/.local/bin:$PATH"` and add that line to `~/.bashrc`.

### Step 0.4 — Create the project environment
```bash
cd ~/rl_robot
git init
uv venv --python 3.12 .venv
source .venv/bin/activate
which python            # must print /home/<you>/rl_robot/.venv/bin/python
```
**Rule:** always `source .venv/bin/activate` in every new terminal. Your prompt then shows `(.venv)`.

### Step 0.5 — Install JAX with CUDA
```bash
uv pip install -U "jax[cuda12]"
python -c "import jax; print(jax.__version__); print(jax.devices())"
```
**Expect:** `[CudaDevice(id=0)]`.
**If you get `[CpuDevice(id=0)]` or a warning "An NVIDIA GPU may be present... but CUDA-enabled jaxlib is not installed":**
- Reinstall: `uv pip install --force-reinstall "jax[cuda12]"`
- Look at the detailed reason: `python -c "import jax; jax.print_environment_info()"`
- Make sure the WSL GPU lib exists: `ls /usr/lib/wsl/lib/libcuda.so*`
- Make sure no old CUDA path overrides it: `echo $LD_LIBRARY_PATH` (unset it if it points to an old `/usr/local/cuda`).

**GPU speed sanity test:**
```bash
python -c "
import jax, jax.numpy as jnp, time
x = jax.random.normal(jax.random.PRNGKey(0), (4096, 4096))
f = jax.jit(lambda a: a @ a)
f(x).block_until_ready(); t = time.time()
for _ in range(10): f(x).block_until_ready()
print('matmul ms:', (time.time()-t)*100)
"
```
**Expect:** roughly 5–30 ms. Hundreds of ms means it's running on the CPU.

### Step 0.6 — Install MuJoCo, MJX and MuJoCo Playground
```bash
uv pip install mujoco mujoco-mjx playground tensorboard mediapy
python -c "import mujoco, mujoco.mjx; print('mujoco', mujoco.__version__)"
python -c "from mujoco_playground import registry; print([e for e in registry.locomotion.ALL_ENVS if 'Go' in e])"
```
**Expect:** a MuJoCo version, then a list of names such as `Go1JoystickFlatTerrain`, `Go1JoystickRoughTerrain`, `Go1Getup`, ...
→ **Write down the exact name of the quadruped joystick task.** These docs say "Go2" but the registry may only ship Go1. That's fine, because the physics recipe is the same.
**If the import fails:** run `uv pip show playground` to check the version, and read the last line of the traceback (usually a missing package; install it with `uv pip install <name>`). Robot model files are downloaded on first use, so the first run needs internet.

### Step 0.7 — Clone the training scripts
```bash
git clone https://github.com/google-deepmind/mujoco_playground.git third_party/mujoco_playground
ls third_party/mujoco_playground/learning/
```
**Expect:** `train_jax_ppo.py` (plus notebooks).

### Step 0.8 — First smoke-test training (small)
Start small to fit 8 GB, then grow.
```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # don't grab 75% VRAM upfront
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
python third_party/mujoco_playground/learning/train_jax_ppo.py --help | head -60
```
Read the `--help` output and look for flags like `--env_name`, `--num_envs`, `--num_timesteps`, `--seed`, `--use_tb`. Then:
```bash
python third_party/mujoco_playground/learning/train_jax_ppo.py \
  --env_name=Go1JoystickFlatTerrain \
  --num_timesteps=5000000 --num_envs=1024 --seed=0 --use_tb=True \
  2>&1 | tee logs/smoke_$(date +%H%M).log
```
(Run `mkdir -p logs` first. If a flag name differs, use the one from `--help`.)

**Expect (in order):**
1. A pause of 1–5 min with no output while XLA compiles. This is normal. Watch it with `htop` and `nvidia-smi`.
2. Progress lines showing `num_steps`, `eval/episode_reward` and steps/sec.
3. The reward rising over time.

### Step 0.9 — Observe while it trains (second terminal)
| What | Command | What to look for |
|---|---|---|
| GPU use / VRAM | `watch -n 1 nvidia-smi` | GPU-Util 80–100%, memory < 8 GB |
| RAM / CPU | `htop` | RAM not at max, swap not thrashing |
| Training curves | `tensorboard --logdir logs` → open http://localhost:6006 | `episode_reward` rising, `tracking_lin_vel` rising |
| Live log | `tail -f logs/smoke_*.log` | no NaN, steps/sec steady |

### Step 0.10 — Render a video of the policy
Use the Playground notebook (`learning/notebooks/locomotion.ipynb`) or adapt its rollout + `env.render(...)` + `mediapy.write_video("go1.mp4", frames)` cells. Open the video from Windows: `explorer.exe .`
If rendering fails with GL errors: `export MUJOCO_GL=egl` (or `osmesa` as a slower fallback).

---

## Debugging cheat-sheet

| Symptom | Likely cause | Fix / command |
|---|---|---|
| Process silently "Killed" | Out of system RAM during compile | Raise `.wslconfig` memory; check `dmesg \| tail` for "Out of memory" |
| `RESOURCE_EXHAUSTED` / out of memory on GPU | Too many envs for 8 GB | Halve `--num_envs` (1024 → 512); set `XLA_PYTHON_CLIENT_PREALLOCATE=false` |
| `jax.devices()` → CPU | Wrong jaxlib or CUDA libs | Step 0.5 fixes; `jax.print_environment_info()` |
| Stuck with no output > 10 min | Compiling or swapping | `htop`: if swap is full, add RAM / reduce envs |
| Reward is `nan` | Exploding physics/actions | Lower the learning rate; check reward terms; set `JAX_DEBUG_NANS=True` for one short run to find the source |
| Reward flat at ~0 | Reward/termination bug | Render a rollout and watch what the robot does |
| Module not found | venv not active | `source .venv/bin/activate`; `which python` |
| Video black / GL error | No display in WSL | `export MUJOCO_GL=egl` |

**General debugging loop:** read the **last** lines of the traceback first → reproduce with the smallest run (`--num_envs=64 --num_timesteps=100000`) → change one thing at a time → write what you changed in `logs/NOTES.md`.

---

## Phase 1 — Baseline (week 1)
- Train the stock joystick task to convergence (~50–100M steps, start with `--num_envs=2048` if VRAM allows).
- Save: checkpoint, TensorBoard logs, a 20 s video, the exact command and git commit hash.
- Project skeleton:
  ```
  rl_robot/
    configs/        # yaml per experiment (seed, envs, reward weights, DR ranges)
    src/envs/       # our fork of the Go1/Go2 joystick env
    src/train.py    # wraps brax PPO, reads config, logs to TB
    src/eval.py     # fixed-seed evaluation → metrics.json
    src/render.py   # video export
    logs/ runs/ videos/ research/
  ```
- **Done when:** an eval script prints tracking error and fall rate for the baseline across 3 seeds.

## Phase 2 — Make it run fast (weeks 2–3)
1. **Copy the env** into `src/envs/fast_go.py` so you can change it (do not edit `third_party`).
2. **Velocity curriculum:** command range `vx ∈ [0, 1]` m/s → widen by +0.25 m/s when tracking reward > 80% of max; cap at about 4 m/s.
3. **Reward shaping** (one change per experiment):
   - + linear velocity tracking (exp kernel), + yaw-rate tracking
   - − torque², − action rate (smoothness), − foot slip, − body roll/pitch, − energy (|τ·q̇|)
   - + feet air-time (encourages gait and longer strides at speed)
4. **Domain randomization:** friction 0.4–1.25, base-mass ±1–2 kg, motor strength ±10%, action latency 0–20 ms, random pushes.
5. **Metrics (eval script, fixed seeds):** max stable speed, tracking RMSE per speed bin, fall rate, cost of transport (energy per metre).

## Phase 3 — Evaluation and demo (week 4)
- **Pre-registered ablations** (write the hypotheses in `configs/ablations.md` *before* running):
  A) curriculum vs no curriculum · B) DR on vs off · C) air-time reward on vs off.
  Run each config with ≥ 5 seeds. "Keep" a change only if it beats the baseline by > 2 standard errors with no fall-rate regression (your FS-AI rule).
- Plots: commanded vs achieved speed, fall rate vs speed, learning curves with seed bands.
- Use the cloud (100 AED ≈ a few A10/L4 hours) only for the final multi-seed sweep.
- Deliverables: 30 s video (sprint, turns, push recovery), README, 2–4 page technical report.

## Phase 4 — Stretch (week 5+)
- Rough terrain (height-field) + stairs.
- **Sim-to-sim transfer:** run the MJX-trained policy in plain CPU MuJoCo with different physics settings; report the gap.
- Swap in Go2/G1 models; LLM-written reward variants (Eureka-style).

---

## Logging conventions
- Every run: `runs/<date>_<name>_s<seed>/` with `config.yaml`, `cmd.txt`, `git_hash.txt`, TB logs, `metrics.json`.
- Keep `logs/NOTES.md` as a lab notebook: date, what changed, the result, the next step.

## Key references (in `research/papers/01_rl_locomotion/`)
- *Learning to Walk in Minutes Using Massively Parallel Deep RL* (Rudin et al., 2021), the basic recipe
- *MuJoCo Playground* (2025), the training framework used here
- *Walk These Ways* (Margolis & Agrawal, 2022), gait/behaviour conditioning
- *Rapid Locomotion via RL* (Margolis et al., 2022), fast running with a curriculum on the Mini Cheetah
- More references and explanations: `research/notes/01_rl_locomotion.md`, `research/00_fields_explained.md`
