# 2026-12-06

## Summary
Environment for the Go1 locomotion project is installed and verified (JAX sees the GPU, MuJoCo Playground 0.2.0 lists the Go1 tasks, MuJoCo viewer opens via WSLg). The first 5M-step smoke test failed on a robot-model download; fixed by fetching the pinned model commit manually. Smoke test re-run result: not yet recorded.

## Session 1 – approx. 14:00–20:30 (from file timestamps) – hu s + Claude
**Goal:** finish PLAN.md Phase 0: install everything and run a first short training.

**Context / environment:**
- Windows 11 + WSL2 Ubuntu (Python 3.12.3), RTX 4060 Laptop 8 GB, driver 591.59.
- Download speed only about 0.5–1 MB/s, which caused most of today's failures.
- Final package versions: jax 0.12.1, jaxlib 0.12.1, mujoco 4.1.0, mujoco-mjx 4.1.0, brax 0.14.2, **playground 0.2.0**, torch 2.15.0+cpu (installed but unused by 0.2.0).
- Project folder `~/rl_robot`, venv `.venv` created with `uv venv --python 3.12 .venv`.

**Done:**
1. **RAM:** created `C:\Users\<user>\.wslconfig` (`memory=12GB`, `swap=8GB`), ran `wsl --shutdown`. `free -h` → 11Gi RAM, **swap 3.0Gi** (expected 8Gi; swap line apparently not applied, not investigated; 3 GB is enough for now).
2. **uv:** got installed through `pipx` (not the curl installer), at `~/.local/bin/uv`. `source ~/.local/bin/env` failed because that file only exists for the curl installer. Fixed with `pipx ensurepath` and `source ~/.bashrc`.
3. **JAX:** `uv pip install "jax[cuda12]"` failed repeatedly: 30 s default timeout, then a lock error because two installs ran at once, then downloads stalled. Details under Problems → fixes. Result: `jax.devices()` → `[CudaDevice(id=0)]`.
4. **MuJoCo Playground:** first installed the latest `playground` (1.1.0), which pulled about 3 GB of CUDA 13 libraries through PyTorch (interrupted), and then turned out to have **no Go1 tasks**. Switched to `playground==0.2.0`. Check: `registry.locomotion.ALL_ENVS` contains `Go1JoystickFlatTerrain`, `Go1JoystickRoughTerrain`, `Go1Getup`, `Go1Handstand`, `Go1Footstand`.
5. **Viewer:** `python -m mujoco.viewer` opened a window on Windows (screenshot in the chat). WSLg works (`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`).
6. **Training script:** `git clone --depth 1 https://github.com/google-deepmind/mujoco_playground.git third_party/mujoco_playground`. The script for 0.2.0 is at `third_party/mujoco_playground/rss2025/learning/train_jax_ppo.py` (not `learning/`). Flags used: `--env_name --num_timesteps --num_envs --seed --use_tb --logdir --suffix`. Go1 joystick defaults: 200M steps, policy/value MLP (512, 256, 128), asymmetric critic (`value_obs_key=privileged_state`).
7. **Smoke test, attempt 1** (`--num_timesteps=5000000 --num_envs=1024 --seed=0`): failed with `mujoco_menagerie ... git clone returned non-zero exit status 128`. Fixed, see below.
8. **Smoke test, attempt 2:** command re-issued to the author; result not yet reported.

**Result:** partial. Setup verified; training itself not yet confirmed.

**Learned:**
- uv cannot resume a partly downloaded file; `curl -C -` can.
- The PyPI `playground` 1.0.0+ (6 Nov 2026) is a different framework (Torch + MuJoCo Warp, arms and G1 humanoid). The original JAX/MJX/Brax environments (Go1 etc.) stopped at 0.2.0 (source: the package's own `docs/changelog.rst`).
- Robot model files are not in the pip package; they are cloned from GitHub on first use.

**Problems → fixes:**
| Symptom | Cause | Fix |
|---|---|---|
| `uv: command not found`; no `~/.local/bin/env` | uv installed by pipx, PATH not set | `pipx ensurepath`; `source ~/.bashrc` |
| `Failed to download nvidia-nccl-cu12 ... network timeout` | uv's 30 s HTTP timeout; slow link | `UV_HTTP_TIMEOUT=600`, `UV_CONCURRENT_DOWNLOADS=2` |
| `Timeout (300s) when waiting for lock ... scipy` | A second uv install running in parallel held the cache lock | Run one install at a time (`pgrep -af uv` to check) |
| Progress bars stuck near 33 MiB, later restarting from 0 | uv restarts a dropped download from zero | Downloaded the two largest wheels with `curl -L -C - --retry 20 -O` into `~/wheels` (`nvidia_cublas_cu12-12.9.3.13`, 555 MB, about 18 min; `nvidia_cudnn_cu12-9.29.0.40`, 689 MB, about 12 min), then `uv pip install ~/wheels/*.whl` |
| `uv pip install playground` started downloading `nvidia-*-cu13` (~3 GB) | playground 1.1.0 depends on torch; default PyPI torch bundles CUDA 13 | Installed CPU torch first: `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` (2.15.0+cpu) |
| `ImportError: cannot import name 'registry'` | playground 1.1.0 has no `registry` / Go1 tasks | `uv pip install "playground==0.2.0"` |
| `mujoco_menagerie ... exit status 128` during first training | `git clone` of the full menagerie repo failed (most likely a dropped connection; **hypothesis**, the real git message was swallowed by the script) | Shallow fetch of the pinned commit into the expected folder: `git init; git remote add origin https://github.com/deepmind/mujoco_menagerie.git; git fetch --depth 1 origin 1b86ece576591213e2b666ebf59508454200ca97; git checkout FETCH_HEAD` inside `.venv/lib/python3.12/site-packages/mujoco_playground/external_deps/mujoco_menagerie`. `unitree_go1/go1.xml` and `scene.xml` present; the loader skips the clone when the folder exists |

**Decisions:**
- Stay on `playground==0.2.0` for the Go1 project. The new 1.1.0 line (G1 whole-body tracking) is a possible later project and would need a separate venv.
- Keep `~/wheels` so the big CUDA wheels never need downloading again.

**Next:**
- Record the smoke-test result (reward trend, steps/s, rollout video) and answer the four questions in `LEARNING_GUIDE.md` §10.
- Correct `PLAN.md` (pin `playground==0.2.0`, script path `rss2025/learning/`).
- Phase 1: baseline run, repo layout (`src/`, `configs/`, `runs/`).

**Open questions:**
- Why swap is 3 GB, not 8 GB.
- The venv still holds leftover packages from playground 1.1.0 (e.g. `reaf`, `reaf-sim`, `warp-lang`) and the unused CPU torch. Harmless, but a clean rebuild would be tidier.
- The failed clone's true error is unknown.

## Session 2 – approx. 20:40–21:07 – hu s + Claude
**Goal:** get the first training run to complete.

**Context / environment:** same as Session 1; added `src/run_train.py`, `pyproject.toml`, `uv.lock`, `requirements-frozen.txt` (see below).

**Done:**
- **Smoke test attempt 2** (original script, 5M steps, 1024 envs) failed *after* printing the config and loading the Go1 model, i.e. the menagerie fix worked. Exact error: `AttributeError: jax.device_put_replicated is deprecated; use jax.device_put instead` (from `brax/training/agents/ppo/train.py:756`).
- Cause: Brax 0.14.2 (latest release) calls a function JAX 0.12.1 removed. `brax/training/pmap.py:27` also uses it.
- Fix: new launcher `src/run_train.py` that defines `jax.device_put_replicated` (stack along a new leading axis, shard it with `NamedSharding`) and then runs the unchanged upstream script. `.venv` is not modified. A JAX downgrade was rejected because it would probably change the CUDA wheel versions and force another multi-GB download over the slow link.
- Added `pyproject.toml` (pins `playground==0.2.0`, `brax==0.14.2`, `jax[cuda12]>=0.12,<0.13`, find-links `~/wheels`), `uv.lock` (137 packages, resolved only, `uv sync` not run), `requirements-frozen.txt` (163 lines, `uv pip freeze`). Reason: the environment was built with `uv pip`, which records nothing.
- **Compatibility test through the launcher:** `python src/run_train.py --env_name=Go1JoystickFlatTerrain --num_timesteps=300000 --num_envs=64 --seed=0 --use_tb=False --num_videos=0 --logdir=logs/compat_test --suffix=compat`. First try was killed by my own 560 s tool limit (no output). Second try, run in the background with a log, completed.

**Result:** worked. Evidence: `logs/compat_test.log`.
- `Done training.`; JIT compile 38.6 s; train time 888.7 s.
- Eval reward by step: 0.001 (0) → 0.008 (3.3M) → 0.846 (4.9M) → 6.5 (8.2M) → 14.2 (11.5M) → **16.75 (14.7M)**, still rising.
- Throughput about 18,000 steps/s with only 64 envs (14.7M steps in about 890 s).
- No video was written because `--num_videos=0`.

**Learned:**
- `--num_timesteps=300000` still trained for about 16M steps. **Hypothesis (from the numbers, not yet checked in the Brax source):** Brax runs at least one update per reset per evaluation (`num_evals=10`, `num_resets_per_eval=10`, 163,840 steps per update from batch_size 256 × unroll 20 × 32 minibatches), so requests below about 16M steps are rounded up to about 16M.
- The long silent wait at the start (about 5+ min) is not the JIT compile (38 s); it is something earlier. Not yet identified.
- Python stdout is block-buffered when redirected; use `python -u` to see progress live.
- The original smoke-test target of 5M steps is therefore not a real 5M run.

**Problems → fixes:**
| Symptom | Cause | Fix |
|---|---|---|
| `AttributeError: jax.device_put_replicated is deprecated` | Brax 0.14.2 vs JAX 0.12.1 | `src/run_train.py` shim |
| Empty TensorBoard (two runs, no scalars) | Those runs are the two crashed attempts (20:39:25 and 20:39:46) | None needed; new runs appear under their own start time |

**Decisions:** run all training through `src/run_train.py`; manage packages with `uv add` from now on so `pyproject.toml` / `uv.lock` stay current.

**Next:**
- Run the real smoke test (1024 envs, `python -u`, TensorBoard on) and render a video.
- Find out what the first 5 silent minutes are.
- Verify the num_timesteps rounding hypothesis in the Brax source.

**Open questions:** FPS with 1024 envs on the 4060; how long 200M steps would take.

## Milestone 21:10–21:13 – hu s + Claude: first video from a trained checkpoint
**Done:** `python -u src/run_train.py --env_name=Go1JoystickFlatTerrain --play_only=True --load_checkpoint_path=logs/compat_test/Go1JoystickFlatTerrain-20261206-205106-compat/checkpoints --num_envs=64 --num_videos=1 --seed=0 --use_tb=False --logdir=logs/video_test --suffix=tinytest` (loads the latest checkpoint, step 14,745,600).
**Result:** worked. `logs/video_test/Go1JoystickFlatTerrain-20261206-211031-tinytest/rollout0.mp4` (2.0 MB, 500 frames, 25 fps = 20 s of simulated time). EGL rendering works on WSL2 (`MUJOCO_GL=egl`). Rendering took about 2 min 5 s.
**Not yet checked:** what the robot actually does in the video (walks / stands / falls). To be recorded after the author watches it.
**Learned:** `--play_only=True` skips training (num_timesteps becomes 0) and can render from any saved checkpoint, so videos can be made at any point without retraining.

## Milestone 21:10–21:19 – hu s + Claude: smoke test with 1024 envs completed
**Done:** `python -u src/run_train.py --env_name=Go1JoystickFlatTerrain --num_timesteps=5000000 --num_envs=1024 --seed=0 --use_tb=True --logdir=logs/smoke --suffix=smoke` (run `Go1JoystickFlatTerrain-20261206-211045-smoke`, started by the author in their terminal).

**Result:** worked. Evidence: `logs/smoke.log`, `logs/smoke/Go1JoystickFlatTerrain-20261206-211045-smoke/` (checkpoints, `rollout0.mp4` 2.5 MB).
- Eval reward by step: 0.001 (0) → 0.003 (1.6M) → 0.007 (3.3M) → 0.079 (4.9M) → 4.18 (6.6M) → 9.17 (8.2M) → 12.5 (9.8M) → 15.6 (11.5M) → 16.4 (13.1M) → **18.1 (14.7M)**.
- JIT compile 57 s; train 348 s for about 16.4M steps, so **about 47,000 steps/s at 1024 envs** (vs about 18,000 at 64 envs). GPU 87–90 % utilised, 64 °C, about 2.9 GB VRAM, about 3.7 GB RAM.
- Estimate (not measured): the stock 200M-step run would take about 70 min at this rate.

**Author's observation on the earlier 64-env video (21:13):** the robot stands upright and turns in circles; it does not run forward.
- **Hypothesis 1:** the environment draws a random command (vx up to ±1.5, vy ±0.8, yaw ±1.2) and resamples it after an exponentially distributed time with mean 5 s (`joystick.py`, lines 205–216), so a 20 s video shows a few random commands and the active one may have been mostly yaw. Not yet verified: the active command was not logged.
- **Hypothesis 2:** the policy is undertrained (about 15M of the stock 200M steps, about 7 %).
- The stock task caps forward speed at 1.5 m/s, so it cannot "run fast" by design; raising that is Phase 2.

**Learned:** more envs raise throughput 2.6x on this GPU (64 → 1024); the first 5M steps show near-zero reward before a sharp rise at about 5–6M steps in both runs.

**Next:**
- Watch the 1024-env video and note what the robot does.
- Write an evaluation script with **fixed commands** (e.g. forward 1.0 m/s) that reports tracking error, so judging does not depend on the random command.
- Then the full 200M-step baseline (about 70 min est.), 3 seeds.

## Observation 21:30 – hu s + Claude: 1024-env video rotates faster than the 64-env video
**Observed (author):** in `rollout0.mp4` of the 1024-env run the robot keeps rotating, faster than in the 64-env video.

**Check:** reproduced the video's starting command by calling `env.reset` with `jax.random.split(jax.random.PRNGKey(0), 1)[0]` (both videos use `--seed=0`): initial command `[vx, vy, yaw] = [-1.409, +0.774, -1.156]` (m/s, m/s, rad/s), first resample after 2.74 s. Caveat: the check used the raw env (not the Brax-wrapped one used for the video) and the default config, so the keys could differ slightly; commands after the first resample were not reproduced.

**Hypothesis (supported, not proven):** both videos show the same command sequence. The first command asks for backward motion and a yaw rate of -1.16 rad/s (about 66 deg/s, one full turn in about 5.4 s). A better-trained policy tracks the yaw part more closely, so it turns faster. The robot is following the command, not failing to run.

**Consequence:** rollout videos with random commands cannot show "running". Need a render/eval script with a fixed forward command (e.g. vx = +1.0 m/s, vy = 0, yaw = 0).

## Run started 21:45 (approx.) – Claude, on the author's request to start fast running
**Done:** started the stock baseline: `python -u src/run_train.py --env_name=Go1JoystickFlatTerrain --num_timesteps=200000000 --num_envs=1024 --seed=0 --use_tb=True --logdir=logs/baseline --suffix=baseline_s0 > logs/baseline_s0.log` (background, `MUJOCO_GL=egl`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`).
**Hypothesis:** about 70 min at about 47,000 steps/s (estimate from the 16M-step smoke test; not yet measured at 200M).
**Note:** a first start attempt was skipped because `pgrep -f run_train.py` matched my own shell command; use the anchored pattern `^python -u src/run_train.py`.
**Result:** pending.

> Correction 2026-12-06 23:05: the times on the "Observation 21:30" and "Run started 21:45" entries were my estimates, not clock readings. `date` showed 23:04 when the baseline had been running 4 min 26 s, so the baseline actually started at about **23:00**. Times taken from `ls`/`ps` output earlier in this file are real; from now on entries use `date`.

## Milestone 23:17 – Claude: fixed-command evaluation script written and validated
**Done:** wrote `src/eval_fixed.py` (fixed command for the whole rollout; reports mean achieved vx/vy/yaw, RMSE, fall rate, survival time, cost of transport; optional video with the command printed on it). Test: `python -u src/eval_fixed.py --ckpt logs/smoke/Go1JoystickFlatTerrain-20261206-211045-smoke/checkpoints --commands "1.0,0,0" --num_envs 32 --steps 300 --out runs/eval_test --video`.

**Problems → fixes:**
| Symptom | Cause | Fix |
|---|---|---|
| `KeyError: None` in `brax.training.checkpoint.load_config` | Brax saves `mean_kernel_init_fn: null` in `ppo_network_config.json` and then looks the name up in a dict | Rebuild the network in `eval_fixed.load_policy` from the JSON (drop null entries, map activation and init-fn names, normalise observations) |

**Validation (debug run, 4 envs, 200 steps):** measured speed agrees with the torso position. Smoke-test checkpoint (14.7M steps), command vx = 1.0: net xy displacement 0.064 m in 4 s (mean speed 0.016 m/s); vx about 0.28 at the start, about 0.002 at step 100; yaw about 0. So the metric is not broken.

**Result (smoke checkpoint, 14.7M steps):** commanded vx 1.0 m/s, achieved about 0.00 m/s, 0 % falls, survived the full 6 s. The policy stands still when asked to walk forward. Expected for about 7 % of the stock training; the baseline will show whether it learns to follow forward commands.

**Learned:**
- `--domain_randomization` defaults to **False** in `train_jax_ppo.py`, so the smoke test and the baseline run **without** domain randomization.
- Baseline throughput looks higher than the smoke test: 91.75M steps after about 16 min (about 95,000 steps/s while an evaluation test ran alongside). The smoke test figure (47,000) included startup and evaluation overhead. To be confirmed when the baseline finishes.

**Next:** when the baseline finishes, evaluate it at 0.5 / 1.0 / 1.5 m/s with videos and record the numbers.

## Milestone 23:47 – Claude: stock baseline finished and evaluated; first experiment started
**Baseline training (seed 0, 1024 envs, stock config, no domain randomization):** 206M steps (the loop overshoots 200M), JIT 38.8 s, **train 1748 s (29 min), about 118,000 steps/s**. Eval reward (random commands) 0.001 → 18 (15M) → 27.5 (92M) → 28.2 → 28.5 → 29.3 → 28.9 → **29.6** (206M): gains slow after about 100M. Video: `logs/baseline/Go1JoystickFlatTerrain-20261206-225957-baseline_s0/rollout0.mp4`. Checkpoint: `.../checkpoints/000206438400`.

**Fixed-command evaluation** (`src/eval_fixed.py`; 128 envs, 500 steps = 10 s, first 50 steps ignored, deterministic policy, flat ground, no pushes, command held constant; metrics in `runs/eval_baseline_s0/metrics.json` and `runs/eval_baseline_s0_fast/metrics.json`, videos in `runs/eval_baseline_s0/`):
| Command vx (m/s) | Achieved vx | RMSE vx | Falls | Cost of transport |
|---|---|---|---|---|
| 0.5 | 0.47 | 0.06 | 0 % | 0.98 |
| 1.0 | 0.98 | 0.05 | 0 % | 0.85 |
| 1.5 (training limit) | 1.45 | 0.06 | 0 % | 0.84 |
| 2.0 | 1.94 | 0.07 | 0 % | 0.86 |
| 2.5 | 2.37 | 0.25 | 0 % | 0.90 |
| 3.0 | 2.64 | 0.62 | **8.6 %** | 1.05 |
| 3.5 | 0.10 | 3.43 | 18.0 % | 1.73 |
| 4.0 | 0.00 | 4.00 | 27.3 % | 5.77 |
| 5.0 | -0.03 | 5.03 | 100 % (4.0 s) | 1.02 |
Yaw command 1.0 rad/s (vx = 0): achieved 0.94 rad/s, 0 % falls (CoT 205 is meaningless at about 0 speed).

**Result:** the stock policy, trained only on vx up to 1.5, extrapolates to **2.5 m/s with 0 % falls**; it gets about 2.6 m/s at a 3.0 command with 8.6 % falls; at 3.5 and above it **stops moving** (achieved about 0) and falls increasingly. So the practical limit of the stock baseline is about **2.5 m/s**.

**Caveats:** one seed only (seed variance unknown); one 10 s rollout per command; flat ground; no pushes or randomization; the deterministic policy.

**Decisions:** Stage 2 targets raised. Reliable tracking at **3.0 m/s with 0 % falls and RMSE below 0.2** is now the first goal (the baseline fails it), with 3.5 m/s as the stretch.

**Experiment A started 23:47:** same as baseline but forward command range widened: `--playground_config_overrides='{"command_config.a": [4.0, 0.8, 1.2]}'`, `--suffix=wide4_s0 --logdir=logs/exp_wide4`, 200M steps, seed 0 (log `logs/exp_wide4_s0.log`). Config printout confirms `a: [4.0, 0.8, 1.2]`. **Hypothesis:** exposing the policy to commands up to 4 m/s lets it learn faster gaits and track 3.0 m/s without falls; risk: much of the command range is backward/slow, which dilutes training on high forward speeds. Result: pending (about 30 min).

**Next:** evaluate experiment A with the same commands; run baseline seeds 1 and 2 for variance; then reward changes (feet air time, energy) if A is not enough.

## Observation 2026-12-07 01:15 – Claude: experiment A looked slow because the laptop slept
Experiment A (started 23:46) showed only 91.75M steps at 01:14. Checkpoint timestamps: 22.9M at 23:51, 45.9M at 23:54, 68.8M at 23:57, then **91.75M at 01:13**; the process's own elapsed time was only 15 min 58 s, and \`dmesg\` shows \`hv_utils: TimeSync\` (clock resync after resume). **Conclusion:** the machine was suspended for about 1 h 15 min (about 23:57–01:12). Normal speed is unchanged (about 3 min per 23M steps, about 127,000 steps/s); no training was lost, only wall-clock time. **Fix for the user:** stop Windows from sleeping during runs (see chat).

## Result 2026-12-07 02:00 – Claude: experiment A failed; experiment B (warm start) started
**Experiment A (forward command range 1.5 → 4.0, from scratch, 200M steps, seed 0):** training 1777 s; eval reward (random commands) 0.001 → 16.0 (23M) → 17.0 → 18.4 → 18.3 → 18.4 → 18.3 → 18.4 (206M): **flat from about 23M steps**. Fixed-command evaluation (`runs/eval_wide4_s0/metrics.json`, same protocol as the baseline): achieved vx = **0.00 m/s for every forward command from 1.0 to 4.0** (RMSE equals the command; falls 0–0.8 %); yaw command 1.0 → achieved 0.96 rad/s. So the policy learned to turn and stand but **not to walk forward**. Worse than the baseline (which tracks to 2.5 m/s).
**Hypotheses (not tested):** (1) with the tracking reward exp(-err²/0.25) a large forward error gives almost no reward signal, while the penalties (orientation -5, torques, energy, action rate, termination -1) are always present, so standing still is a local optimum; (2) widening the range from scratch dilutes the easy commands the baseline learned on. A warm start or a gradual curriculum avoids both.

**Experiment B started 02:00:** warm start from the baseline checkpoint (`logs/baseline/Go1JoystickFlatTerrain-20261206-225957-baseline_s0/checkpoints/000206438400`) with forward range widened to 3.5: `--load_checkpoint_path=<baseline checkpoints> --playground_config_overrides='{"command_config.a": [3.5, 0.8, 1.2]}' --num_timesteps=100000000 --suffix=warm35_s0 --logdir=logs/exp_warm35`. Brax restores policy, value and observation-normaliser parameters; the step counter and optimiser start fresh (checked in `brax/training/agents/ppo/train.py`, lines 725–742). Log confirms `Restoring from: ...000206438400` and `a: [3.5, ...]`. **Hypothesis:** the policy already walks, so it only has to learn faster gaits for 2.6–3.5 m/s. Result: pending (about 15 min).

## Result 2026-12-07 14:12 – Claude: experiment B failed; experiment C (wider tracking tolerance) started
**Experiment B (warm start from baseline, forward range 3.5, 100M steps, seed 0):** train 931 s, eval reward (random commands) ended at 22.0. Fixed-command evaluation (`runs/eval_warm35_s0/metrics.json`, 128 envs, 10 s):
| Command vx | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 |
|---|---|---|---|---|---|---|---|
| Baseline achieved | 0.47 | 0.98 | 1.45 | 1.94 | 2.37 | 2.64 | 0.10 |
| B achieved | 0.44 | 0.96 | 1.46 | 0.21 | 0.00 | 0.00 | 0.00 |

0 % falls everywhere; yaw 1.0 -> 0.99. **Worse than the baseline:** further training on fast commands removed the 2.0–2.5 m/s ability; the policy stands still instead.

**Hypothesis (consistent with A and B, not yet proven):** the tracking reward is exp(-err²/sigma) with sigma 0.25 (`joystick.py`, checked). Reward for a speed error of 0.5 / 1 / 2 m/s is 0.37 / 0.018 / ~0, so high commands give almost no signal for partial progress, while standing still keeps the pose and yaw rewards and avoids motion penalties.

**Experiment C started 14:12:** B with one change, `reward_config.tracking_sigma` 0.25 -> 1.0 (reward at 1 / 2 m/s error: 0.37 / 0.018). Same warm start, range 3.5, 100M steps, seed 0; `logs/exp_warm35_sig1_s0.log`. **Prediction:** achieved vx at 2.0–3.0 is at or above the baseline; possible cost: looser tracking at low speed. Sigma also applies to yaw tracking, and eval reward is not comparable across sigma values. Result: pending.

## Audit 2026-12-07 14:34 – Claude: evaluation harness was wrong about experiment B; hardware limit found
> Correction 2026-12-07: the entry "experiment B failed" is **wrong**. B was only tested by jumping to the full command from standstill. With the command ramped over 3 s it achieves 1.95 / 2.43 / 2.91 / 3.40 / 3.85 m/s at 2.0 / 2.5 / 3.0 / 3.5 / 4.0 with 0 % failures, better than the baseline. What B cannot do is **start** from standstill into a command of 2 m/s or more.

**Done:** `src/diagnose.py` (reward accounting, height, ramp, stochastic) and harness v2 in `src/eval_fixed.py` (step and ramp modes; fail = flipped or >10 % of time below 0.2 m; backward, lateral, yaw; joint speed vs Go1 URDF limits 30.1/30.1/20.06 rad/s). Metrics: `runs/diagnose/results.json`, `runs/eval_v2_all/metrics.json`.

**Findings (single seed, flat ground):**
- Reward accounting at command 3.0 (stock reward, per unit time): running baseline gait 0.51, standing policies 0.92–0.95. Energy -0.34 and feet_clearance -0.44 outweigh tracking +0.71; standing still collects pose ~0.49 and yaw tracking ~0.50.
- Experiment A (uniform ±4 m/s from scratch) reproduces the failure reported by Margolis et al. 2022 (Rapid Locomotion): tracking error equal to the command.
- Termination fires only past 90 degrees of tilt, so the earlier "0 % falls" did not detect sagging or lying.
- The simulator enforces torque limits but **no joint speed limit**. B at 3.0 m/s exceeds the Go1 URDF limit in 13 % of control steps (p99 = 1.28x); at 4.0 m/s 23 % (p99 = 1.54x). Baseline: 0 % at 2.0, 3 % at 2.5. Speeds above about 2.5 m/s are therefore not claimable for real hardware.
- Experiment C (B + tracking_sigma 1.0; evaluated at checkpoint 91.75M while still training): partly restores standstill start (1.4–1.7 m/s at 3–4), but lateral 0.5 m/s drops to 0.00–0.12, low-speed tracking loosens (0.85 at 1.0), and ramp speeds are below B. Prediction only partly held.
- No bug found in the training code path (overrides printed, restore confirmed, velocity metric checked against displacement).

**Learned:** test the evaluation before trusting a negative result.
**Next (to agree):** fix the success criteria before the next run; add a joint-speed penalty; scale tracking tolerance with command size; then repeat over several training seeds.

## Addendum 2026-12-07 14:36 – Claude: experiment C, final checkpoint (103.2M)
Training 1271 s; eval reward 24.2 (not comparable across sigma). Harness v2, `runs/eval_v2_C_final/metrics.json`. Supersedes the C numbers in the audit, which used checkpoint 91.75M.
- Ramp: 0.84 / 1.80 / 2.27 / 2.74 / 3.18 / 3.53 m/s at 1.0 / 2.0 / 2.5 / 3.0 / 3.5 / 4.0, 0 % failures.
- From standstill: 1.30 at 3.0; **0.00 at 3.5 and 4.0** (the 91.75M checkpoint managed 1.56 and 1.70).
- Lateral 0.5: 0.20 (ramp), 0.33 (step); backward -1.0: -0.82.
- Verdict unchanged: B is better than C. Wider tracking tolerance alone does not fix the standstill start, and it loosens tracking.

## Check 2026-12-07 17:04 – hu s + Claude: does it run straight or in a circle?
**Done:** `python -u src/check_straight.py` (128 robots, 10 s, forward command ramped, yaw command 0 = "open"; "hold" = outer loop yaw_cmd = clip(0.5*heading_error, -1, 1), no retraining). Plot: `runs/straightness/paths.png`.
**Result:** not a circle with a straight command; a gentle drift.
| Policy, speed | Forward | Median sideways drift, open -> hold | Median heading change, open -> hold |
|---|---|---|---|
| baseline 1.0 | 7.9 m | 0.62 -> 0.15 m | 6.5 -> 1.0 deg |
| baseline 2.5 | 19.7 m | 1.94 -> 1.33 m | 15.6 -> 6.4 deg (all 128 to the right) |
| B 1.0 | 7.7 m | 0.51 -> 0.27 m | 7.4 -> 2.3 deg |
| B 3.0 | 24.0 m | 0.71 -> 0.41 m | 3.7 -> 2.1 deg |
Circling videos seen earlier are expected where the command includes turning: the training `rollout0.mp4` files use random commands (seed 0 starts with yaw -1.16 rad/s), and `cmd_4_vx0_vy0_yaw1.mp4` commands a turn.
**Hypothesis:** the drift is a small left/right asymmetry of the learned gait; the command is a turn *rate*, so nothing pulls the robot back to its original direction.
**Harness gap:** eval_fixed.py does not report heading or sideways drift.

## Milestone 2026-12-07 17:55 – hu s + Claude: live viewer, learning video, payload test
**Done:** `src/play_live.py` (drive a policy in a MuJoCo window with arrow keys; CPU 1.1 ms/step vs GPU 11.8 ms for one robot; window launch checked, keys not yet tried by a person). `src/learning_video.py` -> `runs/videos/learning_progress.mp4`: at a 1.0 m/s command the checkpoints up to 14.7M do not move; 45.9M gives 0.97 and 206M 0.96 m/s. `src/check_payload.py` -> `runs/payload/results.json`.

**Payload result** (rigid mass 10 cm above the trunk, box inertia ignored, never trained with a load, ramp, 128 robots, seed 0), failure rate:
| Payload | Speed | Baseline | B |
|---|---|---|---|
| 4 kg | 2.5 | 17 % | 0 % |
| 6 kg | 2.0 | 13 % | 0 % |
| 6 kg | 2.5 | 82 % | 9 % |

> Correction 2026-12-07: B had 103M **more** training steps than the baseline (309M total vs 206M). Neither the payload gain nor B's higher speed can yet be attributed to the wider command range. A control (baseline continued 100M steps with the stock range) is needed.

**Papers:** Rapid Locomotion (Mini Cheetah): 400M steps, 4000 envs, under 3 h on an RTX 3090, payload randomised -1 to 3 kg, 3.9 m/s on hardware and 5.46 m/s in sim. MuJoCo Playground trains Go1 on restricted command ranges, then fine-tunes with wider ranges.
**Next (to agree):** control run; written pass criteria; 3 seeds; then payload and joint-speed terms in training.
