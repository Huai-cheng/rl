# rl: legged-robot reinforcement learning in MuJoCo

Simulation-only reinforcement learning for legged robots, trained with Brax PPO on MuJoCo MJX using MuJoCo Playground. The repository holds two projects that share one Python environment and one `docs/` tree.

| Project | Folder | Status |
|---|---|---|
| Unitree Go1 quadruped: fast, robust velocity tracking and an obstacle course | [`go1/`](go1/) | Working pipeline; one training seed per setup so far (exploratory) |
| Humanoid: how much policy memory does a humanoid need, and what does it cost? | [`humanoid/`](humanoid/) | Planning; no humanoid run yet |

## Layout

```text
rl/
├── go1/
│   ├── src/            Go1 code (training, evaluation, demos)
│   ├── runs/           Go1 results, videos (not in git)
│   ├── logs/           Go1 training logs and checkpoints (not in git)
│   └── run_overnight.sh   unattended queue: start | status | stop
├── humanoid/
│   └── src/            humanoid code (empty so far)
├── docs/               shared documentation (see below)
├── PLAN.md             original Go1 plan, phases 0 to 4
├── LEARNING_GUIDE.md   learning guide used while building the Go1 project
├── pyproject.toml, uv.lock, requirements-frozen.txt   one shared environment
└── third_party/        local clone of mujoco_playground (not in git)
```

Each robot keeps its own code, runs and logs. The environment, `third_party/` and `docs/` are shared.

## Setup

Requirements: Linux or WSL2, Python 3.12, an NVIDIA GPU with CUDA 12, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # installs the pinned environment into .venv
```

Notes:
- `playground==0.2.0` is pinned on purpose. Newer releases are a different framework and do not include the Go1 tasks.
- `pyproject.toml` contains a `find-links` path to a local wheel folder, used to avoid re-downloading large CUDA wheels on a slow link. Remove or change it if that folder does not exist on your machine.
- The training entry point calls `third_party/mujoco_playground/rss2025/learning/train_jax_ppo.py`. Clone MuJoCo Playground there (it is ignored by git) before training.
- Full step-by-step setup with expected outputs is in [`PLAN.md`](PLAN.md), Phase 0.

## Running Go1

Scripts use paths relative to the current directory, so run them from inside `go1/`:

```bash
cd go1
../.venv/bin/python src/run_train.py --help      # train one run
../.venv/bin/python src/evaluate.py --help       # fixed-command evaluation
./run_overnight.sh status                        # check the unattended queue
```

Main scripts in `go1/src/`:

| File | Purpose |
|---|---|
| `run_train.py` | Wrapper around the Playground PPO training script |
| `run_all.py` | Unattended queue: train, evaluate, render |
| `evaluate.py`, `eval_fixed.py` | Seeded evaluation with fixed commands |
| `course_env.py`, `demo_course.py` | Straight-line obstacle course and demo video |
| `check_*.py`, `diagnose.py` | Robustness, payload, terrain and straightness checks |

Run outputs go to `go1/runs/` and `go1/logs/`, which are not tracked by git.

## Humanoid study (planned)

Question: under a fixed small compute budget (a local 8 GB GPU plus about 136 USD of cloud time), which kind of policy memory makes a humanoid most robust to hidden-state gaps such as delay, noise, pushes, payload and friction, and what does each design cost to train and run?

Variants planned: no memory, stacked frames, GRU, causal transformer, auxiliary estimator head, two-stage latent, an EKF base-velocity estimate, and a privileged oracle as the upper bound. The plan, scoring of research directions, literature check and kill criteria are in [`docs/research/01_direction_and_paper_idea.md`](docs/research/01_direction_and_paper_idea.md). Everything in that plan is simulation only; no real-robot claim is made.

## Documentation

| Where | What |
|---|---|
| [`docs/02_learn/`](docs/02_learn/) | Learning path for RL, starting at `00_learning_path.md` (policy gradients in `04b`, PPO in `05`) |
| [`docs/journal/`](docs/journal/) | Dated lab notes and an index of attempts |
| [`docs/05_progress/`](docs/05_progress/) | Go1 experiments report and proposals |
| [`docs/research/`](docs/research/) | Literature survey, humanoid direction and paper idea, researcher framework |
| [`docs/03_papers/INDEX.md`](docs/03_papers/INDEX.md) | Index of downloaded papers (PDFs are not in git) |

Some folder descriptions in `docs/README.md` are out of date and have not yet been refreshed.

## Status and limits

- Simulation only, no hardware.
- Go1 results are exploratory: one training seed per setup, so differences between setups are not statistically established.
- The humanoid study has not started; novelty claims in its plan come from a partial literature check and have not been verified.

## License

No license has been chosen yet.
