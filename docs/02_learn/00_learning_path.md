# Learning path: from your FS stack to a fast-running quadruped

Created 2026-12-06 · Reordered 2026-12-07 · Owner: this session
Companion files (other session): `../../PLAN.md` (what to run), `../../LEARNING_GUIDE.md` (shorter overview)

**How to use:** read in order. Each file ends with self-check questions with folded answers. If you cannot answer them, do not move on. Each file adds one idea and rests on the earlier ones.

**Your background (assumed):** probability, Gaussians, maximum likelihood, Bayes, calculus, Laplace and Fourier. Not assumed: neural networks, RL, legged robots.

## The big picture: where every file fits

```text
════════════════════════ TRAINING (in simulation) ════════════════════════

        ┌──────────── SIMULATOR: 1024 robots ─────────────── [08, 09] ┐
        │ command (vx, vy, turn)                               [07]   │
        │ physics 250 Hz  ◄── PD controller ◄── joint targets  [01]   │
        └──▲─────────┬────────────────────┬──────────────────┬────────┘
           │         │ 48 noisy numbers   │ 123 true numbers │ reward [06]
    action │         ▼                    ▼                  │
     (12)  │    ┌─────────┐          ┌─────────┐             │
           └────┤  ACTOR  │          │ CRITIC  │   [03, 04]  │
                └────▲────┘          └────┬────┘             │
                     │                    │ value V          │
                     │                    ▼                  ▼
                     │          ┌───────────────────────────────┐
                     │          │ advantage (GAE)         [05]  │
                     │          └──────┬─────────────────┬──────┘
                     │                 ▼                 ▼
                     │            actor loss        critic loss   [05]
                     │                 └───── Adam ──────┘        [03]
                     └─────── new weights for ACTOR and CRITIC

════════════════════════ DEPLOYMENT (real robot) ═════════════════════════

  sensors + estimator ──48──► ACTOR ──12──► PD controller ──► motors  [02]
                  (frozen: no reward, no critic, no learning)
```

Fast loop (every 20 ms): actor → action → simulator → observation and reward.
Slow loop (every 160 steps per robot): judge, compute losses, update both networks.
Numbers in `[ ]` are the files that explain each part. How we test the result: files 10 and 11.

## The path

| # | File | One new idea | You can then... | Run / open | Status |
|---|---|---|---|---|---|
| 01 | `01_meet_the_problem.md` | The robot, its 48-number view and 12-number action | Describe exactly what the controller sees and does | `code/01_probe_env.py` | **written, verified** |
| 02 | `02_fs_stack_vs_rl.md` | An RL policy is "amortized MPC"; model-based vs model-free | Place every Go1 component on your FS pipeline | `go1/joystick.py` | **rewritten** |
| 03 | `03_math_and_nets.md` | Notation, neural network by hand, gradient descent, why RL has no labels | Read every formula in later files | `code/03_math_toys.py` | **written** |
| 04 | `04_rl_core.md` | MDP, return, value, advantage, policy, exploration, time limits | Read any RL paper's problem statement | `code/04_gridworld.py`, `code/04_learn_corridor.py` | **rewritten** |
| 04b | `04b_policies_and_policy_gradient.md` | Stochastic policies (categorical, Gaussian, σ layouts), log π, ∇J, Spinning Up vocabulary, the raw REINFORCE baseline | Trace one policy-gradient update through every number | none (hand-checked toy) | **written, extended 2026-12-17** |
| 05 | `05_ppo.md` | Raw vs PPO, critic loss, GAE (Brax's exact form), ratio and clipping step by step, batch / minibatch / epoch, what is left to learn | Read the training config and logs | `brax_ppo_config`, TensorBoard | **written, extended 2026-12-17** |
| 06 | `06_reward_design.md` | Reward is the specification | Change one reward term and predict the effect | reward table | **written** |
| 07 | `07_curriculum_and_randomization.md` | Make the task learnable and the policy robust | Design the speed curriculum | `command_config` | **written** |
| 08 | `08_parallel_sim_and_jax.md` | Thousands of simulators in one GPU array (`jit`, `vmap`) | Explain why training takes minutes and how 8 GB limits `num_envs` | smoke-test log | planned |
| 09 | `09_go1_env_anatomy.md` | The environment code, line by line | Edit it safely in `src/envs/fast_go.py` | `joystick.py`, `randomize.py` | planned |
| 10 | `10_ablations_and_statistics.md` | Seeds, standard errors, a pre-registered keep rule | Run and judge ablations A, B, C | `configs/ablations.md` | **written** |
| 11 | `11_reading_the_papers.md` | What to take from each paper | Read each core paper in one sitting | `../research/papers/08_project_core/` | **written** |
| 12 | `12_full_robot_system.md` | Navigation, estimation and safety layers around the policy | Say what a delivery robot needs beyond this project | none | **written** (proposal, not built) |

## Why this order
- **Part A, RL concepts (01–07):** the problem, your stack, the math, the RL core, PPO, then reward and curriculum, which follow directly from what PPO optimises. Running-fast physics (gaits, joint speed and torque limits) goes into 07.
- **Part B, infrastructure (08–09):** the parallel simulator and the environment code. Read when you want to change code.
- **Part C, evidence (10–11):** ablations, statistics and the papers.
- **Part D, the wider system (12):** optional; where the policy would sit on a real robot.

## Conventions in every file
- **Source line** at the top. Anything from code names its file and line; paper claims are marked *unverified* until `../03_papers/` has a note.
- **Term boxes** for every new word; **worked numbers** you can check by hand; **Pause and predict** blocks.
- **Design-choices table** with IDs, **misconceptions** table, **self-check** with folded answers, **glossary**.
- Every number quoted from the environment is produced by a script in `code/`, and the script was run.
