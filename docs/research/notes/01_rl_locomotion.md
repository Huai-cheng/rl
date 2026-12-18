# Slice 01: RL for Locomotion, Agile Control & Sim-to-Real

All arXiv IDs below were checked against arxiv.org abstract pages (Dec 2026). PDFs live in `research/papers/01_rl_locomotion/`.

## Sub-areas

**A. Massively parallel GPU-sim RL (the foundation).** Run thousands of robot copies at once in a GPU simulator (Isaac Gym/Isaac Lab, MuJoCo MJX/Playground, Genesis), train PPO for a few minutes to hours, and deploy. Reward is mostly "track a commanded velocity" plus penalties for torque, jerky actions, and falling. "Learning to walk in minutes" (4096 envs, about 20 minutes on one GPU) established the recipe that almost every later paper uses.

**B. Quadruped agility and parkour.** Extend A with perception (a depth camera or height map) and hard terrain curricula (gaps, boxes, stairs) so robots jump, climb, and run. Usual pipeline: train a teacher with privileged terrain info in sim, then distill it into a student that only uses onboard depth (DAgger or behavior cloning). Some work adds safety (Agile But Safe), constraints (SoloParkour), or a behavior-multiplicity interface (Walk These Ways).

**C. Humanoid locomotion and whole-body control (WBC).** The same RL recipe applied to bipeds and humanoids (Unitree H1/G1, Berkeley Humanoid). Recent work trains one policy to *track human motion* from retargeted mocap such as AMASS. This enables teleoperation (H2O, OmniH2O, HumanPlus, HOMIE), expressive motion (ExBody 1/2), and general controllers (HOVER, BeyondMimic). Other work covers sequence-model policies (next-token prediction), getting up after falls, and soccer.

**D. Sim-to-real techniques.** Domain randomization (friction, mass, latency, motor strength), teacher-student / privileged learning, history-based implicit system identification (adaptation modules, DreamWaQ's context estimator), learned delta-action models that correct sim physics with real data (ASAP), and LLM-designed rewards and randomization ranges (Eureka, DrEureka).

**E. Drones and racing RL.** Train quadrotor policies in fast simulators with reward = progress along the race track. Champion-level racing showed RL beating optimal control because RL optimizes the task objective directly and handles model mismatch through randomization.

## Typical resources and feasibility (RTX 4060 8GB + ~$27 cloud)

| Sub-area | GPU / sim time | Real robot? | Data | Feasible on 4060 + $27? |
|---|---|---|---|---|
| A. Parallel RL (flat/rough walking) | One consumer GPU; 20 min to 2 h with 2048–4096 envs | No (sim only is fine) | None | **Yes.** Isaac Lab or MuJoCo Playground with Go2/A1/G1 rough-terrain tasks fit in 8 GB with about 2048 envs. |
| B. Parkour (teacher-student, depth) | 1 RTX 3090/4090-class GPU; 1–3 days total (depth rendering in the student phase is the bottleneck) | Needed for real claims | None | **Partly.** The teacher fits. The depth student is tight on 8 GB, so cut envs or use height maps. Cloud budget covers about 30–60 h of an A10/L4. |
| C. Humanoid WBC / motion tracking | 1–8 GPUs (A100/4090); 1–4 days; large mocap sets | Usually (Unitree G1/H1) | AMASS/LAFAN retargeting | **Small-scale only.** Track a subset of motions in sim. A full HOVER/BeyondMimic replication is too large. |
| D. Sim-to-real (DR, ASAP, DrEureka) | Same as base task; DrEureka/Eureka also need LLM API calls | Yes for real validation (ASAP needs real rollouts) | Small real data | **Sim-to-sim proxy is feasible** (e.g. Isaac to MuJoCo transfer as a stand-in for real). |
| E. Drone racing | CPU/GPU sim; hours | Yes for real; many sim-only papers | None | **Yes in sim** (e.g. Flightmare/gym-pybullet-drones style). |

## Open problems / gaps for a newcomer

- **Sim-to-sim gap benchmarks.** Systematically measure Isaac to MuJoCo to Genesis transfer and which randomizations matter. This is cheap, publishable, and needs no robot.
- **Sample- and compute-efficient locomotion.** Most work assumes 4096 envs. Off-policy methods (SAC/FastTD3-style) or world models on small GPUs are underexplored for low-budget labs.
- **Reward design automation.** Eureka-style LLM reward search for new skills, and robustness of LLM-written rewards. Needs API budget, not GPUs.
- **Fall recovery and safety** for humanoids: unified locomotion + get-up + safe-falling policies, and constrained RL with formal guarantees.
- **Unified generalist controllers.** One policy for many embodiments, or across locomotion and manipulation (loco-manipulation), is still open.
- **Perception for agility.** Robust depth/RGB students under lighting changes, and distillation without a big teacher-student performance gap.
- **Evaluation.** There is no standard benchmark for agility or humanoid WBC, so results are hard to compare.

## Papers

| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | Local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Learning to Walk in Minutes Using Massively Parallel Deep RL | 2021 | CoRL'21 | A | Thousands of Isaac Gym envs + game-inspired terrain curriculum; walking in minutes | 1 GPU, ~20 min | Yes (legged_gym) | [2109.11978](https://arxiv.org/abs/2109.11978) | 2021_learning_to_walk_minutes.pdf |
| 2 | MuJoCo Playground | 2025 | RSS'25 | A | JAX/MJX GPU sim suite; locomotion and manipulation policies trained in minutes, sim-to-real | 1 GPU, minutes | Yes | [2502.08844](https://arxiv.org/abs/2502.08844) | 2025_mujoco_playground.pdf |
| 3 | Walk These Ways | 2022 | CoRL'22 | B | One policy with a gait-parameter command space for tuning behavior at deploy time | 1 GPU, hours | Yes | [2212.03238](https://arxiv.org/abs/2212.03238) | 2022_walk_these_ways.pdf |
| 4 | Robot Parkour Learning | 2023 | CoRL'23 | B | Soft-to-hard dynamics RL for parkour skills, distilled into a depth-vision policy | 1 GPU, ~days | Yes | [2309.05665](https://arxiv.org/abs/2309.05665) | 2023_robot_parkour.pdf |
| 5 | Extreme Parkour with Legged Robots | 2023 | ICRA'24 | B | End-to-end depth policy for high jumps and long gaps on a low-cost A1; teacher-student | 1 GPU | Yes | [2309.14341](https://arxiv.org/abs/2309.14341) | 2023_extreme_parkour.pdf |
| 6 | ANYmal Parkour | 2023 | Sci. Robotics'24 | B | Hierarchical perception + navigation + skill modules for parkour | Multi-GPU | Partial | [2306.14874](https://arxiv.org/abs/2306.14874) | 2023_anymal_parkour.pdf |
| 7 | DreamWaQ | 2023 | ICRA'23 | B/D | Blind locomotion with an implicit terrain/context estimator (asymmetric actor-critic) | 1 GPU | Partial | [2301.10602](https://arxiv.org/abs/2301.10602) | 2023_dreamwaq.pdf |
| 8 | Barkour | 2023 | RSS'23 | B | Agility benchmark course; specialist policies distilled into a generalist transformer | TPU/GPU cluster | No | [2305.14654](https://arxiv.org/abs/2305.14654) | 2023_barkour.pdf |
| 9 | Agile But Safe | 2024 | RSS'24 | B | High-speed collision-free running with a learned reach-avoid value and recovery policy | 1 GPU | Yes | [2401.17583](https://arxiv.org/abs/2401.17583) | 2024_agile_but_safe.pdf |
| 10 | SoloParkour | 2024 | CoRL'24 | B | Constrained RL from privileged experience for visual parkour on a light robot | 1 GPU | Yes | [2409.13678](https://arxiv.org/abs/2409.13678) | 2024_soloparkour.pdf |
| 11 | Learning-based Legged Locomotion: State of the Art and Future Perspectives | 2024 | IJRR'25 | Survey | Survey of RL legged locomotion, sim-to-real, and open issues | n/a | n/a | [2406.01152](https://arxiv.org/abs/2406.01152) | 2024_legged_survey.pdf |
| 12 | Real-World Humanoid Locomotion with RL | 2023 | Sci. Robotics'24 | C | Causal transformer over history; zero-shot sim-to-real humanoid walking | 1–few GPUs | No | [2303.03381](https://arxiv.org/abs/2303.03381) | 2023_real_world_humanoid_loco.pdf |
| 13 | Humanoid Locomotion as Next Token Prediction | 2024 | NeurIPS'24 | C | Autoregressive transformer trained on sim, mocap, and YouTube trajectories | Multi-GPU | No | [2402.19469](https://arxiv.org/abs/2402.19469) | 2024_humanoid_next_token.pdf |
| 14 | Learning Agile Soccer Skills for a Bipedal Robot with Deep RL | 2023 | Sci. Robotics'24 | C/D | Skill teachers + self-play distilled into a 1v1 soccer policy on small humanoids | Large (DeepMind) | No | [2304.13653](https://arxiv.org/abs/2304.13653) | 2023_bipedal_soccer.pdf |
| 15 | Humanoid Parkour Learning | 2024 | CoRL'24 | C | End-to-end vision humanoid parkour (jump, climb) via fractal-noise terrain | 1 GPU | Partial | [2406.10759](https://arxiv.org/abs/2406.10759) | 2024_humanoid_parkour.pdf |
| 16 | Expressive Whole-Body Control for Humanoid Robots (ExBody) | 2024 | RSS'24 | C | Upper body imitates mocap while lower body tracks velocity robustly | 1 GPU | Yes | [2402.16796](https://arxiv.org/abs/2402.16796) | 2024_exbody.pdf |
| 17 | ExBody2 | 2024 | arXiv | C | Better data curation + teacher-student for expressive whole-body tracking | 1–few GPUs | Partial | [2412.13196](https://arxiv.org/abs/2412.13196) | 2024_exbody2.pdf |
| 18 | H2O: Human-to-Humanoid Real-Time Whole-Body Teleoperation | 2024 | IROS'24 | C | Sim-to-data motion filtering + RL tracker for RGB-camera teleoperation | 1 GPU | Yes | [2403.04436](https://arxiv.org/abs/2403.04436) | 2024_h2o.pdf |
| 19 | OmniH2O | 2024 | CoRL'24 | C | Universal teleoperation interface (VR, RGB, language) + learning autonomy from demos | 1–few GPUs | Yes | [2406.08858](https://arxiv.org/abs/2406.08858) | 2024_omnih2o.pdf |
| 20 | HumanPlus | 2024 | CoRL'24 | C | Shadowing via RL low-level policy + imitation of collected demos | 1 GPU | Yes | [2406.10454](https://arxiv.org/abs/2406.10454) | 2024_humanplus.pdf |
| 21 | HOVER | 2024 | ICRA'25 | C | One neural WBC distilled from a motion-tracking oracle supports many control modes | Multi-GPU | Yes | [2410.21229](https://arxiv.org/abs/2410.21229) | 2024_hover.pdf |
| 22 | Berkeley Humanoid | 2024 | arXiv | C | Low-cost research humanoid designed for easy RL sim-to-real | 1 GPU | Partial | [2407.21781](https://arxiv.org/abs/2407.21781) | 2024_berkeley_humanoid.pdf |
| 23 | HOMIE | 2025 | RSS'25 | C | Exoskeleton cockpit + RL lower-body policy for humanoid loco-manipulation | 1 GPU | Yes | [2502.13013](https://arxiv.org/abs/2502.13013) | 2025_homie.pdf |
| 24 | Learning Getting-Up Policies for Real-World Humanoid Robots | 2025 | RSS'25 | C | Two-stage curriculum RL for getting up from diverse fallen poses | 1 GPU | Yes | [2502.12152](https://arxiv.org/abs/2502.12152) | 2025_getting_up.pdf |
| 25 | BeyondMimic | 2025 | arXiv | C | Scalable motion tracking + guided diffusion for versatile humanoid skills | Multi-GPU | Yes | [2508.08241](https://arxiv.org/abs/2508.08241) | 2025_beyondmimic.pdf |
| 26 | ASAP | 2025 | RSS'25 | D | Learn a delta-action model from real rollouts to fix sim physics, then fine-tune agile humanoid skills | 1–few GPUs + real robot | Yes | [2502.01143](https://arxiv.org/abs/2502.01143) | 2025_asap.pdf |
| 27 | Eureka | 2023 | ICLR'24 | D | LLM writes and evolves reward code for RL in Isaac Gym | GPU + LLM API | Yes | [2310.12931](https://arxiv.org/abs/2310.12931) | 2023_eureka.pdf |
| 28 | DrEureka | 2024 | RSS'24 | D | LLM designs both rewards and domain-randomization ranges for sim-to-real | GPU + LLM API | Yes | [2406.01967](https://arxiv.org/abs/2406.01967) | 2024_dreureka.pdf |
| 29 | Reaching the Limit in Autonomous Racing: Optimal Control vs RL | 2023 | Sci. Robotics'23 | E | Shows why RL beats optimal control for drone racing (it optimizes the task objective directly) | 1 GPU/CPU | No | [2310.10943](https://arxiv.org/abs/2310.10943) | 2023_racing_oc_vs_rl.pdf |

Not on arXiv / no free PDF (listed for completeness): Kaufmann et al., "Champion-level drone racing using deep RL", Nature 2023, https://www.nature.com/articles/s41586-023-06419-4.
