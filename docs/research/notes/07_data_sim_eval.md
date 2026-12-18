# Slice 07: Data, Simulation Infrastructure, Benchmarks & Evaluation

## Sub-areas
1. **Large-scale real robot datasets**: Pool teleoperated demos across labs and robots (OXE, DROID, BridgeData V2, AgiBot World) so generalist policies can be pretrained. The open questions are which data mix helps and how to standardize formats (LeRobot / RLDS).
2. **GPU-parallel simulators**: Run thousands of environments on one GPU (Isaac Lab/Orbit, MuJoCo Playground/MJX, ManiSkill3, Genesis). This makes RL and large-scale evaluation cheap and makes it possible to sweep many seeds.
3. **Benchmarks**: Standard task suites for comparing policies: LIBERO (lifelong), CALVIN (long-horizon language), RoboCasa (kitchens), BEHAVIOR-1K (household), RoboTwin 2.0 (bimanual).
4. **Sim evaluation of real policies / real-to-sim**: SimplerEnv shows that sim success rankings correlate with real ones. RialTo and SplatSim build digital twins, sometimes with Gaussian splatting, for evaluating or training policies.
5. **Synthetic data generation**: MimicGen and DexMimicGen turn ~10 human demos into thousands by splitting them into object-centric segments, transforming those to new scenes, and keeping only successful replays.
6. **Evaluation methodology & statistics (KEY for this user)**: Best practices for real-robot evals: blinding, A/B testing, reporting CIs (empirical-science paper). STEP applies sequential tests to cut the number of trials. RoboArena and AutoEval offer distributed or autonomous real-world evaluation. The TRI LBM paper runs a rigorous Bayesian comparison of multitask models.
7. **Scaling laws**: Data Scaling Laws (Lin et al.) finds that generalization follows a power law in the number of environments and objects, not in the number of demos per environment.
8. **Human / humanoid data**: HumanPlus (shadowing teleop), UMI (handheld gripper), DexCap (mocap gloves) and EgoMimic (egocentric video) collect data without a robot or at lower cost.

## Resources & feasibility (RTX 4060 8GB + ~$27 cloud)
- Datasets: The full OXE and DROID datasets are terabytes. Not feasible to train on in full, but small subsets (LeRobot hub datasets, Bridge subsets) work.
- GPU simulators: ManiSkill3, MJX/Playground and Isaac Lab run on 8GB with hundreds to thousands of envs. Feasible: ManiSkill3 and Playground are the lightest. Isaac Lab needs RTX and about 30GB of disk.
- Benchmarks: LIBERO, CALVIN, RoboCasa and SimplerEnv evals are feasible with small policies (Diffusion Policy, ACT). Evaluating a VLA (OpenVLA 7B) needs 4-bit quantization or cloud time.
- MimicGen/DexMimicGen: Feasible, since generation runs on CPU/sim plus a small policy.
- Real-to-sim with Gaussian splatting: Splat training fits in 8GB for small scenes. Feasible but finicky.
- Eval statistics: Pure methodology work. Very feasible and runs on a CPU.
- Human/humanoid data: Needs hardware (gloves, robots). Mostly infeasible, apart from reusing released data.

## Open problems / gaps for a newcomer
- **Statistically rigorous sim evaluation**: Most benchmark papers report 1–3 seeds with no CIs. A newcomer could audit LIBERO, CALVIN or SimplerEnv results with bootstrap CIs, seed variance and multiple-comparison corrections, then publish a "reality check" paper.
- **Sim–real correlation**: Validate SimplerEnv-style rank correlation on new tasks. Study which sim factors (visual matching, physics parameters) break that correlation.
- **Sequential / adaptive eval in sim**: Apply STEP-style stopping rules to large sim sweeps and estimate how much compute they save.
- **Benchmark saturation**: LIBERO is around 97%+ solved. Harder perturbation splits (LIBERO-Plus/PRO style) and robustness ablations are still needed.
- **Data quality vs quantity**: Ablate MimicGen-generated data (diversity, number of source demos, filtering) on cheap ManiSkill3 or robosuite tasks.
- **Scaling laws in sim**: Reproduce Lin et al.'s environment/object scaling law with procedurally generated sim scenes.

## Papers
| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Open X-Embodiment: Robotic Learning Datasets and RT-X Models | 2023 | ICRA 2024 | Datasets | 1M+ episodes from 22 robots; RT-X shows positive cross-embodiment transfer | TPU pods | Yes | https://arxiv.org/abs/2310.08864 | papers/07_data_sim_eval/2023_open_x_embodiment.pdf |
| 2 | DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset | 2024 | RSS 2024 | Datasets | 76k Franka trajectories across 564 scenes and 13 institutions | Large | Yes | https://arxiv.org/abs/2403.12945 | papers/07_data_sim_eval/2024_droid.pdf |
| 3 | BridgeData V2 | 2023 | CoRL 2023 | Datasets | 60k low-cost WidowX demos across 24 environments | Medium | Yes | https://arxiv.org/abs/2308.12952 | papers/07_data_sim_eval/2023_bridgedata_v2.pdf |
| 4 | AgiBot World Colosseo | 2025 | IROS 2025 | Datasets | 1M+ humanoid/dual-arm trajectories; GO-1 policy | Very large | Yes | https://arxiv.org/abs/2503.06669 | papers/07_data_sim_eval/2025_agibot_world.pdf |
| 5 | LeRobot: An Open-Source Library for End-to-End Robot Learning | 2026 | arXiv | Datasets/tooling | Unified dataset format, policies and low-cost hardware stack | Single GPU | Yes | https://arxiv.org/abs/2602.22818 | papers/07_data_sim_eval/2026_lerobot.pdf |
| 6 | Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning | 2025 | arXiv | Simulators | Successor to Orbit; tiled rendering, sensors, large-scale RL | RTX GPU | Yes | https://arxiv.org/abs/2511.04831 | papers/07_data_sim_eval/2025_isaac_lab.pdf |
| 7 | Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments | 2023 | RA-L | Simulators | Modular Isaac Sim framework for RL and imitation learning | RTX GPU | Yes | https://arxiv.org/abs/2301.04195 | papers/07_data_sim_eval/2023_orbit.pdf |
| 8 | MuJoCo Playground | 2025 | RSS 2025 | Simulators | MJX/JAX envs; train locomotion and manipulation in minutes, zero-shot sim2real | Single GPU | Yes | https://arxiv.org/abs/2502.08844 | papers/07_data_sim_eval/2025_mujoco_playground.pdf |
| 9 | ManiSkill3 | 2024 | RSS 2025 | Simulators | GPU-parallel sim and rendering at 30k+ FPS; many manipulation tasks | Single GPU | Yes | https://arxiv.org/abs/2410.00425 | papers/07_data_sim_eval/2024_maniskill3.pdf |
| 10 | RoboCasa | 2024 | RSS 2024 | Benchmarks | Large kitchen sim with generative assets and MimicGen data | Single GPU | Yes | https://arxiv.org/abs/2406.02523 | papers/07_data_sim_eval/2024_robocasa.pdf |
| 11 | LIBERO | 2023 | NeurIPS 2023 D&B | Benchmarks | Lifelong-learning suites (spatial/object/goal/long); standard VLA benchmark | Single GPU | Yes | https://arxiv.org/abs/2306.03310 | papers/07_data_sim_eval/2023_libero.pdf |
| 12 | CALVIN | 2022 | RA-L | Benchmarks | Long-horizon language-conditioned chained tasks | Single GPU | Yes | https://arxiv.org/abs/2112.03227 | papers/07_data_sim_eval/2022_calvin.pdf |
| 13 | BEHAVIOR-1K | 2024 | CoRL 2022 / arXiv 2024 | Benchmarks | 1,000 human-centered household activities in OmniGibson | RTX GPU | Yes | https://arxiv.org/abs/2403.09227 | papers/07_data_sim_eval/2024_behavior1k.pdf |
| 14 | RoboTwin 2.0 | 2025 | arXiv | Benchmarks/synthetic data | Bimanual data generator plus benchmark with strong domain randomization | Single GPU | Yes | https://arxiv.org/abs/2506.18088 | papers/07_data_sim_eval/2025_robotwin2.pdf |
| 15 | Evaluating Real-World Robot Manipulation Policies in Simulation (SimplerEnv) | 2024 | CoRL 2024 | Sim eval / real2sim | Visual/control matching makes sim rankings correlate with real ones | Single GPU | Yes | https://arxiv.org/abs/2405.05941 | papers/07_data_sim_eval/2024_simplerenv.pdf |
| 16 | Reconciling Reality through Simulation (RialTo) | 2024 | RSS 2024 | Real2sim | Build digital twins from scans, then use RL fine-tuning for robustness | Single GPU | Yes | https://arxiv.org/abs/2403.03949 | papers/07_data_sim_eval/2024_rialto.pdf |
| 17 | SplatSim | 2024 | CoRL WS / ICRA 2025 | Real2sim (Gaussian splatting) | Render sim with Gaussian splats for zero-shot RGB sim2real | Single GPU | Yes | https://arxiv.org/abs/2409.10161 | papers/07_data_sim_eval/2024_splatsim.pdf |
| 18 | MimicGen | 2023 | CoRL 2023 | Synthetic data | 200 human demos become 50k+ via object-centric segment transforms | CPU + GPU | Yes | https://arxiv.org/abs/2310.17596 | papers/07_data_sim_eval/2023_mimicgen.pdf |
| 19 | DexMimicGen | 2024 | ICRA 2025 | Synthetic data | Extends MimicGen to bimanual dexterous humanoids | Single GPU | Yes | https://arxiv.org/abs/2410.24185 | papers/07_data_sim_eval/2024_dexmimicgen.pdf |
| 20 | Robot Learning as an Empirical Science: Best Practices for Policy Evaluation | 2024 | arXiv (Kress-Gazit et al.) | Eval methodology | Defines eval protocols, metrics, CIs and reporting standards | None | N/A | https://arxiv.org/abs/2409.09491 | papers/07_data_sim_eval/2024_empirical_science_eval.pdf |
| 21 | Is Your Imitation Learning Policy Better than Mine? (STEP) | 2025 | arXiv | Eval methodology | Near-optimal sequential test that cuts real trials while controlling error | CPU | Yes | https://arxiv.org/abs/2503.10966 | papers/07_data_sim_eval/2025_step_policy_comparison.pdf |
| 22 | A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation | 2025 | arXiv (TRI) | Eval methodology | Blind, randomized sim+real eval with Bayesian stats of multitask pretraining | Large | Partial | https://arxiv.org/abs/2507.05331 | papers/07_data_sim_eval/2025_lbm_careful_examination.pdf |
| 23 | RoboArena | 2025 | arXiv | Eval methodology | Crowd-sourced, distributed pairwise real-world evaluation of generalist policies | Real robots | Yes | https://arxiv.org/abs/2506.18123 | papers/07_data_sim_eval/2025_roboarena.pdf |
| 24 | AutoEval | 2025 | arXiv | Eval methodology | Autonomous 24/7 real-world eval with learned success detectors and resets | Real robots | Yes | https://arxiv.org/abs/2503.24278 | papers/07_data_sim_eval/2025_autoeval.pdf |
| 25 | Data Scaling Laws in Imitation Learning for Robotic Manipulation | 2024 | ICLR 2025 | Scaling laws | Power law in number of environments/objects; prescribes an efficient collection strategy | Medium | Yes | https://arxiv.org/abs/2410.18647 | papers/07_data_sim_eval/2024_data_scaling_laws.pdf |
| 26 | HumanPlus | 2024 | CoRL 2024 | Humanoid teleop data | RGB-camera shadowing of human body motion for humanoid data and imitation | Real humanoid | Yes | https://arxiv.org/abs/2406.10454 | papers/07_data_sim_eval/2024_humanplus.pdf |
| 27 | Universal Manipulation Interface (UMI) | 2024 | RSS 2024 | Human data | Handheld gripper for in-the-wild demos that transfer to robots | Single GPU | Yes | https://arxiv.org/abs/2402.10329 | papers/07_data_sim_eval/2024_umi.pdf |
| 28 | DexCap | 2024 | RSS 2024 | Human data | Portable mocap gloves for dexterous demonstration capture | Single GPU | Yes | https://arxiv.org/abs/2403.07788 | papers/07_data_sim_eval/2024_dexcap.pdf |
| 29 | EgoMimic | 2024 | ICRA 2025 | Video-to-robot | Co-trains on egocentric human video and robot data | Single GPU | Yes | https://arxiv.org/abs/2410.24221 | papers/07_data_sim_eval/2024_egomimic.pdf |

Note: Genesis (2024 simulator) has no arXiv paper. Code: https://github.com/Genesis-Embodied-AI/Genesis
