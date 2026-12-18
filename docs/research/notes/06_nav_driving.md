# 06 — Learned Navigation, Cost Maps & Autonomous Driving/Racing

All 30 entries have arXiv IDs checked against arxiv.org abs pages. PDFs are in `research/papers/06_nav_driving/`.
Context: the reader is on a Formula Student driverless team (classical SLAM + MPC). Papers that connect a classical stack with learning are marked **[BRIDGE]**.

## Sub-areas

**A. Learned traversability / costmaps (off-road).** A network looks at camera or LiDAR data and predicts how costly or risky each patch of terrain is. Labels come from the robot's own experience ("self-supervised"), for example IMU vibration or the places it actually drove. The resulting costmap goes straight into a classical planner or MPC, so this is a natural way to add learning to an existing stack. (How Does It Feel, V-STRONG, ViPlanner)

**B. Visual navigation foundation models.** One policy is trained on many robots' datasets and maps camera images plus a goal image to waypoints. It can then be fine-tuned or used zero-shot on a new robot. NoMaD uses a diffusion policy to handle both goal-reaching and exploration. (GNM, ViNT, NoMaD)

**C. Vision-language navigation (VLN).** The robot follows natural-language instructions ("go to the kitchen past the sofa"). Current work either fine-tunes video VLMs into navigation VLAs or uses a VLM as a semantic scorer on top of a classical frontier map. (NaVid, Uni-NaVid, NaVILA, VLFM, Mobility VLA)

**D. End-to-end autonomous driving.** These models replace the modular perception → prediction → planning pipeline with one differentiable network, or with a large multimodal model, that outputs the planned trajectory directly. Benchmarks are moving from open-loop nuScenes metrics to NAVSIM and closed-loop CARLA. (UniAD, VAD, GenAD, DiffusionDrive, Hydra-MDP, EMMA, DriveVLM, DriveLM, NAVSIM, Think2Drive)

**E. RL for autonomous racing / agile flight.** RL agents learn to drive at the limit of handling. GT Sophy and its vision-based successor beat top human players in Gran Turismo, and Swift beat human drone-racing champions. Scaramuzza's group argues that RL beats optimal control at racing because RL can optimise the actual task objective directly instead of tracking a fixed reference. (GT vision RL, Reaching the Limit, TC-Driver, Swift*, GT Sophy*)

**F. Learning + MPC / safe learning / residuals [BRIDGE].** Learning is put inside or next to a classical controller. Examples: a learned dynamics model or system identification feeding MPC, an RL policy that calls a differentiable MPC, an RL policy that tracks the reference trajectories an optimiser produces (DTC, TC-Driver), and neural control barrier functions (CBFs) used as safety filters. This sub-area is the most direct entry point for a Formula Student (FS) team. (AC-MPC, DTC, learned sysid racing, neural CBF, TC-Driver)

**G. Scalable driving simulators.** GPU/JAX simulators that replay real driving logs fast enough to train RL with billions of steps. (Waymax, GPUDrive)

## Resources and feasibility (RTX 4060 8GB + ~$27 cloud)

| Sub-area | Typical resources | Feasible? |
|---|---|---|
| A Traversability | Small CNN/ViT heads on a frozen DINO backbone, robot logs, 1 GPU | **Yes.** Training heads on frozen features fits in 8GB. |
| B Nav foundation models | ViNT/NoMaD pretraining takes multi-GPU-days. The released checkpoints are small (~30M params). | **Fine-tune or deploy: yes.** Pretraining from scratch: no. |
| C VLN (VLA-based) | 7B video VLMs trained on 8–64 A100s | **No** for training. Zero-shot VLM + frontier map (VLFM style) is possible with API or small VLMs. |
| D E2E driving | nuScenes/NAVSIM, 8×A100 for UniAD/VAD. EMMA uses Gemini scale. | **Mostly no.** Small NAVSIM agents (TransFuser-sized) can be trained on a cloud A100 within $27 if kept short. |
| E RL racing | Sim (Gran Turismo / Isaac / custom), 1 GPU + many CPU cores. F1TENTH gym is CPU-light. | **Yes** for F1TENTH or custom bicycle-model sims. |
| F Learning + MPC / CBF | Small MLPs, acados/CasADi, 1 GPU or CPU | **Yes. Best fit.** |
| G Sims | JAX/GPU. GPUDrive runs on 1 consumer GPU. | **Yes** (GPUDrive). Waymax works with reduced batch sizes. |

## Open problems a newcomer could attack
1. **Residual RL on an FS MPC:** learn a residual on steering/throttle, or a correction to the tire model, on top of an existing MPC in a cone-track simulator, while keeping safety guarantees through a CBF/tube constraint. Few published FS-specific results exist.
2. **Fast system identification for MPC:** learn tire/dynamics residuals from a few laps (the approach of 2411.17508) and measure how much lap time improves. This works on a 4060.
3. **RL vs MPC at the handling limit on full-scale FS cars:** "Reaching the Limit" was done on drones. The same comparison for cars with cone-based perception noise has not been published.
4. **Learned cone/track costmaps:** self-supervised costmaps for track boundaries when cone detection fails (missing or occluded cones).
5. **Safe sim-to-real for racing RL:** domain randomisation versus learned dynamics; quantifying the sim-to-real gap on small-scale cars.
6. **Closed-loop evaluation of E2E planners** is still poor. NAVSIM-style pseudo-closed-loop metrics are an open benchmark area.
7. **Uncertainty-aware learned costmaps** that tell the MPC when to fall back to conservative behaviour.

## Paper table

| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | Local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | GNM: A General Navigation Model to Drive Any Robot | 2022 | ICRA'23 | B | Cross-embodiment navigation policy trained on 6 robots' datasets | Moderate (few GPUs) | Yes | [2210.03370](https://arxiv.org/abs/2210.03370) | 2022_gnm.pdf |
| 2 | ViNT: A Foundation Model for Visual Navigation | 2023 | CoRL | B | Transformer navigation foundation model, adaptable via prompt tuning | Multi-GPU pretrain; fine-tune on 1 GPU | Yes | [2306.14846](https://arxiv.org/abs/2306.14846) | 2023_vint.pdf |
| 3 | NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration | 2023 | ICRA'24 | B | Diffusion policy with goal masking that unifies exploration and goal-reaching | Small model, deployable on Jetson | Yes | [2310.07896](https://arxiv.org/abs/2310.07896) | 2023_nomad.pdf |
| 4 | How Does It Feel? Self-Supervised Costmap Learning for Off-Road Traversability | 2022 | ICRA'23 | A | IMU-derived traversability labels train a costmap for MPPI | 1 GPU | Yes | [2209.10788](https://arxiv.org/abs/2209.10788) | 2022_howdoesitfeel.pdf |
| 5 | V-STRONG: Visual Self-Supervised Traversability Learning for Off-road Navigation | 2024 | ICRA | A | SAM masks + contrastive learning give visual traversability | 1–2 GPUs | Partial | [2312.16016](https://arxiv.org/abs/2312.16016) | 2024_vstrong.pdf |
| 6 | ViPlanner: Visual Semantic Imperative Learning for Local Navigation | 2023 | ICRA'24 | A/F | Planner trained by backpropagating through a differentiable cost map (imperative learning) | 1 GPU | Yes | [2310.00982](https://arxiv.org/abs/2310.00982) | 2023_viplanner.pdf |
| 7 | NaVid: Video-based VLM Plans the Next Step for VLN | 2024 | RSS | C | Video VLM outputs low-level navigation actions with no map | 7B VLM, multi-A100 | Yes | [2402.15852](https://arxiv.org/abs/2402.15852) | 2024_navid.pdf |
| 8 | Uni-NaVid: Video-based VLA Unifying Embodied Navigation Tasks | 2024 | RSS'25 | C | One VLA for VLN, ObjectNav, tracking, and QA | Multi-A100 | Yes | [2412.06224](https://arxiv.org/abs/2412.06224) | 2024_uninavid.pdf |
| 9 | NaVILA: Legged Robot VLA Model for Navigation | 2024 | RSS'25 | C/F | VLA outputs language-level actions; an RL locomotion policy executes them | Multi-A100 | Yes | [2412.04453](https://arxiv.org/abs/2412.04453) | 2024_navila.pdf |
| 10 | VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation | 2024 | ICRA | C | Classical frontier exploration scored by BLIP-2 similarity | 1 GPU inference | Yes | [2312.03275](https://arxiv.org/abs/2312.03275) | 2024_vlfm.pdf |
| 11 | Mobility VLA: Multimodal Instruction Navigation with Long-Context VLMs and Topological Graphs | 2024 | CoRL | C | Gemini for high-level goal selection + topological-graph low-level planner | API / large | No | [2407.07775](https://arxiv.org/abs/2407.07775) | 2024_mobility_vla.pdf |
| 12 | Planning-oriented Autonomous Driving (UniAD) | 2023 | CVPR (Best Paper) | D | Unified perception/prediction/planning queries optimised for planning | 8–16 A100 | Yes | [2212.10156](https://arxiv.org/abs/2212.10156) | 2023_uniad.pdf |
| 13 | VAD: Vectorized Scene Representation for Efficient AD | 2023 | ICCV | D | Vectorised map/agent representation, fast end-to-end planning | 8 GPUs | Yes | [2303.12077](https://arxiv.org/abs/2303.12077) | 2023_vad.pdf |
| 14 | GenAD: Generative End-to-End Autonomous Driving | 2024 | ECCV | D | Generative latent trajectory model for joint prediction and planning | 8 GPUs | Yes | [2402.11502](https://arxiv.org/abs/2402.11502) | 2024_genad.pdf |
| 15 | DiffusionDrive: Truncated Diffusion Model for End-to-End AD | 2024 | CVPR'25 | D | Anchored truncated diffusion with 2 denoising steps, real-time | 8 GPUs (modest) | Yes | [2411.15139](https://arxiv.org/abs/2411.15139) | 2025_diffusiondrive.pdf |
| 16 | Hydra-MDP: E2E Multimodal Planning with Multi-target Hydra-Distillation | 2024 | CVPR'24 challenge winner | D | Distils rule-based planner metrics into a learned planner | 8+ GPUs | Partial | [2406.06978](https://arxiv.org/abs/2406.06978) | 2024_hydramdp.pdf |
| 17 | NAVSIM: Data-Driven Non-Reactive AV Simulation and Benchmarking | 2024 | NeurIPS D&B | D | Pseudo-simulation benchmark connecting open-loop and closed-loop evaluation | Baselines on 1 GPU possible | Yes | [2406.15349](https://arxiv.org/abs/2406.15349) | 2024_navsim.pdf |
| 18 | EMMA: End-to-End Multimodal Model for Autonomous Driving | 2024 | Waymo / arXiv (TMLR'25) | D | Gemini maps camera input to trajectories as text | TPU-scale | No | [2410.23262](https://arxiv.org/abs/2410.23262) | 2024_emma.pdf |
| 19 | DriveVLM: Convergence of AD and Large VLMs | 2024 | CoRL | D | VLM chain-of-thought planning + classical-planner dual system | Large | No | [2402.12289](https://arxiv.org/abs/2402.12289) | 2024_drivevlm.pdf |
| 20 | DriveLM: Driving with Graph Visual Question Answering | 2023 | ECCV'24 | D | Graph-structured VQA reasoning for driving decisions | Multi-GPU | Yes | [2312.14150](https://arxiv.org/abs/2312.14150) | 2024_drivelm.pdf |
| 21 | Think2Drive: Efficient RL by Thinking in Latent World Model (CARLA v2) | 2024 | ECCV | D/E | DreamerV3-style world-model RL solves CARLA Leaderboard 2 scenarios | 1 A6000, ~3 days | No | [2402.16720](https://arxiv.org/abs/2402.16720) | 2024_think2drive.pdf |
| 22 | A Super-human Vision-based RL Agent for Autonomous Racing in Gran Turismo | 2024 | RLC | E | Successor to GT Sophy using only ego camera input | PlayStation fleet + GPUs | No | [2406.12563](https://arxiv.org/abs/2406.12563) | 2024_gt_vision_rl.pdf |
| 23 | Reaching the Limit in Autonomous Racing: Optimal Control vs RL | 2023 | Science Robotics | E/F | RL beats MPC by optimising the task objective directly, not a reference | 1 GPU, short training | Partial | [2310.10943](https://arxiv.org/abs/2310.10943) | 2023_racing_oc_vs_rl.pdf |
| 24 | TC-Driver: Trajectory Conditioned Driving for Robust Autonomous Racing (RL) **[BRIDGE]** | 2022 | Field Robotics'23 | E/F | RL tracks a classical raceline and is robust to tire-model mismatch (F1TENTH) | CPU / 1 GPU | Yes | [2205.09370](https://arxiv.org/abs/2205.09370) | 2022_tcdriver.pdf |
| 25 | Actor-Critic Model Predictive Control **[BRIDGE]** | 2023 | ICRA'24 | F | Differentiable MPC used as the actor inside RL for agile flight | 1 GPU | Partial | [2306.09852](https://arxiv.org/abs/2306.09852) | 2023_acmpc.pdf |
| 26 | Learning-Based On-Track System Identification for Scaled Autonomous Racing in Under a Minute **[BRIDGE]** | 2024 | RA-L'25 | F | NN residual on a bicycle model → Pacejka tire identification for MPC | CPU | Yes (ForzaETH) | [2411.17508](https://arxiv.org/abs/2411.17508) | 2024_learned_sysid_racing.pdf |
| 27 | DTC: Deep Tracking Control **[BRIDGE]** | 2023 | Science Robotics'24 | F | RL policy tracks trajectories from a model-based optimiser (legged) | 1 GPU (Isaac) | No | [2309.15462](https://arxiv.org/abs/2309.15462) | 2023_dtc.pdf |
| 28 | How to Train Your Neural Control Barrier Function **[BRIDGE]** | 2023 | ICRA'24 | F | Learned CBF safety filters for input-constrained systems | 1 GPU | Yes | [2310.15478](https://arxiv.org/abs/2310.15478) | 2023_neural_cbf.pdf |
| 29 | Waymax: Accelerated Data-Driven Simulator for Large-Scale AD Research | 2023 | NeurIPS D&B | G | JAX simulator built on the Waymo Open Motion Dataset | 1+ GPU/TPU | Yes | [2310.08710](https://arxiv.org/abs/2310.08710) | 2023_waymax.pdf |
| 30 | GPUDrive: Multi-agent Driving Simulation at 1 Million FPS | 2024 | ICLR'25 | G | Madrona-based GPU simulator; trains RL driving agents in hours on 1 GPU | 1 consumer GPU | Yes | [2408.01584](https://arxiv.org/abs/2408.01584) | 2024_gpudrive.pdf |
| 31* | Champion-level drone racing using deep RL (Swift) | 2023 | Nature | E | RL + learned residual dynamics beat human drone champions | 1 GPU | No | [nature.com/articles/s41586-023-06419-4](https://www.nature.com/articles/s41586-023-06419-4) | not downloaded (no arXiv) |
| 32* | Outracing champion Gran Turismo drivers with deep RL (GT Sophy) | 2022 | Nature | E | Distributed SAC with rule-shaped rewards beats top human players | ~1000 PS4s | No | [nature.com/articles/s41586-021-04357-7](https://www.nature.com/articles/s41586-021-04357-7) | not downloaded (no arXiv) |

*No free arXiv PDF.

### Must-read for a Formula Student classical-stack team
TC-Driver (24), learned on-track system identification (26), Reaching the Limit (23), AC-MPC (25), Swift (31), neural CBF (28).
