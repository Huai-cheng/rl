# 05 — World Models & Video/Generative Models for Robotics

All arXiv IDs verified via the arXiv API (Dec 2026). PDFs in `research/papers/05_world_models/`.

## Sub-areas

**A. Latent model-based RL (Dreamer / TD-MPC family).** Learn a compact latent dynamics model from interaction, then train a policy (Dreamer) or plan with MPC (TD-MPC) inside it. Very sample-efficient; DayDreamer showed it can learn on real robots in hours. Main questions are scaling to many tasks and robustness of hyperparameters.
*Resources:* 1 GPU, hours to ~1 day per task. **Feasible on RTX 4060** for DMC/Meta-World/ManiSkill state or small-pixel tasks (TD-MPC2 small models ~1–5M params; DreamerV3 S/M sizes).

**B. Video-prediction policies (text→video→action).** Generate a future video of the task (UniPi, VLP, AVDC, Dreamitate) and recover actions via inverse dynamics or tracking; or use video-predictive features/joint video-action models directly as the policy (GR-1/2, VPP, Seer, UVA). Exploits web-scale video as pretraining.
*Resources:* pretraining needs 8–64+ A100s. **Partially feasible:** fine-tuning released checkpoints (Seer, VPP, UVA) on LIBERO/CALVIN with LoRA/small batches, or training small inverse-dynamics heads, fits 8GB/cloud budget; video model pretraining does not.

**C. Action-conditioned / interactive world simulators & foundation world models.** Large generative models that roll out the world given actions: UniSim, Genie (learns latent actions from unlabeled video), Cosmos, IRASim, Genie Envisioner, Ctrl-World, DIAMOND, and driving models GAIA-1/2. Used as data generators, simulators, or planners.
*Resources:* thousands of GPU-days for pretraining. **Not feasible** to train; inference/fine-tuning of small variants (DIAMOND on Atari, Cosmos-small post-training with heavy offload) is borderline on 8GB.

**D. Latent action models.** Infer discrete/continuous "latent actions" between video frames without action labels (Genie, LAPA), pretrain a policy on them, then map to real actions with little labeled data.
*Resources:* LAPA pretraining is large, but **small-scale LAM experiments (e.g., on Procgen, LIBERO, or SSv2 subsets) are feasible** on one GPU.

**E. Self-supervised representation world models for planning.** Predict in a frozen pretrained feature space (DINO-WM, V-JEPA 2-AC) and plan with CEM/MPC — no pixel reconstruction.
*Resources:* DINO-WM trains on a single GPU on small envs — **feasible**; V-JEPA 2 pretraining is not, but the released encoder can be used frozen.

**F. World models as policy evaluators.** Use a learned simulator to score policies instead of real rollouts (WorldGym, Ctrl-World, Genie Envisioner's sim). Key metric: rank correlation with real success.
*Resources:* depends on base model; **feasible** if using a small/fine-tuned public model and offline datasets.

**G. Real-to-sim with Gaussian splatting / 4D reconstruction.** Reconstruct real scenes as 3D Gaussian splats and embed them in a physics simulator to render photorealistic training data for RL/IL with zero-shot sim2real (SplatSim, Re3Sim).
*Resources:* splat reconstruction ~minutes on a consumer GPU; **feasible** (8GB is tight but works for small scenes with gsplat).

## Open problems / newcomer gaps
- **Physical consistency & action-controllability** of video world models (object permanence, contact); benchmarks for action fidelity, not FVD.
- **Policy evaluation reliability:** when does world-model ranking match the real world? Calibration / uncertainty for world-model evaluators.
- **Long-horizon compounding error** in autoregressive rollouts; cheap fixes (memory, keyframes, latent-space rollouts).
- **Small, efficient world models:** distilling large video models into ones that run on 8GB for MPC in real time.
- **Latent-action ↔ real-action grounding** across embodiments with minimal labels.
- **Combining TD-MPC2/Dreamer with pretrained visual features** (DINO/V-JEPA) for sample-efficient real-robot RL.
- **Splat-based sim for deformables/dynamic scenes** (4D), and automatic physics parameter identification.
- **Reward/success detection inside imagined rollouts** (who judges success in a world model?).

## Papers

| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Mastering Diverse Domains through World Models (DreamerV3) | 2023 | Nature 2025 | A | One fixed-hyperparam RSSM agent across 150+ tasks, incl. Minecraft diamonds | 1 GPU | Yes | [2301.04104](https://arxiv.org/abs/2301.04104) | 2023_dreamerv3.pdf |
| 2 | TD-MPC2: Scalable, Robust World Models for Continuous Control | 2023 | ICLR 2024 | A | Decoder-free latent model + MPPI; 317M multitask agent over 80 tasks | 1 GPU (small) | Yes | [2310.16828](https://arxiv.org/abs/2310.16828) | 2023_tdmpc2.pdf |
| 3 | DayDreamer: World Models for Physical Robot Learning | 2022 | CoRL 2022 | A | Dreamer learns real-robot locomotion/manipulation online in hours | 1 GPU | Yes | [2206.14176](https://arxiv.org/abs/2206.14176) | 2022_daydreamer.pdf |
| 4 | HarmonyDream: Task Harmonization Inside World Models | 2023 | ICML 2024 | A | Auto-balances observation vs reward losses in world-model training | 1 GPU | Yes | [2310.00344](https://arxiv.org/abs/2310.00344) | 2023_harmonydream.pdf |
| 5 | PWM: Policy Learning with Multi-Task World Models | 2024 | ICLR 2025 | A | First-order policy gradients through a smooth pretrained world model | 1 GPU | Yes | [2407.02466](https://arxiv.org/abs/2407.02466) | 2024_pwm.pdf |
| 6 | Diffusion for World Modeling: Visual Details Matter in Atari (DIAMOND) | 2024 | NeurIPS 2024 | C | Diffusion-based pixel world model to train RL agents | 1 GPU | Yes | [2405.12399](https://arxiv.org/abs/2405.12399) | 2024_diamond.pdf |
| 7 | Learning Universal Policies via Text-Guided Video Generation (UniPi) | 2023 | NeurIPS 2023 | B | Text→video plan + inverse dynamics as a universal policy | Large (TPU) | Unofficial | [2302.00111](https://arxiv.org/abs/2302.00111) | 2023_unipi.pdf |
| 8 | Video Language Planning | 2023 | ICLR 2024 | B | Tree search over VLM-proposed subgoals and video rollouts | Large | No | [2310.10625](https://arxiv.org/abs/2310.10625) | 2023_vlp.pdf |
| 9 | Learning to Act from Actionless Videos through Dense Correspondences (AVDC) | 2023 | ICLR 2024 | B | Video gen + optical flow to infer actions without action labels | Moderate (few GPUs) | Yes | [2310.08576](https://arxiv.org/abs/2310.08576) | 2023_avdc.pdf |
| 10 | Dreamitate: Real-World Visuomotor Policy Learning via Video Generation | 2024 | CoRL 2024 | B | Fine-tuned video model generates tool-use demos; tracked tool yields actions | Moderate | Yes | [2406.16862](https://arxiv.org/abs/2406.16862) | 2024_dreamitate.pdf |
| 11 | RoboDreamer: Learning Compositional World Models for Robot Imagination | 2024 | ICML 2024 | B | Compositional language-parsed video generation for unseen tasks | Large | Yes | [2404.12377](https://arxiv.org/abs/2404.12377) | 2024_robodreamer.pdf |
| 12 | Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation (GR-1) | 2023 | ICLR 2024 | B | GPT-style video pretraining then joint frame+action prediction | Large | Yes | [2312.13139](https://arxiv.org/abs/2312.13139) | 2023_gr1.pdf |
| 13 | GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge | 2024 | arXiv (ByteDance) | B | 38M-video pretraining; generalist VLA via video generation | Very large | No | [2410.06158](https://arxiv.org/abs/2410.06158) | 2024_gr2.pdf |
| 14 | Video Prediction Policy (VPP) | 2024 | ICML 2025 | B | Uses predictive features of a video diffusion model as policy representation | Large pretrain; FT moderate | Yes | [2412.14803](https://arxiv.org/abs/2412.14803) | 2024_vpp.pdf |
| 15 | Predictive Inverse Dynamics Models are Scalable Learners (Seer) | 2024 | ICLR 2025 | B | End-to-end foresight-image prediction + inverse dynamics | Moderate | Yes | [2412.15109](https://arxiv.org/abs/2412.15109) | 2024_seer.pdf |
| 16 | Unified Video Action Model (UVA) | 2025 | RSS 2025 | B | Joint video-action latent with decoupled diffusion heads; fast action inference | Moderate | Yes | [2503.00200](https://arxiv.org/abs/2503.00200) | 2025_uva.pdf |
| 17 | Learning Interactive Real-World Simulators (UniSim) | 2023 | ICLR 2024 (Outstanding) | C | Action-conditioned video sim trained on diverse data; train policies inside | Very large | No | [2310.06114](https://arxiv.org/abs/2310.06114) | 2023_unisim.pdf |
| 18 | Genie: Generative Interactive Environments | 2024 | ICML 2024 (Best) | C/D | 11B model learns playable worlds + latent actions from unlabeled videos | Very large | No (unofficial mini) | [2402.15391](https://arxiv.org/abs/2402.15391) | 2024_genie.pdf |
| 19 | Cosmos World Foundation Model Platform for Physical AI | 2025 | arXiv (NVIDIA) | C | Open pretrained video world models + tokenizers for post-training | Very large (inference ≥24GB) | Yes (open weights) | [2501.03575](https://arxiv.org/abs/2501.03575) | 2025_cosmos.pdf |
| 20 | IRASim: A Fine-Grained World Model for Robot Manipulation | 2024 | ICCV 2025 | C | Trajectory-conditioned diffusion transformer for robot video | Large | Yes | [2406.14540](https://arxiv.org/abs/2406.14540) | 2024_irasim.pdf |
| 21 | Genie Envisioner: A Unified World Foundation Platform for Robotic Manipulation | 2025 | arXiv (AgiBot) | C/F | Video world model + action decoder + neural simulator for eval | Very large | Yes | [2508.05635](https://arxiv.org/abs/2508.05635) | 2025_genie_envisioner.pdf |
| 22 | Ctrl-World: A Controllable Generative World Model for Robot Manipulation | 2025 | arXiv | C/F | Multi-view, long-horizon world model to evaluate and improve generalist policies | Large | Yes | [2510.10125](https://arxiv.org/abs/2510.10125) | 2025_ctrlworld.pdf |
| 23 | GAIA-1: A Generative World Model for Autonomous Driving | 2023 | arXiv (Wayve) | C | 9B token world model conditioned on video, text, actions | Very large | No | [2309.17080](https://arxiv.org/abs/2309.17080) | 2023_gaia1.pdf |
| 24 | GAIA-2: A Controllable Multi-View Generative World Model for Driving | 2025 | arXiv (Wayve) | C | Latent diffusion, multi-camera, controllable scenarios | Very large | No | [2503.20523](https://arxiv.org/abs/2503.20523) | 2025_gaia2.pdf |
| 25 | Latent Action Pretraining from Videos (LAPA) | 2024 | ICLR 2025 | D | VQ latent actions from human/robot video pretrain a VLA without action labels | Large (small variants feasible) | Yes | [2410.11758](https://arxiv.org/abs/2410.11758) | 2024_lapa.pdf |
| 26 | DINO-WM: World Models on Pre-trained Visual Features | 2024 | ICML 2025 | E | Predict DINOv2 patch features; zero-shot planning with CEM | 1 GPU | Yes | [2411.04983](https://arxiv.org/abs/2411.04983) | 2024_dinowm.pdf |
| 27 | V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning | 2025 | arXiv (Meta) | E | 1M+ hours video JEPA; action-conditioned head enables zero-shot robot planning | Very large pretrain; frozen use OK | Yes | [2506.09985](https://arxiv.org/abs/2506.09985) | 2025_vjepa2.pdf |
| 28 | WorldGym: World Model as An Environment for Policy Evaluation | 2025 | arXiv | F | Rolls out policies in a video world model, VLM scores success; correlates with real | Moderate | Yes | [2506.00613](https://arxiv.org/abs/2506.00613) | 2025_worldgym.pdf |
| 29 | SplatSim: Zero-Shot Sim2Real Transfer of RGB Manipulation Policies Using Gaussian Splatting | 2024 | ICRA 2025 | G | Replace sim rendering with Gaussian splats for photoreal RGB policies | 1 GPU | Yes | [2409.10161](https://arxiv.org/abs/2409.10161) | 2024_splatsim.pdf |
| 30 | Re3Sim: Generating High-Fidelity Simulation Data via 3D-Photorealistic Real-to-Sim | 2025 | arXiv | G | Splat + mesh real-to-sim pipeline generating large-scale manipulation data | 1–few GPUs | Yes | [2502.08645](https://arxiv.org/abs/2502.08645) | 2025_re3sim.pdf |

Venue notes reflect best knowledge; double-check before citing. Genie 2 / Genie 3 (DeepMind, 2024/2025) are blog-only (no paper/PDF) and omitted from the table.
