# Robot Learning Survey & Project Ranking (Dec 2026)

**For:** Simulation & Validation Engineer, FS-AI (ROS 2, GraphSLAM, MPC, ablation methodology) + AI-agent intern + transformer-recsys intern.
**Budget:** RTX 4060 8 GB + 100 AED (~$27, ≈ 10–15 cloud A100-hours). **Goal:** industry + research lab.

Files: `00_fields_explained.md` (beginner guide) · `notes/0X_*.md` (per-field deep notes: sub-areas, resources, open gaps, annotated paper tables) · `papers/0X_*/` (PDFs).

---

## 1. The 7 fields at a glance

| # | Field | Core idea (one line) | Main sub-areas | Compute to *do research* | Fits your 4060 + $27? |
|---|---|---|---|---|---|
| 1 | **RL locomotion & sim-to-real** | Train in thousands of parallel sim copies with PPO; randomize physics so it survives the real world | Parallel GPU RL · quadruped parkour · humanoid whole-body control · sim-to-real (DR, teacher-student, ASAP) · drone/racing RL | 1 GPU, 20 min–2 days | ✅ walking/rough terrain; ⚠️ parkour depth students; ❌ full humanoid WBC |
| 2 | **Manipulation by imitation** | Copy demos with generative policies that output action *chunks* | Diffusion/flow policies · ACT · 3D policies (DP3) · bimanual/dexterous · cheap teleop · **RL fine-tuning of BC (residual, DSRL, DPPO)** | 8–24 GB, hours | ✅ DP/ACT/DP3 in sim; residual RL is cheapest niche |
| 3 | **VLA foundation models** | Pretrained VLM + action head → "language in, motor commands out" | Token VLAs (RT-2, OpenVLA) · flow/diffusion VLAs (π0, GR00T) · action tokenization (FAST) · cross-embodiment · **small VLAs & efficient FT (SmolVLA, OFT)** · VLA + RL post-training · reasoning VLAs | Pretrain: 100s–1000s GPU-days. FT: 8 GB (SmolVLA) to 1×A100 (OpenVLA LoRA) | ✅ SmolVLA/Octo FT locally; ⚠️ 1–2 cloud LoRA runs of OpenVLA/π0 |
| 4 | **VLM/LLM for robotics** | Language models plan, reason spatially, write rewards, detect failures | LLM planning/code-as-policy · VLM spatial constraints (VoxPoser, ReKep) · spatial-reasoning VLMs · embodied CoT · **LLM reward generation (Eureka)** · 3D scene graphs · failure detection | API $ + small GPU | ✅ mostly inference/API; LoRA on 2–3B VLMs |
| 5 | **World models** | Learn "how the world changes", then plan/train inside it | Latent MBRL (DreamerV3, TD-MPC2) · video-prediction policies · foundation world sims (Genie, Cosmos) · latent actions · DINO-WM/V-JEPA planning · **world models as policy evaluators** · Gaussian-splat real-to-sim | Small MBRL: 1 GPU. Video WMs: thousands of GPU-days | ✅ TD-MPC2/DINO-WM small tasks; ❌ video WM pretraining |
| 6 | **Navigation, driving & racing** | Learned costmaps/planners, end-to-end driving, RL at the handling limit | Learned traversability · nav foundation models (ViNT/NoMaD) · VLN · E2E driving (UniAD, DiffusionDrive, NAVSIM) · **RL racing** · **learning + MPC / CBF safety [bridge to your stack]** · GPU driving sims | CPU–1 GPU for racing/MPC; 8×A100 for E2E driving | ✅✅ racing, residual-MPC, costmaps; ❌ big E2E driving |
| 7 | **Data, sim & evaluation** | The infrastructure: datasets, GPU sims, benchmarks, *rigorous evaluation* | Large datasets (OXE, DROID) · GPU sims (Isaac Lab, ManiSkill3, Playground) · benchmarks (LIBERO, CALVIN) · sim-eval of real policies (SimplerEnv) · synthetic data (MimicGen) · **eval statistics** · scaling laws | CPU–1 GPU | ✅✅ almost everything |

Detailed sub-area explanations, per-sub-area resource tables and open problems: see `notes/`.

### How they connect
Data & sims (7) feed every learner. Imitation (2) scaled up with VLM backbones becomes VLAs (3). VLAs are improved by RL (1/2-F) and judged by evaluators (7, 5-F). LLMs/VLMs (4) sit on top as planners/reward writers. World models (5) are learned simulators that may replace parts of (7). Your FS stack is field 6 — the entry point.

---

## 2. Ranking dimensions (confirmed)

1 CV delta · 2 Hiring demand · 3 Compute fit (4060 + $27) · 4 Time to credible result · 5 Leverage of your background · 6 Sim-only feasible · 7 Publishability (open gap) · 8 Demo value · 9 Field momentum · 10 Risk (5 = low).
Weights: CV delta, hiring demand ×2; compute fit, time ×1.5; rest ×1. Max = 60.

## 3. Ranked project list (concrete projects, not just fields)

| Rank | Project | Field | CV Δ | Hire | Comp | Time | Lev | Sim | Pub | Demo | Mom | Risk | **Score** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **Residual RL on top of your FS MPC** (PPO learns steering/throttle corrections in eufs_sim / bicycle sim; CBF/command-gate keeps it safe; your ablation protocol for evaluation) | 6F + 1 | 5 | 4 | 5 | 4 | 5 | 5 | 4 | 5 | 4 | 4 | **53** |
| **2** | **SmolVLA fine-tune + small-scale RL post-training on LIBERO/ManiSkill** (LoRA locally; GRPO/PPO gains on a 450M VLA — gap #1 in notes/03) | 3E/F | 5 | 5 | 4 | 3 | 3 | 5 | 4 | 4 | 5 | 3 | **51.5** |
| **3** | **"Reality check" of VLA/IL benchmarks** — seeds, bootstrap CIs, perturbation splits on LIBERO/SimplerEnv, sequential testing (pre-registered keep-rules = your FS method) | 7 | 4 | 4 | 5 | 4 | 5 | 5 | 5 | 2 | 4 | 5 | **50.5** |
| 4 | **Locomotion: Go2/G1 rough terrain in MuJoCo Playground + sim-to-sim transfer benchmark** (Isaac→MuJoCo, which randomizations matter) | 1A/D | 5 | 5 | 4 | 4 | 3 | 5 | 3 | 5 | 4 | 4 | **50** |
| 5 | **RL vs MPC at the handling limit for FS cars** ("Reaching the Limit" for cars, with cone-perception noise) | 6E | 4 | 3 | 5 | 3 | 5 | 5 | 5 | 5 | 3 | 3 | **46.5** |
| 6 | **Learned tire/dynamics residual for MPC from a few laps** (fast sysid → lap time) | 6F | 3 | 3 | 5 | 5 | 5 | 5 | 4 | 3 | 3 | 5 | **45.5** |
| 7 | **LLM-agent robot control with verification tools** (agent + skill APIs in ManiSkill; reflection/verifier ablations) — leverages agent internship | 4A/G | 3 | 4 | 4 | 5 | 4 | 5 | 3 | 4 | 4 | 4 | **45** |
| 8 | **Residual RL / DSRL on Diffusion Policy** (Robomimic/ManiSkill head-to-head under fixed budget) | 2F | 4 | 4 | 4 | 3 | 2 | 5 | 4 | 3 | 4 | 3 | **43.5** |
| 9 | **Eureka-style LLM reward design for racing/manipulation** (cost-aware search) | 4E | 3 | 3 | 4 | 4 | 4 | 5 | 3 | 3 | 3 | 4 | **41** |
| 10 | **TD-MPC2 / DINO-WM on small tasks, or world-model-as-evaluator correlation study** | 5A/F | 4 | 3 | 3 | 2 | 3 | 5 | 4 | 3 | 4 | 2 | **38.5** |
| 11 | Learned self-supervised costmap for missing/occluded cones | 6A | 3 | 3 | 4 | 3 | 4 | 4 | 3 | 3 | 3 | 3 | 37.5 |
| ✗ | Pretraining a VLA / video world model / E2E driving model | 3,5,6D | — | — | 1 | 1 | — | — | — | — | — | 1 | out of budget |

### Recommended path (≈4–6 months, part-time)
1. **Month 1–2 — Project 1 (Residual RL on MPC).** Builds directly on your test bench; first learned-policy line on your CV; strong demo video. Add project 5's comparison as an ablation if time allows.
2. **Month 2–4 — Project 2 (SmolVLA + RL).** Gives the foundation-model line industry wants. Spend the 100 AED on one OpenVLA-OFT/π0 LoRA baseline run.
3. **Throughout — Project 3 style rigor.** Apply your pre-registered ablation + CI methodology to projects 1 & 2 and write it up (arXiv / CoRL-ICRA workshop). That's what separates you from tutorial-followers.

Resulting CV story: *classical autonomy → learned control on a real stack → foundation models, all evaluated with research-grade rigor.*

### Must-read first (10)
Learning to Walk in Minutes (2109.11978) · Diffusion Policy · ACT/ALOHA · OpenVLA · π0 · SmolVLA · OpenVLA-OFT · Champion-level drone racing / Reaching the Limit (RL vs OC) · DTC / learned-sysid racing (bridge papers in notes/06) · Robot-learning empirical-science evaluation paper (notes/07).

---

## 4. Full paper list
Total entries: 212; unique arXiv IDs: 195

### 01 — RL locomotion & sim-to-real (29)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| Learning to Walk in Minutes Using Massively Parallel Deep RL | 2021 | CoRL'21 | [2109.11978](https://arxiv.org/abs/2109.11978) | — |
| MuJoCo Playground | 2025 | RSS'25 | [2502.08844](https://arxiv.org/abs/2502.08844) | — |
| Walk These Ways | 2022 | CoRL'22 | [2212.03238](https://arxiv.org/abs/2212.03238) | — |
| Robot Parkour Learning | 2023 | CoRL'23 | [2309.05665](https://arxiv.org/abs/2309.05665) | papers/01_rl_locomotion/2023_robot_parkour.pdf |
| Extreme Parkour with Legged Robots | 2023 | ICRA'24 | [2309.14341](https://arxiv.org/abs/2309.14341) | papers/01_rl_locomotion/2023_extreme_parkour.pdf |
| ANYmal Parkour | 2023 | Sci. Robotics'24 | [2306.14874](https://arxiv.org/abs/2306.14874) | papers/01_rl_locomotion/2023_anymal_parkour.pdf |
| DreamWaQ | 2023 | ICRA'23 | [2301.10602](https://arxiv.org/abs/2301.10602) | — |
| Barkour | 2023 | RSS'23 | [2305.14654](https://arxiv.org/abs/2305.14654) | — |
| Agile But Safe | 2024 | RSS'24 | [2401.17583](https://arxiv.org/abs/2401.17583) | — |
| SoloParkour | 2024 | CoRL'24 | [2409.13678](https://arxiv.org/abs/2409.13678) | — |
| Learning-based Legged Locomotion: State of the Art and Future Perspectives | 2024 | IJRR'25 | [2406.01152](https://arxiv.org/abs/2406.01152) | — |
| Real-World Humanoid Locomotion with RL | 2023 | Sci. Robotics'24 | [2303.03381](https://arxiv.org/abs/2303.03381) | papers/01_rl_locomotion/2023_real_world_humanoid_loco.pdf |
| Humanoid Locomotion as Next Token Prediction | 2024 | NeurIPS'24 | [2402.19469](https://arxiv.org/abs/2402.19469) | — |
| Learning Agile Soccer Skills for a Bipedal Robot with Deep RL | 2023 | Sci. Robotics'24 | [2304.13653](https://arxiv.org/abs/2304.13653) | — |
| Humanoid Parkour Learning | 2024 | CoRL'24 | [2406.10759](https://arxiv.org/abs/2406.10759) | papers/01_rl_locomotion/2024_humanoid_parkour.pdf |
| Expressive Whole-Body Control for Humanoid Robots (ExBody) | 2024 | RSS'24 | [2402.16796](https://arxiv.org/abs/2402.16796) | papers/01_rl_locomotion/2024_exbody.pdf |
| ExBody2 | 2024 | arXiv | [2412.13196](https://arxiv.org/abs/2412.13196) | — |
| H2O: Human-to-Humanoid Real-Time Whole-Body Teleoperation | 2024 | IROS'24 | [2403.04436](https://arxiv.org/abs/2403.04436) | papers/01_rl_locomotion/2024_h2o.pdf |
| OmniH2O | 2024 | CoRL'24 | [2406.08858](https://arxiv.org/abs/2406.08858) | papers/01_rl_locomotion/2024_omnih2o.pdf |
| HumanPlus | 2024 | CoRL'24 | [2406.10454](https://arxiv.org/abs/2406.10454) | papers/01_rl_locomotion/2024_humanplus.pdf |
| HOVER | 2024 | ICRA'25 | [2410.21229](https://arxiv.org/abs/2410.21229) | — |
| Berkeley Humanoid | 2024 | arXiv | [2407.21781](https://arxiv.org/abs/2407.21781) | — |
| HOMIE | 2025 | RSS'25 | [2502.13013](https://arxiv.org/abs/2502.13013) | — |
| Learning Getting-Up Policies for Real-World Humanoid Robots | 2025 | RSS'25 | [2502.12152](https://arxiv.org/abs/2502.12152) | — |
| BeyondMimic | 2025 | arXiv | [2508.08241](https://arxiv.org/abs/2508.08241) | — |
| ASAP | 2025 | RSS'25 | [2502.01143](https://arxiv.org/abs/2502.01143) | papers/01_rl_locomotion/2025_asap.pdf |
| Eureka | 2023 | ICLR'24 | [2310.12931](https://arxiv.org/abs/2310.12931) | papers/01_rl_locomotion/2023_eureka.pdf |
| DrEureka | 2024 | RSS'24 | [2406.01967](https://arxiv.org/abs/2406.01967) | papers/01_rl_locomotion/2024_dreureka.pdf |
| Reaching the Limit in Autonomous Racing: Optimal Control vs RL | 2023 | Sci. Robotics'23 | [2310.10943](https://arxiv.org/abs/2310.10943) | papers/01_rl_locomotion/2023_racing_oc_vs_rl.pdf |

### 02 — Manipulation / imitation (28)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| Diffusion Policy: Visuomotor Policy Learning via Action Diffusion | 2023 | RSS 2023 / IJRR | [2303.04137](https://arxiv.org/abs/2303.04137) | papers/02_manipulation_il/2023_diffusion_policy.pdf |
| Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT/ALOHA) | 2023 | RSS 2023 | [2304.13705](https://arxiv.org/abs/2304.13705) | papers/02_manipulation_il/2023_act_aloha.pdf |
| Mobile ALOHA | 2024 | CoRL 2024 | [2401.02117](https://arxiv.org/abs/2401.02117) | papers/02_manipulation_il/2024_mobile_aloha.pdf |
| ALOHA Unleashed: A Simple Recipe for Robot Dexterity | 2024 | CoRL 2024 | [2410.13126](https://arxiv.org/abs/2410.13126) | papers/02_manipulation_il/2024_aloha_unleashed.pdf |
| 3D Diffusion Policy (DP3) | 2024 | RSS 2024 | [2403.03954](https://arxiv.org/abs/2403.03954) | papers/02_manipulation_il/2024_dp3.pdf |
| Universal Manipulation Interface (UMI) | 2024 | RSS 2024 | [2402.10329](https://arxiv.org/abs/2402.10329) | papers/02_manipulation_il/2024_umi.pdf |
| 3D Diffuser Actor | 2024 | CoRL 2024 | [2402.10885](https://arxiv.org/abs/2402.10885) | papers/02_manipulation_il/2024_3d_diffuser_actor.pdf |
| Consistency Policy | 2024 | RSS 2024 | [2405.07503](https://arxiv.org/abs/2405.07503) | papers/02_manipulation_il/2024_consistency_policy.pdf |
| Bidirectional Decoding (BID) | 2024 | ICLR 2025 | [2408.17355](https://arxiv.org/abs/2408.17355) | papers/02_manipulation_il/2024_bid.pdf |
| Diffusion Policy Policy Optimization (DPPO) | 2024 | ICLR 2025 | [2409.00588](https://arxiv.org/abs/2409.00588) | papers/02_manipulation_il/2024_dppo.pdf |
| Policy Decorator | 2024 | ICLR 2025 | [2412.13630](https://arxiv.org/abs/2412.13630) | papers/02_manipulation_il/2024_policy_decorator.pdf |
| From Imitation to Refinement — Residual RL for Precise Assembly (ResiP) | 2024 | ICRA 2025 | [2407.16677](https://arxiv.org/abs/2407.16677) | papers/02_manipulation_il/2024_resip.pdf |
| HIL-SERL: Precise and Dexterous Manipulation via Human-in-the-Loop RL | 2024 | Science Robotics 2025 | [2410.21845](https://arxiv.org/abs/2410.21845) | papers/02_manipulation_il/2024_hil_serl.pdf |
| DexCap | 2024 | RSS 2024 | [2403.07788](https://arxiv.org/abs/2403.07788) | papers/02_manipulation_il/2024_dexcap.pdf |
| Open-TeleVision | 2024 | CoRL 2024 | [2407.01512](https://arxiv.org/abs/2407.01512) | papers/02_manipulation_il/2024_open_television.pdf |
| GELLO | 2023 | IROS 2024 | [2309.13037](https://arxiv.org/abs/2309.13037) | papers/02_manipulation_il/2023_gello.pdf |
| BAKU | 2024 | NeurIPS 2024 | [2406.07539](https://arxiv.org/abs/2406.07539) | papers/02_manipulation_il/2024_baku.pdf |
| VQ-BeT: Behavior Generation with Latent Actions | 2024 | ICML 2024 | [2403.03181](https://arxiv.org/abs/2403.03181) | papers/02_manipulation_il/2024_vq_bet.pdf |
| Data Scaling Laws in Imitation Learning for Robotic Manipulation | 2024 | ICLR 2025 | [2410.18647](https://arxiv.org/abs/2410.18647) | papers/02_manipulation_il/2024_data_scaling_laws.pdf |
| Generalizable Humanoid Manipulation with 3D Diffusion Policies (iDP3) | 2024 | IROS 2025 | [2410.10803](https://arxiv.org/abs/2410.10803) | papers/02_manipulation_il/2024_idp3.pdf |
| Learning Visuotactile Skills with Two Multifingered Hands (HATO) | 2024 | ICRA 2025 | [2404.16823](https://arxiv.org/abs/2404.16823) | papers/02_manipulation_il/2024_hato.pdf |
| RDT-1B: Diffusion Foundation Model for Bimanual Manipulation | 2024 | ICLR 2025 | [2410.07864](https://arxiv.org/abs/2410.07864) | papers/02_manipulation_il/2024_rdt1b.pdf |
| AnyTeleop | 2023 | RSS 2023 | [2307.04577](https://arxiv.org/abs/2307.04577) | papers/02_manipulation_il/2023_anyteleop.pdf |
| Equivariant Diffusion Policy | 2024 | CoRL 2024 | [2407.01812](https://arxiv.org/abs/2407.01812) | papers/02_manipulation_il/2024_equidiff.pdf |
| FlowPolicy: Consistency Flow Matching for 3D Policies | 2024 | AAAI 2025 | [2412.04987](https://arxiv.org/abs/2412.04987) | papers/02_manipulation_il/2024_flowpolicy.pdf |
| DemoGen: Synthetic Demonstration Generation | 2025 | RSS 2025 | [2502.16932](https://arxiv.org/abs/2502.16932) | papers/02_manipulation_il/2025_demogen.pdf |
| Steering Your Diffusion Policy with Latent Space RL (DSRL) | 2025 | CoRL 2025 | [2506.15799](https://arxiv.org/abs/2506.15799) | papers/02_manipulation_il/2025_dsrl.pdf |
| ConRFT: Reinforced Fine-tuning for VLA via Consistency Policy | 2025 | RSS 2025 | [2502.05450](https://arxiv.org/abs/2502.05450) | papers/02_manipulation_il/2025_conrft.pdf |

### 03 — VLA foundation models (34)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | 2023 | CoRL 2023 | [2307.15818](https://arxiv.org/abs/2307.15818) | papers/03_vla/2023_rt2.pdf |
| Open X-Embodiment: Robotic Learning Datasets and RT-X Models | 2023 | ICRA 2024 | [2310.08864](https://arxiv.org/abs/2310.08864) | papers/03_vla/2023_open_x_embodiment.pdf |
| LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning | 2023 | NeurIPS 2023 D&B | [2306.03310](https://arxiv.org/abs/2306.03310) | — |
| Vision-Language Foundation Models as Effective Robot Imitators (RoboFlamingo) | 2023 | ICLR 2024 | [2311.01378](https://arxiv.org/abs/2311.01378) | — |
| OpenVLA: An Open-Source Vision-Language-Action Model | 2024 | CoRL 2024 | [2406.09246](https://arxiv.org/abs/2406.09246) | papers/03_vla/2024_openvla.pdf |
| Octo: An Open-Source Generalist Robot Policy | 2024 | RSS 2024 | [2405.12213](https://arxiv.org/abs/2405.12213) | papers/03_vla/2024_octo.pdf |
| π0: A Vision-Language-Action Flow Model for General Robot Control | 2024 | RSS 2025 | [2410.24164](https://arxiv.org/abs/2410.24164) | papers/03_vla/2024_pi0.pdf |
| π0.5: a Vision-Language-Action Model with Open-World Generalization | 2025 | CoRL 2025 | [2504.16054](https://arxiv.org/abs/2504.16054) | papers/03_vla/2025_pi05.pdf |
| FAST: Efficient Action Tokenization for Vision-Language-Action Models | 2025 | RSS 2025 | [2501.09747](https://arxiv.org/abs/2501.09747) | papers/03_vla/2025_fast.pdf |
| GR00T N1: An Open Foundation Model for Generalist Humanoid Robots | 2025 | arXiv (NVIDIA) | [2503.14734](https://arxiv.org/abs/2503.14734) | papers/03_vla/2025_gr00t_n1.pdf |
| Gemini Robotics: Bringing AI into the Physical World | 2025 | arXiv (DeepMind) | [2503.20020](https://arxiv.org/abs/2503.20020) | papers/03_vla/2025_gemini_robotics.pdf |
| Gemini Robotics 1.5 | 2025 | arXiv (DeepMind) | [2510.03342](https://arxiv.org/abs/2510.03342) | — |
| RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation (dup) | 2024 | ICLR 2025 | [2410.07864](https://arxiv.org/abs/2410.07864) | papers/03_vla/2024_rdt1b.pdf |
| Scaling Proprioceptive-Visual Learning with Heterogeneous Pre-trained Transformers (HPT) | 2024 | NeurIPS 2024 | [2409.20537](https://arxiv.org/abs/2409.20537) | papers/03_vla/2024_hpt.pdf |
| CogACT: A Foundational VLA Model for Synergizing Cognition and Action | 2024 | arXiv | [2411.19650](https://arxiv.org/abs/2411.19650) | papers/03_vla/2024_cogact.pdf |
| SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics | 2025 | arXiv (HF) | [2506.01844](https://arxiv.org/abs/2506.01844) | papers/03_vla/2025_smolvla.pdf |
| Fine-Tuning VLA Models: Optimizing Speed and Success (OpenVLA-OFT) | 2025 | RSS 2025 | [2502.19645](https://arxiv.org/abs/2502.19645) | papers/03_vla/2025_openvla_oft.pdf |
| TinyVLA: Towards Fast, Data-Efficient VLA Models | 2024 | RA-L 2025 | [2409.12514](https://arxiv.org/abs/2409.12514) | papers/03_vla/2024_tinyvla.pdf |
| BitVLA: 1-bit VLA Models for Robotics Manipulation | 2025 | arXiv | [2506.07530](https://arxiv.org/abs/2506.07530) | — |
| SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning | 2025 | arXiv (ICLR 2026 sub.) | [2509.09674](https://arxiv.org/abs/2509.09674) | — |
| VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable RL | 2025 | arXiv | [2505.18719](https://arxiv.org/abs/2505.18719) | — |
| What Can RL Bring to VLA Generalization? An Empirical Study (RL4VLA) | 2025 | NeurIPS 2025 | [2505.19789](https://arxiv.org/abs/2505.19789) | — |
| Improving VLA Models with Online RL (iRe-VLA) | 2025 | ICRA 2025 | [2501.16664](https://arxiv.org/abs/2501.16664) | — |
| ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy (dup) | 2025 | RSS 2025 | [2502.05450](https://arxiv.org/abs/2502.05450) | — |
| RLinf-VLA: A Unified and Efficient Framework for VLA+RL Training | 2025 | arXiv | [2510.06710](https://arxiv.org/abs/2510.06710) | — |
| π*0.6: a VLA That Learns From Experience (RECAP) | 2025 | arXiv (PI) | [2511.14759](https://arxiv.org/abs/2511.14759) | — |
| SpatialVLA: Exploring Spatial Representations for VLA Models | 2025 | RSS 2025 | [2501.15830](https://arxiv.org/abs/2501.15830) | — |
| Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aircraft (CrossFormer) | 2024 | CoRL 2024 | [2408.11812](https://arxiv.org/abs/2408.11812) | — |
| 3D-VLA: A 3D Vision-Language-Action Generative World Model | 2024 | ICML 2024 | [2403.09631](https://arxiv.org/abs/2403.09631) | — |
| GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge | 2024 | arXiv (ByteDance) | [2410.06158](https://arxiv.org/abs/2410.06158) | — |
| Magma: A Foundation Model for Multimodal AI Agents | 2025 | CVPR 2025 | [2502.13130](https://arxiv.org/abs/2502.13130) | — |
| DexVLA: VLA with Plug-In Diffusion Expert | 2025 | CoRL 2025 | [2502.05855](https://arxiv.org/abs/2502.05855) | — |
| HybridVLA: Collaborative Diffusion and Autoregression in a Unified VLA | 2025 | arXiv | [2503.10631](https://arxiv.org/abs/2503.10631) | — |
| UniVLA: Learning to Act Anywhere with Task-centric Latent Actions | 2025 | RSS 2025 | [2505.06111](https://arxiv.org/abs/2505.06111) | — |

### 04 — VLM/LLM for robotics (32)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| Do As I Can, Not As I Say (SayCan) | 2022 | CoRL | [2204.01691](https://arxiv.org/abs/2204.01691) | papers/04_vlm_llm/2022_saycan.pdf |
| Code as Policies | 2022 | ICRA 2023 | [2209.07753](https://arxiv.org/abs/2209.07753) | papers/04_vlm_llm/2022_code_as_policies.pdf |
| Inner Monologue | 2022 | CoRL | [2207.05608](https://arxiv.org/abs/2207.05608) | papers/04_vlm_llm/2022_inner_monologue.pdf |
| ProgPrompt | 2022 | ICRA 2023 | [2209.11302](https://arxiv.org/abs/2209.11302) | — |
| Look Before You Leap (ViLA) | 2023 | arXiv | [2311.17842](https://arxiv.org/abs/2311.17842) | — |
| AutoRT | 2024 | ICML | [2401.12963](https://arxiv.org/abs/2401.12963) | — |
| VoxPoser | 2023 | CoRL | [2307.05973](https://arxiv.org/abs/2307.05973) | papers/04_vlm_llm/2023_voxposer.pdf |
| ReKep | 2024 | CoRL | [2409.01652](https://arxiv.org/abs/2409.01652) | papers/04_vlm_llm/2024_rekep.pdf |
| MOKA | 2024 | RSS | [2403.03174](https://arxiv.org/abs/2403.03174) | papers/04_vlm_llm/2024_moka.pdf |
| CoPa | 2024 | IROS | [2403.08248](https://arxiv.org/abs/2403.08248) | papers/04_vlm_llm/2024_copa.pdf |
| PIVOT | 2024 | ICML | [2402.07872](https://arxiv.org/abs/2402.07872) | — |
| SpatialVLM | 2024 | CVPR | [2401.12168](https://arxiv.org/abs/2401.12168) | papers/04_vlm_llm/2024_spatialvlm.pdf |
| SpatialRGPT | 2024 | NeurIPS | [2406.01584](https://arxiv.org/abs/2406.01584) | — |
| RoboPoint | 2024 | CoRL | [2406.10721](https://arxiv.org/abs/2406.10721) | papers/04_vlm_llm/2024_robopoint.pdf |
| RoboRefer | 2025 | NeurIPS | [2506.04308](https://arxiv.org/abs/2506.04308) | — |
| RoboBrain | 2025 | CVPR | [2502.21257](https://arxiv.org/abs/2502.21257) | — |
| Cosmos-Reason1 | 2025 | arXiv (NVIDIA) | [2503.15558](https://arxiv.org/abs/2503.15558) | — |
| Gemini Robotics (dup) | 2025 | arXiv (DeepMind) | [2503.20020](https://arxiv.org/abs/2503.20020) | — |
| Gemini Robotics 1.5 (dup) | 2025 | arXiv (DeepMind) | [2510.03342](https://arxiv.org/abs/2510.03342) | — |
| Magma (dup) | 2025 | CVPR | [2502.13130](https://arxiv.org/abs/2502.13130) | — |
| Embodied Chain-of-Thought (ECoT) | 2024 | CoRL | [2407.08693](https://arxiv.org/abs/2407.08693) | papers/04_vlm_llm/2024_embodied_cot.pdf |
| Eureka (dup) | 2023 | ICLR 2024 | [2310.12931](https://arxiv.org/abs/2310.12931) | papers/04_vlm_llm/2023_eureka.pdf |
| Text2Reward | 2023 | ICLR 2024 | [2309.11489](https://arxiv.org/abs/2309.11489) | papers/04_vlm_llm/2023_text2reward.pdf |
| DrEureka (dup) | 2024 | RSS | [2406.01967](https://arxiv.org/abs/2406.01967) | — |
| RL-VLM-F | 2024 | ICML | [2402.03681](https://arxiv.org/abs/2402.03681) | papers/04_vlm_llm/2024_rl_vlm_f.pdf |
| Vision Language Models are In-Context Value Learners (GVL) | 2024 | ICLR 2025 | [2411.04549](https://arxiv.org/abs/2411.04549) | — |
| ConceptGraphs | 2023 | ICRA 2024 | [2309.16650](https://arxiv.org/abs/2309.16650) | papers/04_vlm_llm/2023_conceptgraphs.pdf |
| OpenGraph | 2024 | IROS | [2403.09412](https://arxiv.org/abs/2403.09412) | — |
| OK-Robot | 2024 | CoRL | [2401.12202](https://arxiv.org/abs/2401.12202) | papers/04_vlm_llm/2024_ok_robot.pdf |
| REFLECT | 2023 | CoRL | [2306.15724](https://arxiv.org/abs/2306.15724) | — |
| AHA | 2024 | ICLR 2025 | [2410.00371](https://arxiv.org/abs/2410.00371) | — |
| RoboVQA | 2023 | ICRA 2024 | [2311.00899](https://arxiv.org/abs/2311.00899) | — |

### 05 — World models (30)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| Mastering Diverse Domains through World Models (DreamerV3) | 2023 | Nature 2025 | [2301.04104](https://arxiv.org/abs/2301.04104) | papers/05_world_models/2023_dreamerv3.pdf |
| TD-MPC2: Scalable, Robust World Models for Continuous Control | 2023 | ICLR 2024 | [2310.16828](https://arxiv.org/abs/2310.16828) | papers/05_world_models/2023_tdmpc2.pdf |
| DayDreamer: World Models for Physical Robot Learning | 2022 | CoRL 2022 | [2206.14176](https://arxiv.org/abs/2206.14176) | papers/05_world_models/2022_daydreamer.pdf |
| HarmonyDream: Task Harmonization Inside World Models | 2023 | ICML 2024 | [2310.00344](https://arxiv.org/abs/2310.00344) | papers/05_world_models/2023_harmonydream.pdf |
| PWM: Policy Learning with Multi-Task World Models | 2024 | ICLR 2025 | [2407.02466](https://arxiv.org/abs/2407.02466) | papers/05_world_models/2024_pwm.pdf |
| Diffusion for World Modeling: Visual Details Matter in Atari (DIAMOND) | 2024 | NeurIPS 2024 | [2405.12399](https://arxiv.org/abs/2405.12399) | papers/05_world_models/2024_diamond.pdf |
| Learning Universal Policies via Text-Guided Video Generation (UniPi) | 2023 | NeurIPS 2023 | [2302.00111](https://arxiv.org/abs/2302.00111) | papers/05_world_models/2023_unipi.pdf |
| Video Language Planning | 2023 | ICLR 2024 | [2310.10625](https://arxiv.org/abs/2310.10625) | papers/05_world_models/2023_vlp.pdf |
| Learning to Act from Actionless Videos through Dense Correspondences (AVDC) | 2023 | ICLR 2024 | [2310.08576](https://arxiv.org/abs/2310.08576) | papers/05_world_models/2023_avdc.pdf |
| Dreamitate: Real-World Visuomotor Policy Learning via Video Generation | 2024 | CoRL 2024 | [2406.16862](https://arxiv.org/abs/2406.16862) | papers/05_world_models/2024_dreamitate.pdf |
| RoboDreamer: Learning Compositional World Models for Robot Imagination | 2024 | ICML 2024 | [2404.12377](https://arxiv.org/abs/2404.12377) | papers/05_world_models/2024_robodreamer.pdf |
| Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation (GR-1) | 2023 | ICLR 2024 | [2312.13139](https://arxiv.org/abs/2312.13139) | papers/05_world_models/2023_gr1.pdf |
| GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge (dup) | 2024 | arXiv (ByteDance) | [2410.06158](https://arxiv.org/abs/2410.06158) | papers/05_world_models/2024_gr2.pdf |
| Video Prediction Policy (VPP) | 2024 | ICML 2025 | [2412.14803](https://arxiv.org/abs/2412.14803) | papers/05_world_models/2024_vpp.pdf |
| Predictive Inverse Dynamics Models are Scalable Learners (Seer) | 2024 | ICLR 2025 | [2412.15109](https://arxiv.org/abs/2412.15109) | papers/05_world_models/2024_seer.pdf |
| Unified Video Action Model (UVA) | 2025 | RSS 2025 | [2503.00200](https://arxiv.org/abs/2503.00200) | papers/05_world_models/2025_uva.pdf |
| Learning Interactive Real-World Simulators (UniSim) | 2023 | ICLR 2024 (Outstanding) | [2310.06114](https://arxiv.org/abs/2310.06114) | papers/05_world_models/2023_unisim.pdf |
| Genie: Generative Interactive Environments | 2024 | ICML 2024 (Best) | [2402.15391](https://arxiv.org/abs/2402.15391) | papers/05_world_models/2024_genie.pdf |
| Cosmos World Foundation Model Platform for Physical AI | 2025 | arXiv (NVIDIA) | [2501.03575](https://arxiv.org/abs/2501.03575) | papers/05_world_models/2025_cosmos.pdf |
| IRASim: A Fine-Grained World Model for Robot Manipulation | 2024 | ICCV 2025 | [2406.14540](https://arxiv.org/abs/2406.14540) | papers/05_world_models/2024_irasim.pdf |
| Genie Envisioner: A Unified World Foundation Platform for Robotic Manipulation | 2025 | arXiv (AgiBot) | [2508.05635](https://arxiv.org/abs/2508.05635) | papers/05_world_models/2025_genie_envisioner.pdf |
| Ctrl-World: A Controllable Generative World Model for Robot Manipulation | 2025 | arXiv | [2510.10125](https://arxiv.org/abs/2510.10125) | papers/05_world_models/2025_ctrlworld.pdf |
| GAIA-1: A Generative World Model for Autonomous Driving | 2023 | arXiv (Wayve) | [2309.17080](https://arxiv.org/abs/2309.17080) | papers/05_world_models/2023_gaia1.pdf |
| GAIA-2: A Controllable Multi-View Generative World Model for Driving | 2025 | arXiv (Wayve) | [2503.20523](https://arxiv.org/abs/2503.20523) | papers/05_world_models/2025_gaia2.pdf |
| Latent Action Pretraining from Videos (LAPA) | 2024 | ICLR 2025 | [2410.11758](https://arxiv.org/abs/2410.11758) | papers/05_world_models/2024_lapa.pdf |
| DINO-WM: World Models on Pre-trained Visual Features | 2024 | ICML 2025 | [2411.04983](https://arxiv.org/abs/2411.04983) | papers/05_world_models/2024_dinowm.pdf |
| V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning | 2025 | arXiv (Meta) | [2506.09985](https://arxiv.org/abs/2506.09985) | papers/05_world_models/2025_vjepa2.pdf |
| WorldGym: World Model as An Environment for Policy Evaluation | 2025 | arXiv | [2506.00613](https://arxiv.org/abs/2506.00613) | papers/05_world_models/2025_worldgym.pdf |
| SplatSim: Zero-Shot Sim2Real Transfer of RGB Manipulation Policies Using Gaussian Splatting | 2024 | ICRA 2025 | [2409.10161](https://arxiv.org/abs/2409.10161) | papers/05_world_models/2024_splatsim.pdf |
| Re3Sim: Generating High-Fidelity Simulation Data via 3D-Photorealistic Real-to-Sim | 2025 | arXiv | [2502.08645](https://arxiv.org/abs/2502.08645) | papers/05_world_models/2025_re3sim.pdf |

### 06 — Navigation, driving & racing (30)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| GNM: A General Navigation Model to Drive Any Robot | 2022 | ICRA'23 | [2210.03370](https://arxiv.org/abs/2210.03370) | papers/06_nav_driving/2022_gnm.pdf |
| ViNT: A Foundation Model for Visual Navigation | 2023 | CoRL | [2306.14846](https://arxiv.org/abs/2306.14846) | papers/06_nav_driving/2023_vint.pdf |
| NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration | 2023 | ICRA'24 | [2310.07896](https://arxiv.org/abs/2310.07896) | papers/06_nav_driving/2023_nomad.pdf |
| How Does It Feel? Self-Supervised Costmap Learning for Off-Road Traversability | 2022 | ICRA'23 | [2209.10788](https://arxiv.org/abs/2209.10788) | papers/06_nav_driving/2022_howdoesitfeel.pdf |
| V-STRONG: Visual Self-Supervised Traversability Learning for Off-road Navigation | 2024 | ICRA | [2312.16016](https://arxiv.org/abs/2312.16016) | papers/06_nav_driving/2024_vstrong.pdf |
| ViPlanner: Visual Semantic Imperative Learning for Local Navigation | 2023 | ICRA'24 | [2310.00982](https://arxiv.org/abs/2310.00982) | papers/06_nav_driving/2023_viplanner.pdf |
| NaVid: Video-based VLM Plans the Next Step for VLN | 2024 | RSS | [2402.15852](https://arxiv.org/abs/2402.15852) | papers/06_nav_driving/2024_navid.pdf |
| Uni-NaVid: Video-based VLA Unifying Embodied Navigation Tasks | 2024 | RSS'25 | [2412.06224](https://arxiv.org/abs/2412.06224) | papers/06_nav_driving/2024_uninavid.pdf |
| NaVILA: Legged Robot VLA Model for Navigation | 2024 | RSS'25 | [2412.04453](https://arxiv.org/abs/2412.04453) | papers/06_nav_driving/2024_navila.pdf |
| VLFM: Vision-Language Frontier Maps for Zero-Shot Semantic Navigation | 2024 | ICRA | [2312.03275](https://arxiv.org/abs/2312.03275) | papers/06_nav_driving/2024_vlfm.pdf |
| Mobility VLA: Multimodal Instruction Navigation with Long-Context VLMs and Topological Graphs | 2024 | CoRL | [2407.07775](https://arxiv.org/abs/2407.07775) | papers/06_nav_driving/2024_mobility_vla.pdf |
| Planning-oriented Autonomous Driving (UniAD) | 2023 | CVPR (Best Paper) | [2212.10156](https://arxiv.org/abs/2212.10156) | papers/06_nav_driving/2023_uniad.pdf |
| VAD: Vectorized Scene Representation for Efficient AD | 2023 | ICCV | [2303.12077](https://arxiv.org/abs/2303.12077) | papers/06_nav_driving/2023_vad.pdf |
| GenAD: Generative End-to-End Autonomous Driving | 2024 | ECCV | [2402.11502](https://arxiv.org/abs/2402.11502) | papers/06_nav_driving/2024_genad.pdf |
| DiffusionDrive: Truncated Diffusion Model for End-to-End AD | 2024 | CVPR'25 | [2411.15139](https://arxiv.org/abs/2411.15139) | papers/06_nav_driving/2025_diffusiondrive.pdf |
| Hydra-MDP: E2E Multimodal Planning with Multi-target Hydra-Distillation | 2024 | CVPR'24 challenge winner | [2406.06978](https://arxiv.org/abs/2406.06978) | papers/06_nav_driving/2024_hydramdp.pdf |
| NAVSIM: Data-Driven Non-Reactive AV Simulation and Benchmarking | 2024 | NeurIPS D&B | [2406.15349](https://arxiv.org/abs/2406.15349) | papers/06_nav_driving/2024_navsim.pdf |
| EMMA: End-to-End Multimodal Model for Autonomous Driving | 2024 | Waymo / arXiv (TMLR'25) | [2410.23262](https://arxiv.org/abs/2410.23262) | papers/06_nav_driving/2024_emma.pdf |
| DriveVLM: Convergence of AD and Large VLMs | 2024 | CoRL | [2402.12289](https://arxiv.org/abs/2402.12289) | papers/06_nav_driving/2024_drivevlm.pdf |
| DriveLM: Driving with Graph Visual Question Answering | 2023 | ECCV'24 | [2312.14150](https://arxiv.org/abs/2312.14150) | papers/06_nav_driving/2024_drivelm.pdf |
| Think2Drive: Efficient RL by Thinking in Latent World Model (CARLA v2) | 2024 | ECCV | [2402.16720](https://arxiv.org/abs/2402.16720) | papers/06_nav_driving/2024_think2drive.pdf |
| A Super-human Vision-based RL Agent for Autonomous Racing in Gran Turismo | 2024 | RLC | [2406.12563](https://arxiv.org/abs/2406.12563) | papers/06_nav_driving/2024_gt_vision_rl.pdf |
| Reaching the Limit in Autonomous Racing: Optimal Control vs RL (dup) | 2023 | Science Robotics | [2310.10943](https://arxiv.org/abs/2310.10943) | papers/06_nav_driving/2023_racing_oc_vs_rl.pdf |
| TC-Driver: Trajectory Conditioned Driving for Robust Autonomous Racing (RL) **[BRIDGE]** | 2022 | Field Robotics'23 | [2205.09370](https://arxiv.org/abs/2205.09370) | papers/06_nav_driving/2022_tcdriver.pdf |
| Actor-Critic Model Predictive Control **[BRIDGE]** | 2023 | ICRA'24 | [2306.09852](https://arxiv.org/abs/2306.09852) | papers/06_nav_driving/2023_acmpc.pdf |
| Learning-Based On-Track System Identification for Scaled Autonomous Racing in Under a Minute **[BRIDGE]** | 2024 | RA-L'25 | [2411.17508](https://arxiv.org/abs/2411.17508) | papers/06_nav_driving/2024_learned_sysid_racing.pdf |
| DTC: Deep Tracking Control **[BRIDGE]** | 2023 | Science Robotics'24 | [2309.15462](https://arxiv.org/abs/2309.15462) | papers/06_nav_driving/2023_dtc.pdf |
| How to Train Your Neural Control Barrier Function **[BRIDGE]** | 2023 | ICRA'24 | [2310.15478](https://arxiv.org/abs/2310.15478) | papers/06_nav_driving/2023_neural_cbf.pdf |
| Waymax: Accelerated Data-Driven Simulator for Large-Scale AD Research | 2023 | NeurIPS D&B | [2310.08710](https://arxiv.org/abs/2310.08710) | papers/06_nav_driving/2023_waymax.pdf |
| GPUDrive: Multi-agent Driving Simulation at 1 Million FPS | 2024 | ICLR'25 | [2408.01584](https://arxiv.org/abs/2408.01584) | papers/06_nav_driving/2024_gpudrive.pdf |

### 07 — Data, sim & evaluation (29)

| Title | Year | Venue | arXiv | Local PDF |
|---|---|---|---|---|
| Open X-Embodiment: Robotic Learning Datasets and RT-X Models (dup) | 2023 | ICRA 2024 | [2310.08864](https://arxiv.org/abs/2310.08864) | papers/07_data_sim_eval/2023_open_x_embodiment.pdf |
| DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset | 2024 | RSS 2024 | [2403.12945](https://arxiv.org/abs/2403.12945) | papers/07_data_sim_eval/2024_droid.pdf |
| BridgeData V2 | 2023 | CoRL 2023 | [2308.12952](https://arxiv.org/abs/2308.12952) | — |
| AgiBot World Colosseo | 2025 | IROS 2025 | [2503.06669](https://arxiv.org/abs/2503.06669) | papers/07_data_sim_eval/2025_agibot_world.pdf |
| LeRobot: An Open-Source Library for End-to-End Robot Learning | 2026 | arXiv | [2602.22818](https://arxiv.org/abs/2602.22818) | papers/07_data_sim_eval/2026_lerobot.pdf |
| Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning | 2025 | arXiv | [2511.04831](https://arxiv.org/abs/2511.04831) | papers/07_data_sim_eval/2025_isaac_lab.pdf |
| Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments | 2023 | RA-L | [2301.04195](https://arxiv.org/abs/2301.04195) | papers/07_data_sim_eval/2023_orbit.pdf |
| MuJoCo Playground (dup) | 2025 | RSS 2025 | [2502.08844](https://arxiv.org/abs/2502.08844) | papers/07_data_sim_eval/2025_mujoco_playground.pdf |
| ManiSkill3 | 2024 | RSS 2025 | [2410.00425](https://arxiv.org/abs/2410.00425) | papers/07_data_sim_eval/2024_maniskill3.pdf |
| RoboCasa | 2024 | RSS 2024 | [2406.02523](https://arxiv.org/abs/2406.02523) | papers/07_data_sim_eval/2024_robocasa.pdf |
| LIBERO (dup) | 2023 | NeurIPS 2023 D&B | [2306.03310](https://arxiv.org/abs/2306.03310) | papers/07_data_sim_eval/2023_libero.pdf |
| CALVIN | 2022 | RA-L | [2112.03227](https://arxiv.org/abs/2112.03227) | papers/07_data_sim_eval/2022_calvin.pdf |
| BEHAVIOR-1K | 2024 | CoRL 2022 / arXiv 2024 | [2403.09227](https://arxiv.org/abs/2403.09227) | — |
| RoboTwin 2.0 | 2025 | arXiv | [2506.18088](https://arxiv.org/abs/2506.18088) | — |
| Evaluating Real-World Robot Manipulation Policies in Simulation (SimplerEnv) | 2024 | CoRL 2024 | [2405.05941](https://arxiv.org/abs/2405.05941) | papers/07_data_sim_eval/2024_simplerenv.pdf |
| Reconciling Reality through Simulation (RialTo) | 2024 | RSS 2024 | [2403.03949](https://arxiv.org/abs/2403.03949) | — |
| SplatSim (dup) | 2024 | CoRL WS / ICRA 2025 | [2409.10161](https://arxiv.org/abs/2409.10161) | — |
| MimicGen | 2023 | CoRL 2023 | [2310.17596](https://arxiv.org/abs/2310.17596) | papers/07_data_sim_eval/2023_mimicgen.pdf |
| DexMimicGen | 2024 | ICRA 2025 | [2410.24185](https://arxiv.org/abs/2410.24185) | papers/07_data_sim_eval/2024_dexmimicgen.pdf |
| Robot Learning as an Empirical Science: Best Practices for Policy Evaluation | 2024 | arXiv (Kress-Gazit et al.) | [2409.09491](https://arxiv.org/abs/2409.09491) | papers/07_data_sim_eval/2024_empirical_science_eval.pdf |
| Is Your Imitation Learning Policy Better than Mine? (STEP) | 2025 | arXiv | [2503.10966](https://arxiv.org/abs/2503.10966) | — |
| A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation | 2025 | arXiv (TRI) | [2507.05331](https://arxiv.org/abs/2507.05331) | — |
| RoboArena | 2025 | arXiv | [2506.18123](https://arxiv.org/abs/2506.18123) | papers/07_data_sim_eval/2025_roboarena.pdf |
| AutoEval | 2025 | arXiv | [2503.24278](https://arxiv.org/abs/2503.24278) | — |
| Data Scaling Laws in Imitation Learning for Robotic Manipulation (dup) | 2024 | ICLR 2025 | [2410.18647](https://arxiv.org/abs/2410.18647) | papers/07_data_sim_eval/2024_data_scaling_laws.pdf |
| HumanPlus (dup) | 2024 | CoRL 2024 | [2406.10454](https://arxiv.org/abs/2406.10454) | papers/07_data_sim_eval/2024_humanplus.pdf |
| Universal Manipulation Interface (UMI) (dup) | 2024 | RSS 2024 | [2402.10329](https://arxiv.org/abs/2402.10329) | — |
| DexCap (dup) | 2024 | RSS 2024 | [2403.07788](https://arxiv.org/abs/2403.07788) | — |
| EgoMimic | 2024 | ICRA 2025 | [2410.24221](https://arxiv.org/abs/2410.24221) | — |
