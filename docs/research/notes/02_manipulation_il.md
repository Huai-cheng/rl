# 02 — Manipulation via Imitation Learning & Generative Policies (2023–2026)

All papers verified on arXiv (titles checked against arxiv.org/abs). PDFs in `research/papers/02_manipulation_il/`.

## Sub-areas

**A. Generative action policies (diffusion / flow / consistency).** Instead of regressing one action, the policy learns a distribution over short action sequences ("chunks") by denoising noise into actions (Diffusion Policy) or following a learned velocity field (flow matching). This handles multimodal demos (two valid ways to grasp). Follow-ups distill to 1–few steps (Consistency Policy, FlowPolicy) for fast inference, or add test-time sampling tricks (BID).

**B. Action chunking transformers & tokenized policies.** ACT predicts chunks of future actions with a CVAE-transformer, reducing compounding error; VQ-BeT and BAKU discretize/compress actions or share a backbone across tasks. Simple, fast to train, strong baseline on low-cost hardware.

**C. 3D / equivariant policies.** Condition the policy on point clouds or 3D feature fields instead of RGB (DP3, iDP3, 3D Diffuser Actor), or build in rotational symmetry (EquiDiff). Big gains in sample efficiency (10–40 demos) and viewpoint generalization.

**D. Bimanual & dexterous hands.** ALOHA-family systems and RDT-1B tackle two-arm coordination; DexCap, AnyTeleop, HATO, Open-TeleVision target multi-fingered hands, often with tactile sensing and human-hand retargeting.

**E. Low-cost teleop & data collection / data scaling.** Cheap hardware (GELLO, ALOHA, UMI handheld gripper, VR headsets) to collect demonstrations at scale; studies of how data diversity scales generalization (Data Scaling Laws), and synthetic demo generation (DemoGen).

**F. RL fine-tuning of BC policies / residual RL.** Start from an imitation policy, then improve with RL: fine-tune the diffusion chain as an MDP (DPPO), learn a small residual correction (ResiP, Policy Decorator), steer the latent noise (DSRL), or do real-world human-in-the-loop RL (HIL-SERL, ConRFT).

## Typical resources

| Sub-area | GPU | Data | Real robot? | Feasible on RTX 4060 8GB + ~$27 cloud? |
|---|---|---|---|---|
| A Generative policies | 1x 24GB typical; small UNet DP trains on 8GB with batch reduction | 50–200 demos/task; sim benchmarks (Robomimic, PushT, MetaWorld) free | No (sim fine) | **Yes** — PushT/Robomimic DP, consistency/flow variants in hours |
| B ACT / tokenized | 8–12GB | ~50 demos; ALOHA sim tasks provided | No (sim) | **Yes** — ACT trains in <1 day on 8GB |
| C 3D policies | 8–24GB; DP3 is lightweight | 10–40 demos; MetaWorld/Adroit/DexArt | No | **Yes** for DP3 (point-cloud MLP encoder is tiny); 3D Diffuser Actor needs ~24GB+ (cloud) |
| D Bimanual/dexterous | 24–80GB for RDT-1B; small for ACT | Hundreds of demos, hand mocap/VR | Usually yes (sim: ALOHA sim, DexArt, BiGym) | Partial — sim-only small models yes; foundation models (RDT-1B) only inference/LoRA on cloud |
| E Teleop/data | Minor compute | Hardware $100–$30k | Yes | Mostly no (hardware); DemoGen-style synthetic augmentation in sim is feasible |
| F RL fine-tune / residual | 8–24GB, many env steps (GPU-parallel sim helps) | Pretrained BC policy + sim env | Sim OK (HIL-SERL/ConRFT are real-robot) | **Yes** — residual RL/DSRL on Robomimic/ManiSkill is cheap; best newcomer niche |

## Open problems / gaps for a newcomer
1. **Sample-efficient RL fine-tuning of chunked/diffusion policies** — which is best (residual vs. latent-noise steering vs. full DPPO) under a fixed sim budget? Few head-to-head comparisons.
2. **Fast inference**: 1-step flow/consistency policies still lose accuracy on precise tasks; distillation without quality loss.
3. **Failure detection & recovery** for BC policies (OOD detection, when to ask for help) — cheap to study in sim.
4. **Data quality vs. quantity**: which demos help/hurt (demo curation, weighting); synthetic demo augmentation (DemoGen-like) for 2D-image policies.
5. **Closed-loop reactivity vs. chunking** trade-off (temporal ensembling, BID) — under-explored in contact-rich tasks.
6. **Cross-embodiment transfer for small models**, and benchmarking robustness (lighting, distractors) of DP vs. DP3 under equal data.
7. **Tactile + vision fusion** for dexterous IL with cheap sensors.

## Papers

| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Diffusion Policy: Visuomotor Policy Learning via Action Diffusion | 2023 | RSS 2023 / IJRR | A | Denoise action chunks conditioned on images; handles multimodality | 1 GPU (~24GB) | Yes | [2303.04137](https://arxiv.org/abs/2303.04137) | 2023_diffusion_policy.pdf |
| 2 | Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT/ALOHA) | 2023 | RSS 2023 | B,D,E | $20k bimanual teleop rig + Action Chunking Transformer | 1 GPU, 8–12GB | Yes | [2304.13705](https://arxiv.org/abs/2304.13705) | 2023_act_aloha.pdf |
| 3 | Mobile ALOHA | 2024 | CoRL 2024 | D,E | Whole-body mobile bimanual teleop; co-training with static data | 1 GPU | Yes | [2401.02117](https://arxiv.org/abs/2401.02117) | 2024_mobile_aloha.pdf |
| 4 | ALOHA Unleashed: A Simple Recipe for Robot Dexterity | 2024 | CoRL 2024 | D,A | Large-scale data + diffusion transformer for shoelace tying etc. | Multi-TPU/GPU | No | [2410.13126](https://arxiv.org/abs/2410.13126) | 2024_aloha_unleashed.pdf |
| 5 | 3D Diffusion Policy (DP3) | 2024 | RSS 2024 | C | Compact point-cloud encoder + diffusion; 10 demos suffice | 1 consumer GPU | Yes | [2403.03954](https://arxiv.org/abs/2403.03954) | 2024_dp3.pdf |
| 6 | Universal Manipulation Interface (UMI) | 2024 | RSS 2024 | E | Handheld GoPro gripper collects in-the-wild demos transferable to robots | 1–8 GPUs | Yes | [2402.10329](https://arxiv.org/abs/2402.10329) | 2024_umi.pdf |
| 7 | 3D Diffuser Actor | 2024 | CoRL 2024 | C | Diffusion over 3D scene tokens; SOTA RLBench/CALVIN | Multi-GPU (A100) | Yes | [2402.10885](https://arxiv.org/abs/2402.10885) | 2024_3d_diffuser_actor.pdf |
| 8 | Consistency Policy | 2024 | RSS 2024 | A | Distill DP to 1–3 step sampler for fast inference | 1 GPU | Yes | [2405.07503](https://arxiv.org/abs/2405.07503) | 2024_consistency_policy.pdf |
| 9 | Bidirectional Decoding (BID) | 2024 | ICLR 2025 | A,B | Test-time sampling picks coherent chunks; fixes chunking reactivity | Inference-only | Yes | [2408.17355](https://arxiv.org/abs/2408.17355) | 2024_bid.pdf |
| 10 | Diffusion Policy Policy Optimization (DPPO) | 2024 | ICLR 2025 | F | PPO through the denoising chain to fine-tune DP | 1 GPU + parallel sim | Yes | [2409.00588](https://arxiv.org/abs/2409.00588) | 2024_dppo.pdf |
| 11 | Policy Decorator | 2024 | ICLR 2025 | F | Model-agnostic residual RL with controlled exploration atop large policies | 1 GPU | Yes | [2412.13630](https://arxiv.org/abs/2412.13630) | 2024_policy_decorator.pdf |
| 12 | From Imitation to Refinement — Residual RL for Precise Assembly (ResiP) | 2024 | ICRA 2025 | F | Per-step residual PPO on top of chunked BC for assembly | 1 GPU + IsaacGym | Yes | [2407.16677](https://arxiv.org/abs/2407.16677) | 2024_resip.pdf |
| 13 | HIL-SERL: Precise and Dexterous Manipulation via Human-in-the-Loop RL | 2024 | Science Robotics 2025 | F | Real-world RL with demos + human corrections, near-100% success in 1–2.5h | 1 GPU + real robot | Yes | [2410.21845](https://arxiv.org/abs/2410.21845) | 2024_hil_serl.pdf |
| 14 | DexCap | 2024 | RSS 2024 | D,E | Portable mocap glove system for dexterous hand data | 1 GPU + hardware | Yes | [2403.07788](https://arxiv.org/abs/2403.07788) | 2024_dexcap.pdf |
| 15 | Open-TeleVision | 2024 | CoRL 2024 | D,E | VR headset immersive stereo teleop for humanoid hands | Light + hardware | Yes | [2407.01512](https://arxiv.org/abs/2407.01512) | 2024_open_television.pdf |
| 16 | GELLO | 2023 | IROS 2024 | E | <$300 3D-printed kinematic replica teleop | None | Yes | [2309.13037](https://arxiv.org/abs/2309.13037) | 2023_gello.pdf |
| 17 | BAKU | 2024 | NeurIPS 2024 | B | Efficient multi-task transformer policy with action chunking | 1 GPU | Yes | [2406.07539](https://arxiv.org/abs/2406.07539) | 2024_baku.pdf |
| 18 | VQ-BeT: Behavior Generation with Latent Actions | 2024 | ICML 2024 | B | Residual-VQ action tokens + GPT for multimodal behavior | 1 GPU | Yes | [2403.03181](https://arxiv.org/abs/2403.03181) | 2024_vq_bet.pdf |
| 19 | Data Scaling Laws in Imitation Learning for Robotic Manipulation | 2024 | ICLR 2025 | E | Environment/object diversity drives power-law generalization (UMI data) | Multi-GPU | Yes | [2410.18647](https://arxiv.org/abs/2410.18647) | 2024_data_scaling_laws.pdf |
| 20 | Generalizable Humanoid Manipulation with 3D Diffusion Policies (iDP3) | 2024 | IROS 2025 | C,D | Egocentric-3D DP3 for humanoids without camera calibration | 1 GPU | Yes | [2410.10803](https://arxiv.org/abs/2410.10803) | 2024_idp3.pdf |
| 21 | Learning Visuotactile Skills with Two Multifingered Hands (HATO) | 2024 | ICRA 2025 | D | Bimanual hands with touch, low-cost VR teleop | 1 GPU + hardware | Yes | [2404.16823](https://arxiv.org/abs/2404.16823) | 2024_hato.pdf |
| 22 | RDT-1B: Diffusion Foundation Model for Bimanual Manipulation | 2024 | ICLR 2025 | D,A | 1.2B diffusion transformer pretrained on 46 datasets | 48 H100 pretrain; fine-tune ~1×A100 | Yes | [2410.07864](https://arxiv.org/abs/2410.07864) | 2024_rdt1b.pdf |
| 23 | AnyTeleop | 2023 | RSS 2023 | D,E | Camera-only vision-based hand-arm teleop for any robot | Light | Yes | [2307.04577](https://arxiv.org/abs/2307.04577) | 2023_anyteleop.pdf |
| 24 | Equivariant Diffusion Policy | 2024 | CoRL 2024 | C,A | SO(2)-equivariant denoiser; far better sample efficiency | 1 GPU | Yes | [2407.01812](https://arxiv.org/abs/2407.01812) | 2024_equidiff.pdf |
| 25 | FlowPolicy: Consistency Flow Matching for 3D Policies | 2024 | AAAI 2025 | A,C | One-step flow-matching policy on point clouds | 1 consumer GPU | Yes | [2412.04987](https://arxiv.org/abs/2412.04987) | 2024_flowpolicy.pdf |
| 26 | DemoGen: Synthetic Demonstration Generation | 2025 | RSS 2025 | E,C | Generate spatially-augmented demos from one human demo via 3D editing | CPU/1 GPU | Yes | [2502.16932](https://arxiv.org/abs/2502.16932) | 2025_demogen.pdf |
| 27 | Steering Your Diffusion Policy with Latent Space RL (DSRL) | 2025 | CoRL 2025 | F | RL picks the input noise of a frozen DP; very sample-efficient | 1 GPU | Yes | [2506.15799](https://arxiv.org/abs/2506.15799) | 2025_dsrl.pdf |
| 28 | ConRFT: Reinforced Fine-tuning for VLA via Consistency Policy | 2025 | RSS 2025 | F | Offline+online consistency-policy RL fine-tune of VLAs on real robot | 1 GPU + real robot | Yes | [2502.05450](https://arxiv.org/abs/2502.05450) | 2025_conrft.pdf |
