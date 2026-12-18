# 03 — Vision-Language-Action (VLA) Models & Robot Foundation Models (2023–2026)

All arXiv IDs below were checked against arxiv.org abstract pages (citation_title meta tag). PDFs are in `research/papers/03_vla/`.

## 1. Sub-areas

**A. VLM-backbone VLAs with discrete action tokens.** Start from a pretrained vision-language model (PaLI, Llama-2+SigLIP/DINOv2, Prismatic) and fine-tune it to output robot actions as text-like tokens (each action dimension binned into 256 bins). Web-scale semantic knowledge transfers to robot control (RT-2, OpenVLA, SpatialVLA, 3D-VLA, RoboFlamingo, Magma).

**B. Generalist policies with continuous / diffusion / flow-matching action heads.** Instead of token-by-token actions, a dedicated action "expert" (diffusion or flow matching) produces smooth, high-frequency action chunks conditioned on VLM features. This is now the dominant design (Octo, π0, π0.5, RDT-1B, CogACT, GR00T N1, DexVLA, HybridVLA, Gemini Robotics).

**C. Action tokenization / representation.** How to turn continuous trajectories into tokens a transformer can learn efficiently: naive binning, frequency-domain compression (FAST uses DCT + BPE), latent actions learned from video (UniVLA), action chunking. Good tokenization speeds training by up to 5x and enables autoregressive VLAs on dexterous, high-frequency tasks.

**D. Cross-embodiment data and training.** Pool data from many robots (arms, bimanual, mobile, quadrupeds, humanoids) so one model transfers across bodies. Open X-Embodiment (1M+ episodes, 22 robots) is the core dataset; HPT uses embodiment-specific "stems" with a shared trunk; CrossFormer handles heterogeneous observation/action spaces; latent-action methods (UniVLA) also use human video.

**E. Efficient fine-tuning and small VLAs.** Adapt big VLAs cheaply (LoRA, OpenVLA-OFT: parallel decoding + action chunking + continuous L1 regression, 25–50x faster inference, 97% LIBERO) or build small models from the start (SmolVLA 450M, TinyVLA, BitVLA 1-bit). This is the area most accessible on consumer GPUs.

**F. VLA + RL post-training.** Imitation-pretrained VLAs plateau; RL (PPO/GRPO with sparse success rewards in simulation, or offline/real-world RL with value functions) improves success and generalization. Examples: SimpleVLA-RL, VLA-RL, RL4VLA, iRe-VLA, ConRFT, RLinf-VLA, π*0.6 (RECAP).

**G. Embodied reasoning / hierarchical VLAs.** Models that reason (subtask prediction, chain-of-thought, spatial grounding) before acting, and co-train on web data for open-world generalization (π0.5, Gemini Robotics / 1.5, GR00T N1's System 2/System 1 split).

## 2. Resources and feasibility (RTX 4060 8 GB + ~$27 cloud)

| Sub-area | Pretraining | Fine-tuning | Inference | Feasible for you? |
|---|---|---|---|---|
| A (OpenVLA 7B) | 64 A100 x 14 days, OXE 970k eps | LoRA r=32: ~1x A100/H100 (~27 GB+, 8 GPUs in paper); 4-bit QLoRA possible on 24 GB | bf16 ~15 GB; 4-bit ~7 GB (fits 8 GB, slow ~3-5 Hz) | Pretrain: no. LoRA FT on LIBERO: cloud A100/H100 for a few hours (~$2-3/h) = feasible within $27 for 1–2 runs. Local 4060: 4-bit inference only. |
| B (π0 3.3B, Octo 93M, RDT 1.2B, GR00T 3B) | 100s–1000s GPU-days, 10k+ hours data | π0 LoRA FT ~22.5 GB (openpi); full FT >70 GB; Octo FT fits on 8–12 GB | π0 ~8 GB; Octo <2 GB | Octo FT locally: yes. π0/GR00T LoRA: cloud 24–48 GB GPU, few hours, feasible. |
| C tokenization | needs a VLA training loop | FAST tokenizer itself trains on CPU in minutes | — | Yes for tokenizer research with small policies. |
| D cross-embodiment | massive | HPT small trunks run on 1 GPU | — | Small-scale HPT/CrossFormer-style experiments on sim data: yes. |
| E small VLAs (SmolVLA 450M, TinyVLA, MiniVLA) | SmolVLA: community LeRobot data (~23k eps), trained on few GPUs | SmolVLA FT: ~8 GB feasible with small batch/bf16; ~1-4 h | runs on consumer GPU / even CPU | **Best fit**: LeRobot SmolVLA fine-tune on LIBERO/Meta-World locally on 4060. |
| F VLA + RL | — | SimpleVLA-RL: 8x A800 multi-node; RL with OpenVLA-OFT needs ≥4x 80 GB. ManiSkill/LIBERO GPU sim | — | Full VLA-RL: no. RL on SmolVLA/small policy with residual or LoRA heads in cheap sim: borderline-yes; small-scale only. |
| G reasoning VLAs | closed or huge (Gemini) | — | API / large GPU | No (except using public π0.5 checkpoints for evaluation in cloud). |

Data: LIBERO (130 tasks, sim, free), SimplerEnv (sim eval of real-robot policies), ManiSkill3, Open X-Embodiment, LeRobot hub datasets, DROID, BridgeData V2.

Concrete plan within budget: (1) local SmolVLA fine-tune on LIBERO via LeRobot (8 GB, bf16, batch 8–16, gradient accumulation); (2) one cloud run (~$10–15, A100/H100 for ~4-6 h) of OpenVLA-OFT or π0 LoRA on a LIBERO suite for a stronger baseline; (3) eval in sim locally.

## 3. Open problems / gaps a newcomer could attack

1. **RL post-training for small VLAs on a budget** — most VLA-RL work uses 7B models and 8+ GPUs; showing GRPO/PPO gains on SmolVLA-scale models in LIBERO/ManiSkill on one GPU is under-explored.
2. **Data efficiency of fine-tuning** — how few demos does a pretrained VLA need for a new task; which layers to adapt (LoRA rank/placement studies, adapter vs action-head-only).
3. **Action representation comparisons at small scale** — FAST vs binning vs flow vs latent actions in a controlled, reproducible sim benchmark.
4. **Robustness / generalization evaluation** — LIBERO is saturated (~97-99%); perturbation benchmarks (LIBERO-Plus/PRO-style camera, lighting, language paraphrase shifts) show large drops. Building or using harder evals is cheap and valuable.
5. **Inference efficiency** — quantization, token pruning, early exit, caching for real-time control on edge GPUs (an 8 GB card is the right testbed).
6. **Failure detection / uncertainty** — VLAs lack calibrated confidence; lightweight probes on VLA features for failure prediction.
7. **Catastrophic forgetting** of VLM knowledge during robot fine-tuning (co-training, knowledge insulation as in π0.5 KI).
8. **Sim-to-real for VLAs** and reward design for RL fine-tuning without hand-written success detectors (VLM-as-reward).

## 4. Papers

| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | Local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control | 2023 | CoRL 2023 | A | Co-fine-tune PaLI-X/PaLM-E 55B to emit actions as text tokens | TPU pods (Google) | No | [2307.15818](https://arxiv.org/abs/2307.15818) | 2023_rt2.pdf |
| 2 | Open X-Embodiment: Robotic Learning Datasets and RT-X Models | 2023 | ICRA 2024 | D | 1M+ episodes, 22 robots; RT-X shows positive cross-embodiment transfer | TPU | Data + models | [2310.08864](https://arxiv.org/abs/2310.08864) | 2023_open_x_embodiment.pdf |
| 3 | LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning | 2023 | NeurIPS 2023 D&B | Benchmark | 130-task sim benchmark; de-facto VLA fine-tuning eval | 1 GPU | Yes | [2306.03310](https://arxiv.org/abs/2306.03310) | 2023_libero.pdf |
| 4 | Vision-Language Foundation Models as Effective Robot Imitators (RoboFlamingo) | 2023 | ICLR 2024 | A | Adapt OpenFlamingo with a light policy head; cheap VLA | 8 A100 | Yes | [2311.01378](https://arxiv.org/abs/2311.01378) | 2023_roboflamingo.pdf |
| 5 | OpenVLA: An Open-Source Vision-Language-Action Model | 2024 | CoRL 2024 | A/E | 7B open VLA on OXE; LoRA FT; beats RT-2-X | 64 A100 x 14d; LoRA FT 1 GPU | Yes | [2406.09246](https://arxiv.org/abs/2406.09246) | 2024_openvla.pdf |
| 6 | Octo: An Open-Source Generalist Robot Policy | 2024 | RSS 2024 | B/D | 93M transformer + diffusion head, flexible obs/action, fine-tunes in hours | TPU v4-128 pretrain; FT on 1 GPU | Yes | [2405.12213](https://arxiv.org/abs/2405.12213) | 2024_octo.pdf |
| 7 | π0: A Vision-Language-Action Flow Model for General Robot Control | 2024 | RSS 2025 | B | PaliGemma + flow-matching action expert, 10k h cross-embodiment data | Large; LoRA FT ~22 GB | Yes (openpi) | [2410.24164](https://arxiv.org/abs/2410.24164) | 2024_pi0.pdf |
| 8 | π0.5: a Vision-Language-Action Model with Open-World Generalization | 2025 | CoRL 2025 | B/G | Co-training on web + multi-robot data; high-level subtask prediction; works in unseen homes | Large | Yes (openpi) | [2504.16054](https://arxiv.org/abs/2504.16054) | 2025_pi05.pdf |
| 9 | FAST: Efficient Action Tokenization for Vision-Language-Action Models | 2025 | RSS 2025 | C | DCT + BPE action tokenizer; autoregressive VLA matching diffusion, 5x faster training | Large; tokenizer CPU | Yes | [2501.09747](https://arxiv.org/abs/2501.09747) | 2025_fast.pdf |
| 10 | GR00T N1: An Open Foundation Model for Generalist Humanoid Robots | 2025 | arXiv (NVIDIA) | B/G | Dual-system (VLM + DiT flow) humanoid model, trained on real+sim+video "data pyramid" | ~50k H100 h | Yes | [2503.14734](https://arxiv.org/abs/2503.14734) | 2025_gr00t_n1.pdf |
| 11 | Gemini Robotics: Bringing AI into the Physical World | 2025 | arXiv (DeepMind) | G | Gemini 2.0-based VLA + embodied-reasoning model; dexterous, generalist | Huge | No | [2503.20020](https://arxiv.org/abs/2503.20020) | 2025_gemini_robotics.pdf |
| 12 | Gemini Robotics 1.5 | 2025 | arXiv (DeepMind) | G/D | Thinking VLA + motion transfer across embodiments | Huge | No | [2510.03342](https://arxiv.org/abs/2510.03342) | 2025_gemini_robotics_15.pdf |
| 13 | RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation | 2024 | ICLR 2025 | B/D | 1.2B diffusion transformer, unified action space for bimanual | 48 H100 x 1 mo | Yes | [2410.07864](https://arxiv.org/abs/2410.07864) | 2024_rdt1b.pdf |
| 14 | Scaling Proprioceptive-Visual Learning with Heterogeneous Pre-trained Transformers (HPT) | 2024 | NeurIPS 2024 | D | Per-embodiment stems/heads + shared trunk across 52 datasets | Moderate; small trunks on 1 GPU | Yes | [2409.20537](https://arxiv.org/abs/2409.20537) | 2024_hpt.pdf |
| 15 | CogACT: A Foundational VLA Model for Synergizing Cognition and Action | 2024 | arXiv | B | VLM cognition token conditions a diffusion action transformer | 16+ A100 | Yes | [2411.19650](https://arxiv.org/abs/2411.19650) | 2024_cogact.pdf |
| 16 | SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics | 2025 | arXiv (HF) | E | 450M VLA on community data, async inference, consumer-GPU trainable | Few GPUs; FT on 1 consumer GPU | Yes (LeRobot) | [2506.01844](https://arxiv.org/abs/2506.01844) | 2025_smolvla.pdf |
| 17 | Fine-Tuning VLA Models: Optimizing Speed and Success (OpenVLA-OFT) | 2025 | RSS 2025 | E | Parallel decoding + chunking + L1 regression: 97.1% LIBERO, 26x faster | 8 A100/H100 FT (LoRA) | Yes | [2502.19645](https://arxiv.org/abs/2502.19645) | 2025_openvla_oft.pdf |
| 18 | TinyVLA: Towards Fast, Data-Efficient VLA Models | 2024 | RA-L 2025 | E | Small VLM + diffusion head, no OXE pretraining needed | Modest | Yes | [2409.12514](https://arxiv.org/abs/2409.12514) | 2024_tinyvla.pdf |
| 19 | BitVLA: 1-bit VLA Models for Robotics Manipulation | 2025 | arXiv | E | Ternary-weight VLA; ~30% memory of OpenVLA-OFT 4-bit at similar LIBERO perf | Moderate; tiny inference | Yes | [2506.07530](https://arxiv.org/abs/2506.07530) | 2025_bitvla.pdf |
| 20 | SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning | 2025 | arXiv (ICLR 2026 sub.) | F | GRPO with binary success reward on OpenVLA-OFT; big gains with 1 demo/task | 8x A800 | Yes | [2509.09674](https://arxiv.org/abs/2509.09674) | 2025_simplevla_rl.pdf |
| 21 | VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable RL | 2025 | arXiv | F | Online PPO on OpenVLA with robotic process reward model | Multi-GPU | Yes | [2505.18719](https://arxiv.org/abs/2505.18719) | 2025_vla_rl.pdf |
| 22 | What Can RL Bring to VLA Generalization? An Empirical Study (RL4VLA) | 2025 | NeurIPS 2025 | F | PPO fine-tuning beats SFT on semantic/execution OOD generalization | Multi-GPU | Yes | [2505.19789](https://arxiv.org/abs/2505.19789) | 2025_rl4vla_generalization.pdf |
| 23 | Improving VLA Models with Online RL (iRe-VLA) | 2025 | ICRA 2025 | F | Alternate RL and SL phases to stabilize VLA RL | Multi-GPU | No | [2501.16664](https://arxiv.org/abs/2501.16664) | 2025_ire_vla.pdf |
| 24 | ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy | 2025 | RSS 2025 | F | Offline + online real-world RL with consistency policy, human interventions | 1-few GPUs + real robot | Yes | [2502.05450](https://arxiv.org/abs/2502.05450) | 2025_conrft.pdf |
| 25 | RLinf-VLA: A Unified and Efficient Framework for VLA+RL Training | 2025 | arXiv | F | Scalable infra for PPO/GRPO on VLAs in ManiSkill/LIBERO | Multi-GPU | Yes | [2510.06710](https://arxiv.org/abs/2510.06710) | 2025_rlinf_vla.pdf |
| 26 | π*0.6: a VLA That Learns From Experience (RECAP) | 2025 | arXiv (PI) | F | Advantage-conditioned offline RL from autonomous rollouts + corrections | Large | No | [2511.14759](https://arxiv.org/abs/2511.14759) | 2025_pi06_recap.pdf |
| 27 | SpatialVLA: Exploring Spatial Representations for VLA Models | 2025 | RSS 2025 | A/C | Ego3D position encoding + adaptive spatial action grids | Large pretrain; FT 1 GPU | Yes | [2501.15830](https://arxiv.org/abs/2501.15830) | 2025_spatialvla.pdf |
| 28 | Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aircraft (CrossFormer) | 2024 | CoRL 2024 | D | Single transformer over 900k trajectories / 20 embodiments | TPU | Yes | [2408.11812](https://arxiv.org/abs/2408.11812) | 2024_crossformer.pdf |
| 29 | 3D-VLA: A 3D Vision-Language-Action Generative World Model | 2024 | ICML 2024 | A/G | 3D-LLM with generative goal imagination | Large | Yes | [2403.09631](https://arxiv.org/abs/2403.09631) | 2024_3d_vla.pdf |
| 30 | GR-2: A Generative Video-Language-Action Model with Web-Scale Knowledge | 2024 | arXiv (ByteDance) | B/G | Video-generation pretraining (38M clips) then action fine-tune | Large | No | [2410.06158](https://arxiv.org/abs/2410.06158) | 2024_gr2.pdf |
| 31 | Magma: A Foundation Model for Multimodal AI Agents | 2025 | CVPR 2025 | A/G | Set-of-Mark / Trace-of-Mark pretraining for UI + robot agents | Large | Yes | [2502.13130](https://arxiv.org/abs/2502.13130) | 2025_magma.pdf |
| 32 | DexVLA: VLA with Plug-In Diffusion Expert | 2025 | CoRL 2025 | B | 1B diffusion expert + embodiment curriculum | Moderate-large | Yes | [2502.05855](https://arxiv.org/abs/2502.05855) | 2025_dexvla.pdf |
| 33 | HybridVLA: Collaborative Diffusion and Autoregression in a Unified VLA | 2025 | arXiv | B/C | One LLM does both diffusion and AR action generation | Large | Yes | [2503.10631](https://arxiv.org/abs/2503.10631) | 2025_hybridvla.pdf |
| 34 | UniVLA: Learning to Act Anywhere with Task-centric Latent Actions | 2025 | RSS 2025 | C/D | Latent actions from videos (incl. human) enable cross-embodiment pretraining at ~1/20 compute | Moderate | Yes | [2505.06111](https://arxiv.org/abs/2505.06111) | 2025_univla.pdf |
