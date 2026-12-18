# Slice 04 — VLMs/LLMs for Robotics & Embodied Agents

All arXiv IDs below were verified against arxiv.org abstract pages (2026-12-06). Older (2022) foundational papers are included because nearly all 2024–2026 work builds on them.

## Sub-areas

**A. LLM task planning & code-as-policy.** A frozen LLM decomposes a language instruction into a sequence of skills (SayCan, ProgPrompt, Inner Monologue) or writes Python that calls perception/control APIs (Code as Policies). The LLM provides commonsense; grounding comes from affordance/value functions or environment feedback. Recent work (ViLA, AutoRT) swaps in VLMs so the planner sees the scene.

**B. Zero-shot manipulation via VLM spatial constraints / visual prompting.** Instead of training a policy, a VLM produces intermediate spatial structure — 3D value maps (VoxPoser), keypoint constraints (ReKep), part-level constraints (CoPa), marked points (MOKA, PIVOT) — which a classical motion planner/optimizer turns into motion. Training-free, but brittle to perception errors and limited to quasi-static tasks.

**C. Embodied/spatial-reasoning VLMs & affordance prediction.** Fine-tune VLMs on synthetic or robot data so they answer metric spatial questions, point to free space/affordances, or refer to objects (SpatialVLM, SpatialRGPT, RoboPoint, RoboRefer, RoboBrain, Cosmos-Reason1, Gemini Robotics(-ER), Magma). These act as the "brain" in a hierarchical system.

**D. Embodied chain-of-thought / reasoning inside policies.** Make a VLA reason (plan, subtask, bounding boxes, gripper positions) before outputting actions (ECoT; Gemini Robotics 1.5 "thinking"). Improves generalization and interpretability at extra inference cost.

**E. VLM/LLM as reward generator.** LLMs write reward code that is iteratively refined with RL training feedback (Eureka, Text2Reward, DrEureka for sim-to-real), or VLMs give preference/progress feedback from images (RL-VLM-F, GVL in-context value estimation).

**F. Open-vocabulary 3D perception & scene graphs.** Fuse CLIP/SAM/LLaVA features into 3D maps or object-level graphs queryable by language (ConceptGraphs, OpenGraph), enabling open-vocabulary navigation and mobile pick-and-place (OK-Robot).

**G. Failure detection, explanation & evaluation.** Use VLMs to detect/explain execution failures and propose corrections (REFLECT, AHA), plus embodied VQA benchmarks (RoboVQA).

## Resources & feasibility (RTX 4060 8GB + ~$27 cloud)

| Sub-area | Typical resources | Feasible? |
|---|---|---|
| A. LLM planning / code-as-policy | API calls (GPT-4o/Claude/Gemini), sim (PyBullet/ManiSkill/RLBench) | **Yes** — dollars of API per eval suite; or local 7–8B 4-bit LLM |
| B. VLM spatial constraints | API VLM + SAM/DINO/Grounding models locally (~4–6GB) + sim | **Yes**, mostly inference; watch per-step API cost |
| C. Training spatial VLMs | Original work: many A100s, millions of synthetic QA | **Partial** — LoRA/QLoRA on 2–3B VLM (Qwen2.5-VL-3B, PaliGemma) with a small dataset fits 8GB; full-scale no |
| D. Embodied CoT VLAs | ECoT fine-tunes 7B OpenVLA on 8+ GPUs | **Mostly no** for training; eval/analysis of released checkpoints with 4-bit is borderline |
| E. Reward generation | Eureka: LLM API + GPU-parallel sim (IsaacGym) | **Yes** with small tasks (ManiSkill3/MuJoCo-MJX); budget ~$5–15 API |
| F. 3D scene graphs | RGB-D datasets (Replica/ScanNet), SAM+CLIP, ~8–16GB | **Yes** with MobileSAM/smaller CLIP, offline on recorded data |
| G. Failure detection | VLM API or fine-tuned VLM; failure datasets from sim | **Yes** (API or LoRA on small VLM) |

## Open problems / newcomer angles (leveraging LLM-agent experience)
1. **Closed-loop agentic robot control**: LLM agents with tool-use, memory and retries over robot skill APIs in sim — systematic study of agent design (reflection, verification tools) vs. success; few rigorous benchmarks.
2. **Cheap verifiers / failure detectors**: small local VLMs as success detectors and reward models; quantify their calibration vs. GPT-class models (AHA, GVL show promise but are expensive).
3. **Reward-code generation beyond locomotion**: Eureka-style loops for contact-rich manipulation, with cost-aware search (fewer LLM calls, cheaper sims).
4. **Spatial reasoning gaps**: VLMs still fail at metric depth, multi-view consistency, and dynamics; small targeted benchmarks + LoRA fixes are publishable.
5. **Latency/robustness of training-free pipelines** (VoxPoser/ReKep): error propagation from perception, replanning strategies, dynamic scenes.
6. **Evaluation**: reproducible sim benchmarks for LLM-planners (contamination, prompt sensitivity), and safety constraints on LLM-generated code.

## Papers

| # | Title | Year | Venue | Sub-area | One-line idea | Compute | Code? | arXiv | Local file |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Do As I Can, Not As I Say (SayCan) | 2022 | CoRL | A | LLM skill scores × learned affordance values select next skill | Large LLM + RL value fns | Partial (sim) | [2204.01691](https://arxiv.org/abs/2204.01691) | 2022_saycan.pdf |
| 2 | Code as Policies | 2022 | ICRA 2023 | A | LLM writes Python robot programs calling perception/control APIs | API only | Yes | [2209.07753](https://arxiv.org/abs/2209.07753) | 2022_code_as_policies.pdf |
| 3 | Inner Monologue | 2022 | CoRL | A | Closed-loop LLM planning with success/scene feedback as text | API/LLM | No | [2207.05608](https://arxiv.org/abs/2207.05608) | 2022_inner_monologue.pdf |
| 4 | ProgPrompt | 2022 | ICRA 2023 | A | Pythonic program prompts for situated plans | API | Yes | [2209.11302](https://arxiv.org/abs/2209.11302) | 2022_progprompt.pdf |
| 5 | Look Before You Leap (ViLA) | 2023 | arXiv | A | GPT-4V as closed-loop visual planner | API | No | [2311.17842](https://arxiv.org/abs/2311.17842) | 2023_vila_planning.pdf |
| 6 | AutoRT | 2024 | ICML | A | VLM+LLM orchestrate a fleet of robots for data collection with constitutions | Large fleet | No | [2401.12963](https://arxiv.org/abs/2401.12963) | 2024_autort.pdf |
| 7 | VoxPoser | 2023 | CoRL | B | LLM code composes 3D affordance/avoidance value maps for MPC | API + local perception | Yes | [2307.05973](https://arxiv.org/abs/2307.05973) | 2023_voxposer.pdf |
| 8 | ReKep | 2024 | CoRL | B | VLM emits relational keypoint constraints solved by optimization | API + 1 GPU | Yes | [2409.01652](https://arxiv.org/abs/2409.01652) | 2024_rekep.pdf |
| 9 | MOKA | 2024 | RSS | B | Mark-based visual prompting turns VLM answers into keypoints/waypoints | API | Yes | [2403.03174](https://arxiv.org/abs/2403.03174) | 2024_moka.pdf |
| 10 | CoPa | 2024 | IROS | B | Part-level grasp & spatial constraints from foundation models | API + 1 GPU | Yes | [2403.08248](https://arxiv.org/abs/2403.08248) | 2024_copa.pdf |
| 11 | PIVOT | 2024 | ICML | B | Iterative visual prompting: VLM selects among sampled annotated actions | API | Demo | [2402.07872](https://arxiv.org/abs/2402.07872) | 2024_pivot.pdf |
| 12 | SpatialVLM | 2024 | CVPR | C | Internet-scale synthetic metric spatial VQA to train VLMs | Large (TPU) | Data pipeline (community) | [2401.12168](https://arxiv.org/abs/2401.12168) | 2024_spatialvlm.pdf |
| 13 | SpatialRGPT | 2024 | NeurIPS | C | Region-level + depth-aware spatial reasoning VLM | 8×A100 | Yes | [2406.01584](https://arxiv.org/abs/2406.01584) | 2024_spatialrgpt.pdf |
| 14 | RoboPoint | 2024 | CoRL | C | VLM predicts affordance points from synthetic instruction data | 7B finetune multi-GPU | Yes | [2406.10721](https://arxiv.org/abs/2406.10721) | 2024_robopoint.pdf |
| 15 | RoboRefer | 2025 | NeurIPS | C | Spatial referring with reasoning, SFT+RFT on large RefSpatial dataset | Multi-GPU | Yes | [2506.04308](https://arxiv.org/abs/2506.04308) | 2025_roborefer.pdf |
| 16 | RoboBrain | 2025 | CVPR | C | Unified VLM for planning, affordance and trajectory prediction | Multi-GPU | Yes | [2502.21257](https://arxiv.org/abs/2502.21257) | 2025_robobrain.pdf |
| 17 | Cosmos-Reason1 | 2025 | arXiv (NVIDIA) | C | Physical-commonsense/embodied reasoning VLM via SFT+RL | Large cluster | Yes (weights) | [2503.15558](https://arxiv.org/abs/2503.15558) | 2025_cosmos_reason1.pdf |
| 18 | Gemini Robotics | 2025 | arXiv (DeepMind) | C/D | Gemini-based VLA + Gemini Robotics-ER embodied reasoning model | Industrial | API (ER) | [2503.20020](https://arxiv.org/abs/2503.20020) | 2025_gemini_robotics.pdf |
| 19 | Gemini Robotics 1.5 | 2025 | arXiv (DeepMind) | C/D | Thinking VLA + ER 1.5 agent, motion transfer across embodiments | Industrial | API (ER 1.5) | [2510.03342](https://arxiv.org/abs/2510.03342) | 2025_gemini_robotics_1_5.pdf |
| 20 | Magma | 2025 | CVPR | C | Foundation model for digital + physical agents (Set-of-Mark/Trace-of-Mark) | Large | Yes | [2502.13130](https://arxiv.org/abs/2502.13130) | 2025_magma.pdf |
| 21 | Embodied Chain-of-Thought (ECoT) | 2024 | CoRL | D | VLA reasons about plan/subtask/boxes before actions | 7B finetune multi-GPU | Yes | [2407.08693](https://arxiv.org/abs/2407.08693) | 2024_embodied_cot.pdf |
| 22 | Eureka | 2023 | ICLR 2024 | E | GPT-4 evolves reward code using RL training statistics | API + IsaacGym GPU | Yes | [2310.12931](https://arxiv.org/abs/2310.12931) | 2023_eureka.pdf |
| 23 | Text2Reward | 2023 | ICLR 2024 | E | LLM writes dense shaped reward code from env abstraction | API + sim | Yes | [2309.11489](https://arxiv.org/abs/2309.11489) | 2023_text2reward.pdf |
| 24 | DrEureka | 2024 | RSS | E | LLM designs rewards and domain randomization for sim-to-real | API + IsaacGym | Yes | [2406.01967](https://arxiv.org/abs/2406.01967) | 2024_dreureka.pdf |
| 25 | RL-VLM-F | 2024 | ICML | E | VLM pairwise image preferences train reward model | API + sim | Yes | [2402.03681](https://arxiv.org/abs/2402.03681) | 2024_rl_vlm_f.pdf |
| 26 | Vision Language Models are In-Context Value Learners (GVL) | 2024 | ICLR 2025 | E/G | VLM predicts task progress over shuffled frames as universal value fn | API | Partial | [2411.04549](https://arxiv.org/abs/2411.04549) | 2024_gvl.pdf |
| 27 | ConceptGraphs | 2023 | ICRA 2024 | F | Open-vocab object-level 3D scene graphs with LLM planning | 1 GPU | Yes | [2309.16650](https://arxiv.org/abs/2309.16650) | 2023_conceptgraphs.pdf |
| 28 | OpenGraph | 2024 | IROS | F | Open-vocab hierarchical 3D graph for large outdoor scenes | 1 GPU | Yes | [2403.09412](https://arxiv.org/abs/2403.09412) | 2024_opengraph.pdf |
| 29 | OK-Robot | 2024 | CoRL | F | Systems study combining open-knowledge models for mobile pick-and-drop | 1 GPU + robot | Yes | [2401.12202](https://arxiv.org/abs/2401.12202) | 2024_ok_robot.pdf |
| 30 | REFLECT | 2023 | CoRL | G | LLM summarizes multisensory experience to explain & correct failures | API | Yes | [2306.15724](https://arxiv.org/abs/2306.15724) | 2023_reflect.pdf |
| 31 | AHA | 2024 | ICLR 2025 | G | VLM fine-tuned on procedurally generated failures for detection/reasoning | Multi-GPU finetune | Yes | [2410.00371](https://arxiv.org/abs/2410.00371) | 2024_aha.pdf |
| 32 | RoboVQA | 2023 | ICRA 2024 | G | Large multimodal long-horizon robot VQA dataset & model | Large | Dataset | [2311.00899](https://arxiv.org/abs/2311.00899) | 2023_robovqa.pdf |

Note: "Code?" and venue fields are from recall of project pages; double-check before citing. "Compute" describes the original paper's training/eval needs.
