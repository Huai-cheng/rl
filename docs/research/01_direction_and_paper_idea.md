# Next project direction and paper idea (humanoid RL, simulation only)

**Date:** 2026-12-18. **Status:** planning. Nothing here has been run or checked against the literature.

Labels: **Stated** = you told me. **Judgment** = my scoring or opinion. **Guess** = untested estimate. **Check** = must be verified before relying on it.

## Contents
0. [Overview](#0-overview)
1. [Constraints](#1-constraints)
2. [Main directions in RL](#2-main-directions-in-rl)
3. [Scoring dimensions](#3-scoring-dimensions)
4. [Ranking](#4-ranking)
5. [The idea: what does a humanoid policy need to remember](#5-the-idea)
6. [Experiment design](#6-experiment-design)
7. [Metrics and statistics](#7-metrics-and-statistics)
8. [Compute plan](#8-compute-plan)
9. [Timeline](#9-timeline)
10. [Risks](#10-risks)
11. [What we can and cannot claim](#11-what-we-can-and-cannot-claim)
12. [Alternatives kept in reserve](#12-alternatives-kept-in-reserve)
13. [Next steps and open decisions](#13-next-steps-and-open-decisions)

---

## 0. Overview

**One sentence.** Train a humanoid in MuJoCo Playground with PPO and measure, under controlled stressors (delay, noise, pushes, payload, friction, terrain), which kind of policy memory or state estimation it needs: none, stacked frames, GRU, transformer history, an auxiliary estimator head, or a privileged oracle.

**Why this direction.** It scored highest in section 4 for your situation: simulation only, paper first, full-time for 3+ months, strong ML background (transformers), about 136 USD of cloud GPU, interest in humanoids.

**Core deliverable.** A reproducible robustness scorecard and a map of "which memory design helps against which stressor, at what compute cost", with 3 to 5 seeds per variant.

**Role of the scorecard.** Direction O (evaluation and benchmarking) is the method of the paper. Direction F (robustness and partial observability) is the research question.

**Stretch.** Direction N (perceptive stairs or boxes) as a demo, only if the main study finishes early.

**Biggest uncertainties.** Prior art (history encoders are known in locomotion; the gap is a systematic, compute-matched humanoid comparison, which is unchecked) and humanoid training cost (unmeasured).

---

## 1. Constraints

| Item | Value | Source |
|---|---|---|
| Time | Full-time, 3+ months | Stated |
| Outcome | Paper first (workshop or arXiv, for lab applications) | Stated |
| Advisor | None; the user acts as their own advisor (updated 2026-12-18; an earlier answer said yes) | Stated |
| Hardware robot | None; simulation only | Stated |
| Cloud budget | 500 AED, about 136 USD at 3.67 AED per USD | Stated; conversion is mine |
| Local GPU | 8 GB | Earlier sessions |
| Interest | Humanoids first, quadrupeds second, not LLMs | Stated |
| Background | Strong ML (transformers for ranking); RL just learned; PID, MPC, EKF weakest | Stated |
| Control basics | Learn only if essential | Stated |

---

## 2. Main directions in RL

| # | Direction | What it studies |
|---|---|---|
| A | On-policy policy optimization | PPO-family algorithms, stability, variance, GAE |
| B | Off-policy and value-based | DQN, SAC, TD3, fast parallel off-policy, replay |
| C | Model-based RL and world models | Learn dynamics, plan or imagine (Dreamer, TD-MPC2) |
| D | Offline RL | Learn from fixed datasets |
| E | Imitation and demonstration learning | Behavior cloning, DAgger, inverse RL, motion tracking |
| F | Robustness, partial observability, state estimation | Randomization, delay, memory, learned estimators |
| G | Safe and constrained RL | Hard limits as constraints, not penalties |
| H | Hierarchical and skill-based RL | Options, skill libraries |
| I | Multi-agent RL | Cooperation, competition, self-play |
| J | Exploration and intrinsic motivation | Curiosity, sparse rewards |
| K | Generalist and foundation policies | Multitask, language-conditioned, behavior foundation models |
| M | Reward design and preference learning | Learn or specify rewards |
| N | Perception and sequence models | Visual RL, depth, transformers as policies |
| O | Evaluation, benchmarking, reproducibility | Seeds, metrics, statistics |
| P | RL theory | Convergence, sample complexity |

RL for language models (earlier "L") was removed because you are not interested in it.

---

## 3. Scoring dimensions

Score 1 to 5 per dimension; total = sum of weight x score / 5, out of 100. **Judgment**.

| Dimension | Weight | Question |
|---|---|---|
| Open gap | 20 | Is there room for a result not already published? |
| Clear evaluation | 15 | Testable claim, ablation-friendly? |
| Compute fit | 15 | Fits 8 GB plus the cloud budget? |
| Humanoid fit | 15 | Matches your interest (humanoids, then quadrupeds)? |
| Low scoop risk | 10 | Few big groups racing on exactly this? |
| Your edge | 10 | Does your ML and transformer background help? |
| CV and demo | 10 | Impressive to industry and labs? |
| Credible in sim only | 5 | Can claims stand without hardware? |

---

## 4. Ranking

| Rank | Direction | Gap | Eval | Compute | Humanoid | Scoop | Edge | CV | Sim | **Score** |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | F Robustness, partial observability, estimation | 4 | 4 | 4 | 5 | 4 | 4 | 4 | 3 | **82** |
| 2 | O Evaluation and benchmarking | 3 | 5 | 5 | 4 | 3 | 3 | 3 | 5 | **77** |
| 3 | N Perception and sequence models | 3 | 3 | 3 | 5 | 2 | 5 | 5 | 3 | **72** |
| 4 | B Off-policy and fast parallel | 3 | 4 | 4 | 4 | 3 | 3 | 3 | 4 | **70** |
| 4 | G Safe and constrained RL | 3 | 4 | 4 | 4 | 3 | 3 | 3 | 4 | **70** |
| 6 | E Imitation and motion tracking | 3 | 3 | 3 | 5 | 2 | 3 | 5 | 4 | **69** |
| 7 | C Model-based and world models | 3 | 3 | 3 | 3 | 3 | 4 | 4 | 4 | **65** |
| 8 | M Reward design and preferences | 3 | 3 | 4 | 3 | 3 | 3 | 3 | 4 | **64** |
| 9 | A On-policy algorithms | 2 | 4 | 4 | 3 | 1 | 3 | 3 | 4 | **59** |
| 9 | H Hierarchical and skills | 2 | 2 | 3 | 4 | 3 | 3 | 4 | 4 | **59** |
| 9 | K Generalist and foundation | 3 | 2 | 1 | 5 | 1 | 4 | 5 | 3 | **59** |
| 12 | D Offline RL | 2 | 4 | 5 | 2 | 2 | 3 | 2 | 3 | **58** |
| 13 | I Multi-agent | 2 | 3 | 3 | 2 | 2 | 3 | 3 | 4 | **52** |
| 14 | J Exploration | 2 | 3 | 3 | 2 | 2 | 3 | 2 | 4 | **50** |
| 14 | P Theory | 2 | 3 | 5 | 1 | 2 | 2 | 1 | 5 | **50** |

How to read: the novelty and scoop scores are guesses until the literature check (section 13). Changing weights moves the order: more weight on CV lifts E, N, K; more weight on safety of outcome lifts O and G.

---

## 5. The idea

### 5.1 Problem

A humanoid policy sees an observation o_t (joint angles, joint velocities, IMU orientation and angular velocity, previous action, command). The true state s_t contains more, and some of it matters for control but is not in o_t:

| Hidden quantity | Why it matters |
|---|---|
| Base linear velocity | Not directly measured by an IMU; needed to track a velocity command |
| Foot contact and contact forces | Decide stance and swing |
| Payload mass and its position | Changes balance |
| Ground friction | Changes slip risk |
| Motor strength and actuator delay | Changes how actions turn into motion |
| Push disturbances | Change momentum unpredictably |
| Terrain height under and ahead of the feet | Changes foot placement |

A memoryless policy must guess these from one frame. A policy with memory can infer them from how the last few seconds of observations responded to its actions. The same idea is called adaptation or system identification in locomotion work.

### 5.2 Research question

> Under a fixed, small compute budget, which policy-memory design (none, stacked frames, GRU, transformer, auxiliary estimator head, two-stage latent) makes a humanoid most robust to each kind of hidden-state gap, and what does it cost?

### 5.3 Hypotheses (Guess; they can be refuted, and refutation is a valid result)

1. **H1.** Memory helps most against delay and payload/friction changes, and gives little under clean, noise-free conditions.
2. **H2.** An auxiliary estimator head improves sample efficiency (steps to reach a threshold) more than it improves final robustness.
3. **H3.** At short history lengths, a transformer matches a GRU at a higher compute cost.
4. **H4.** The best design depends on the stressor, so a single "best memory" does not exist; the map is the finding.

### 5.4 Contribution (what the paper would say)

- A compute-matched comparison of memory designs on an open-source humanoid task.
- A released scorecard (stressors, metrics, seeds) others can rerun.
- Honest reporting: variance across seeds, failures, and sim-only limits.

Novelty status: **Check**. Related ideas exist (history-based adaptation such as RMA, asymmetric actor-critic, estimator heads). The claimed gap is the systematic, compute-matched, open humanoid comparison under delay and perturbation axes. If the literature check finds it covered, we narrow to a gap it leaves.

---

## 6. Experiment design

### 6.1 Task and robot

Start from a stock humanoid joystick task in the installed MuJoCo Playground registry (G1 flat is the likely first choice; Berkeley Humanoid and T1 are alternatives). Reuse the same velocity-tracking reward and PD control as the stock task so that differences come from the policy input, not the task. **Check**: speed and memory of the stock task on your 8 GB GPU.

### 6.2 Policy variants

| ID | Actor input | What it tests |
|---|---|---|
| V0 | Current observation only | Memoryless baseline |
| V1 | Last k observations stacked (k = 4, 8) | Cheapest memory |
| V2 | GRU over history | Learned recurrent memory |
| V3 | Causal transformer over last T observations | Attention memory (your strength) |
| V4 | V1 or V2 plus auxiliary head predicting hidden quantities, supervised loss added to PPO | Does explicit estimation help? |
| V5 | Two-stage latent: privileged encoder gives a latent; a history encoder is trained to match it | Adaptation-style baseline |
| V6 | Actor sees privileged state | Upper bound (oracle) |

The critic stays asymmetric (privileged input) for every variant, matching the project's existing setup (policy 48 values, critic 123 values for Go1; humanoid sizes differ).

Implementation note (**Check**): stock Brax PPO networks are, as far as I know, feedforward only. Frame stacking (V1) is easy. GRU and transformer variants need custom network code and care about how hidden state and sequence segments interact with Brax's unroll and minibatching. Verify in the installed code before committing to V2, V3, V5.

### 6.3 Stressors (evaluation axes)

| Axis | Levels (examples; **Guess**, tune after the baseline works) |
|---|---|
| Action or observation delay | 0, 1, 2, 4 control steps at 50 Hz |
| Observation noise scale | 0, 1x, 2x, 3x |
| Push disturbance | none, small, medium, large |
| Payload on the torso | 0, 2, 5 kg |
| Ground friction | narrow to wide range |
| Terrain roughness | flat, mild bumps, rougher |

Two test settings:
- **In distribution**: stressor ranges seen in training.
- **Out of distribution**: wider than training, to test generalization.

### 6.4 Training protocol

- Same PPO hyperparameters across variants unless a variant needs a change; tune each variant with a small fixed budget so none is unfairly under-tuned.
- Same number of environment steps for the main comparison, plus a wall-clock-matched comparison.
- 3 to 5 seeds per variant for the final results.

---

## 7. Metrics and statistics

| Group | Metrics |
|---|---|
| Task | Success or survival rate (no fall over the episode), velocity-tracking error |
| Robustness | Score at each stressor level; area under the curve over levels; worst-case level |
| Safety | Fall rate, joint-limit violations, joint-speed violations (you saw these in the Go1 runs) |
| Estimation | RMSE of predicted hidden quantities (V4, V5) |
| Efficiency | Steps and wall-clock to reach a threshold; parameter count; inference latency |

Statistics: report mean and bootstrap 95% confidence intervals over seeds; never report the best seed alone; state the number of evaluation episodes per condition.

---

## 8. Compute plan

Numbers are **Guess** until measured.

- Minimum runs: 7 variants x 3 seeds = 21 runs. With 5 seeds, 35 runs.
- Budget split of about 136 USD: 10 for measuring and setup, 70 to 80 for main experiments, 30 to 40 for ablations or demo, rest as reserve.
- If 21 runs must fit in about 75 USD, each run can cost about 3.5 USD, which is only some hours on a 24 GB consumer-class card at roughly 0.4 to 0.7 USD per hour (prices unchecked).
- Local 8 GB GPU: debugging, smoke tests, short runs. Cloud: final seeds only, detached and unattended, with checkpoints saved off the instance.
- First action: a 1 to 2 hour rental to measure humanoid steps per second and memory, then fix the run count from real numbers. If it is too slow, drop variants (for example V5) before dropping seeds.

---

## 9. Timeline

About 14 weeks, full-time. **Guess**.

| Weeks | Work |
|---|---|
| 1-2 | Literature check; humanoid baseline trains locally; measure speed and memory; first cloud benchmark |
| 3-4 | Scorecard: stressors, metrics, evaluation script (direction O) |
| 5-6 | V0, V1, V6 trained and evaluated; first findings; advisor review |
| 7-8 | V2, V3, V4 (custom network work) |
| 9-10 | V5 if feasible; final multi-seed runs on cloud |
| 11-12 | Analysis, ablations on history length, out-of-distribution tests |
| 13-14 | Writing, figures, video, advisor feedback, repo cleanup |

Learning on the way (as needed, not first): partial observability and recurrent policies; asymmetric actor-critic; how to read training logs (entropy, KL, clip fraction, value loss).

---

## 10. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Prior art covers the comparison | No novelty | Literature check first; narrow to what is left |
| Humanoid training unstable or slow | Fewer variants or seeds | Measure early; start from stock task; cut variants |
| Recurrent and transformer policies are awkward in Brax PPO | Delays V2, V3 | Verify in code in week 1-2; fall back to frame stacking plus transformer over the stack |
| Budget overrun | Fewer seeds | Per-run cost cap; spot instances with off-instance checkpoints |
| Sim-only weakens the claim | Reviewer pushback | Word claims as simulation results; no sim-to-real claim |
| Negative results (no memory type wins) | Weaker story | Still publishable as a rigorous map; plan a workshop framing |

---

## 11. What we can and cannot claim

Can claim: results in MuJoCo Playground on the named humanoid, under the named stressors, over the stated seeds.

Cannot claim: transfer to real hardware; superiority beyond the tested tasks and ranges; novelty before the literature check.

---

## 12. Alternatives kept in reserve

| Option | When to switch |
|---|---|
| O alone: humanoid scorecard across algorithms and seeds | If F is already covered |
| N: perceptive stairs or boxes, cheapest sensing study | If F finishes early, or for a stronger demo; depth rendering cost is **Check** |
| B: PPO against fast off-policy methods on the same humanoid, with wall-clock | If a compute-efficiency angle looks open; literature state **Check** |
| G: constrained RL for joint-speed and torque limits | If safety results from F look interesting |

---

## 13. Next steps and open decisions

1. Literature check on F, O, N and B (web search): is the compute-matched humanoid memory comparison already published?
2. Self-review gate: write the kill criteria and the target venue's novelty bar down before the pilot (no external advisor).
3. Verify the Brax PPO recurrent and transformer options in the installed code.
4. Pick the first humanoid (G1 flat is the default) and measure speed and memory.
5. Decide on seeds (3 or 5) and which variants are mandatory (V0, V1, V6, plus at least one of V2 or V3).

---

## 14. Literature check (2026-12-18, first pass)

Method: read the local paper list and notes (titles and notes only; PDFs not opened, no PDF text tool installed), then 3 standard web searches. Search snippets only; no full paper was read. Labels: **Read** = seen in a search result; **Check** = needs the full paper.

### Already downloaded and relevant (title level)

| Paper (local file) | Relevance to the idea |
|---|---|
| RMA (08_project_core/2021_rma.pdf) | Adaptation from history; the V5 baseline |
| DreamWaQ (2023_dreamwaq.pdf) | Learned state estimator with asymmetric actor-critic (V4) |
| Real-World Humanoid Locomotion (01_rl_locomotion/2023_real_world_humanoid_loco.pdf) | Causal transformer over history on a humanoid (V3) |
| Humanoid Parkour, ASAP, ExBody, H2O, OmniH2O | Humanoid context; not directly the memory question |
| MuJoCo Playground, Robot Learning as an Empirical Science | Our stack and evaluation method |
| notes/01_rl_locomotion.md | Lists compute-efficient and sim-to-sim benchmarks as open gaps; does not list a memory-design comparison |

### Found on the web

| Finding | Source status |
|---|---|
| Causal transformer over proprioceptive history for real humanoid locomotion; the authors report it beat other architectures and that longer context helped | **Read** (snippet); **Check** how thorough their ablations are |
| History encoder over a fixed window reaches near fully-observed performance under partial observation (2025) | **Read**; **Check** tasks (probably not humanoid locomotion with stressors) |
| Learned state estimation with asymmetric actor-critic and a 0.5 s observation history on a real humanoid (2403.05868) | **Read**; closest to V4 |
| Recurrent network plus asymmetric critic on Digit over many terrains (2402.06783) | **Read** |
| Contrastive proprioceptive representation predicting privileged terrain context (2509.12858) | **Read** |
| No source found that compares GRU, transformer, frame stack and estimator head on one open humanoid task under controlled stressors | **Read** as absence in 3 searches only; not proof |

### What this changes

- The memory idea itself is **not new**. History transformers, recurrent policies and learned estimators all exist for humanoids.
- The remaining gap is narrower: a **controlled, compute-matched, open-sim comparison with per-stressor results**, plus a **probe of what each memory actually encodes** (can a linear probe recover base velocity, payload, delay from the hidden state or attention output?). The probe is my suggested sharpening and is untested.
- Treat novelty as moderate until the advisor and a deeper search agree. Also check whether newer Playground versions (reportedly moved to MuJoCo Warp) change the task set.

### Still to search
Recurrent PPO in the Brax or JAX ecosystem; benchmark papers on humanoid robustness with delay and push axes; sim-to-sim gap work on humanoids.

---

## 15. Literature check, second pass (2026-12-18)

Method: 6 more standard web searches; snippets only, no full paper read. The sandbox has no PDF text tool (pdftotext, pypdf and fitz are all missing), so the downloaded PDFs are still unopened. A grep of the installed Brax PPO and network files found no recurrent, LSTM or GRU code (**Read**: stock Brax PPO is feedforward only).

| Finding | Source status | Effect on the idea |
|---|---|---|
| Forget-Me-Not (2612.12774): visual memory for humanoid control; baselines include GRU, frame-stack history window, Transformer-XL, no-memory and oracle; simulated tasks plus a real G1 | **Read** (snippet); **Check** what "memory" means there (long-horizon visual) | Closest prior art for the variant list; differs in that it targets long-horizon visual memory, not proprioceptive stressors. Must be read in full |
| Humanoid transformer beat MLP, TCN, LSTM (2303.03381) | **Read** | Architecture comparison exists on a real humanoid |
| Bipedal paper: short history with a temporal conv encoder helped; LSTM did not; recurrent policies more hyperparameter-sensitive (2401.16889) | **Read** | Results disagree across papers |
| Quadruped paper: only LSTM converged; GRU and transformer failed in that setup (2607.26434) | **Read** | Training setup dominates the result; a controlled comparison is justified |
| World-model humanoid paper reports LSTM > GRU > MLP, transformer window fixed at 25 steps (2502.16230) | Claim came from a search summary; a second search could not confirm it | **Check** before citing |
| Recurrent PPO exists in JAX (CleanRL-style repos, memorax); none verified with Brax or MJX locomotion | **Read** | Custom work needed; instability risk (stale hidden states) |
| Contact-UAN (2610.18991): G1 sim-to-sim protocol with easy, medium and hard settings; action delay 1 to 3 steps, friction, damping, encoder bias, armature | **Read** | A concrete stressor protocol to adapt |
| Fast off-policy (FastSAC, FastTD3): humanoid locomotion policies in about 15 minutes on one RTX 4090 (2512.01996) | **Read**; no independent replication found | Strong cost and training-time direction (section 16) |

### Verdict
A plain "which memory is best" comparison is now **weak on novelty**: architecture comparisons exist and disagree. What remains defensible is the controlled, compute-matched, per-stressor comparison, plus the encoding probe, plus (new) cost: how much memory is worth per unit of training time.

## 16. Cost and training-time angles

| Angle | Question | Fit |
|---|---|---|
| Memory per compute | At equal wall-clock and equal USD, which memory design wins? | Natural extension of the main study |
| Off-policy plus memory | Does memory help FastSAC or FastTD3 as it helps PPO, and is the fast recipe still fast? | Open as far as searches show; **Check** |
| Cheapest sufficient memory | What is the shortest history or smallest hidden size that recovers most of the oracle gap? | Cheap to run; clear curve |
| Distillation for inference | Distil a transformer or GRU policy into a small MLP with stacked frames; measure the loss | Cost angle at deployment |
| Sample-efficiency tricks | Auxiliary estimator loss, curriculum, privileged critic: which saves steps? | Already in the variant list (V4) |

---

## 17. Is there novelty in MPC or EKF? (2026-12-18, 3 searches, snippets only)

| Idea | What exists (**Read**, snippets) | Novelty left | Cost to you |
|---|---|---|---|
| MPC plus RL on a humanoid | Residual MPC (2510.12717), Cost-Matching MPC (2603.28243), MPC-guided RL with centroidal reference (2606.05687), neural-dynamics control (ICLR 2025) | Low to moderate; several groups, and solving an MPC per simulated agent is expensive | High: learn MPC, build a GPU-parallel solver, heavy compute |
| EKF vs learned estimator as input to the same humanoid RL policy | Learned estimation for humanoid RL (2403.05868); hybrid InEKF plus transformer estimator (2511.16306); no direct head-to-head as policy input found in one search | Moderate (absence in one search only) | Moderate: a base-velocity EKF from joint encoders plus IMU, a few weeks to learn |

Decision (proposed, not agreed): skip MPC. Add the EKF as one extra variant in the memory study:

| ID | Actor input |
|---|---|
| V7 | Memoryless MLP plus EKF estimate of base velocity (and contact), compared with learned memory (V1 to V4) and the oracle (V6) |

Sim-only caveat: EKF quality in simulation depends on the sensor noise model we choose, so conclusions about EKF vs learned apply to that noise model only.

---

## 18. Papers read in text form (2026-12-18)

Method: extracted text with a PDF reader (isolated environment in the session scratchpad) and read abstracts, method and ablation passages. Not every page was read closely. Forget-Me-Not was downloaded from arXiv for this.

| Paper | What it did (**Read**) | Relevance |
|---|---|---|
| RMA (Kumar 2021) | Base policy at 100 Hz plus an adaptation module that estimates an "extrinsics" vector from the last 50 state-action steps (0.5 s, 1D convolution), run at 10 Hz. Two phases: train the policy with privileged extrinsics, then regress them from history by supervised learning | Our V5 |
| DreamWaQ (Nahrendra 2023) | Context-aided estimator (CENet): history of H observations goes in; outputs body velocity (supervised) and a beta-VAE latent; asymmetric actor-critic; compared with a no-estimator baseline and an EstimatorNet variant; reports it outperforms them (quadruped) | Our V4; prior art exists |
| Real-World Humanoid Locomotion (Radosavovic 2023) | Causal transformer, 1.4M parameters, context window 16, student trained with teacher imitation plus RL. Ablation compares MLP, TCN, LSTM, transformer with hyperparameters tuned per model and sizes controlled; 30 trials over 3 scenarios; transformer wins "by a considerable margin"; longer context helps | Our V3 vs V2; architecture comparison exists |
| Forget-Me-Not (Bohlinger 2026) | Transformer-XL with attention-selected long-term memory, learned odometer (GRU), auxiliary heads predicting privileged info. Baselines: GRU, teacher-student, history window, Transformer-XL. Swapping the backbone for parameter-matched GRU, LSTM, Mamba-2 or DeltaNet drops success at the end of the training range, so a fixed-size state is not enough for long horizons. JAX with MJX Warp backend, PPO, 8192 environments, 8 L40S GPUs, 50 to 65 hours per policy | Long-horizon visual memory; different regime from our short-horizon proprioceptive stressors; cost is far above our budget |

### Conclusions
- Prior art covers V3, V4 and V5 individually; none of the four does a per-stressor map at small compute.
- Radosavovic's comparison is a distilled student, evaluated with 30 trials and 3 scenarios on a real robot. Ours would be an end-to-end PPO comparison in simulation with more seeds, which is a different setting but not a different idea.
- Forget-Me-Not shows memory matters for long horizons. Our claim must stay short-horizon (about 0.2 to 2 s of history) and must say so.
- Forget-Me-Not trains in JAX with MJX Warp and PPO; its hyperparameter table and recurrent-training notes are a reference for the custom network work.

---

## 19. Idea status log (2026-12-18)

| Idea | Status | Notes |
|---|---|---|
| Memory and estimation study on a humanoid (F plus O scorecard) | **Main candidate** | Novelty moderate to low as plain comparison; reframed toward cost (section 16) |
| Encoding probe (linear probe of hidden state) | Proposed | My suggestion; untested |
| Variants V0 to V6 | Proposed | V2, V3, V5 need custom network code (Brax PPO is feedforward only) |
| V7: EKF base-velocity estimate plus MLP | **Agreed 2026-12-18** (user open to learning EKF if it supports a paper) | Needs learning EKF basics (weeks 3 to 4); small novelty gap found in one search |
| MPC plus RL on humanoid | **Parked (proposed skip)** | Crowded; heavy compute and learning cost |
| Cost angles (memory per compute, cheapest memory, distillation, off-policy plus memory) | Proposed | Section 16 |
| Perceptive humanoid stairs or boxes (N, P3 depth student) | Stretch | Depth rendering cost unchecked |
| Fast off-policy vs PPO on humanoid (B) | Reserve | Fast recipes exist (15-minute G1, FastTD3) |
| Constrained RL for joint limits (G) | Reserve | Motivated by Go1 joint-speed violations |
| Dancing (D1 to D3), humanoid motion tracking (E) | Reserve / demo | Needs reference data |
| Parkour on Go1 (P1, P2) | Reserve | You said not to restrict to Go1 |
| Finish Go1 robustness study (AB-0, scorecard, report) | **Unfinished, deprioritized** | Its scorecard method carries over to the humanoid study |
| Sim-to-sim ROS 2 check (from the Go1 plan) | Unfinished | Not in the humanoid plan |
| RL for language models | Dropped | Not your interest |
| Real-robot sim-to-real | Dropped | No hardware |

Open decisions: V7 yes or no; advisor feedback on venue and novelty bar; first humanoid choice; seeds (3 or 5); whether to finish the Go1 study first.

---

## 20. Targeted research pass (2026-12-18)

Method: 4 more web searches (snippets) and text extraction of four more papers (bipedal history, low-cost quadruped, Contact-UAN, key-estimation humanoid). Only selected passages were read closely.

### Closest prior work, by claim

| Claim of our study | Closest prior work (**Read**) | Difference |
|---|---|---|
| Memory design comparison for locomotion | Transformer vs MLP, TCN, LSTM on a real humanoid (2303.03381); dual-history non-recurrent policy with short history (4 steps) plus long history (66 steps) and history ablations on a biped (2401.16889); general memory-architecture comparison on non-locomotion tasks (RLBenchNet, 2505.15040) | Theirs: single setting, no per-stressor map, no cost axis. Ours: controlled stressors, equal budget |
| Memory vs compute cost | Low-cost quadruped paper (2607.26434): reports GPU memory per architecture, GRU and Transformer did not converge in their budget, LSTM did, and says the transformer's gain of about 7% over LSTM "does not justify the compute cost" | Qualitative, one hardware platform, quadruped. Ours: measured wall-clock and USD on a humanoid. The cost framing is not empty but is not fully taken |
| Transformer helps, long context | LocoFormer (2509.23745): long-context transformer for cross-embodiment locomotion | Different regime (long context, many embodiments) |
| Estimator head | DreamWaQ; key-estimation humanoid (2403.05868, 0.5 s history, saliency on which variables matter) | Covered as a method; no comparison against EKF |
| EKF vs learned history as policy input | EKF estimators for legged robots exist (Pronto, invariant EKF); hybrid neural plus InEKF estimators (2402.00366, 2511.16306); no direct head-to-head as the policy input found | Small gap; absence in 2 searches |
| Probe of what memory encodes | DynaMITE (2603.21268): probes on factored latent vs LSTM hidden state gave low R2 for friction and mass; SleepWalking (2608.30883): probes on a feedforward humanoid policy decode base velocity with R2 0.76 to 0.88 | Probing exists but not a cross-architecture comparison; novelty moderate to low |
| Distil a history policy into an MLP with stacked frames | Teacher-student distillation common (Agarwal et al., REAL, HoRD); no match for "history teacher into plain MLP, with cost reported" | Small gap; absence in 1 search |

### Verdict
- Plain "which memory is best": weak (prior art, mixed results).
- Defensible: **measured cost axis (wall-clock, USD, latency, memory) plus per-stressor robustness map, on an open humanoid, with EKF and distillation as added design points**. Novelty moderate; workshop level.
- The strongest single hook is the cost framing: the low-cost quadruped paper states the trade-off only qualitatively, and Radosavovic's result needed large compute.

### Kill criteria (written before the pilot; self-review gate)
1. Stop or narrow if a paper is found that compares at least three memory designs on a humanoid under several stressors with a cost axis.
2. Stop or narrow if the pilot shows all variants score within noise on every stressor (no signal).
3. Stop or narrow if one training run costs more than about 5 USD on a 24 GB card, or V0 does not learn to walk within the pilot budget.
4. Fallback: direction O (scorecard only) or direction B (off-policy vs PPO).

---

## 21. Shortlist and six-question check (2026-12-18)

Rule: combinations count as one idea. An idea is either completed or eliminated for a stated reason; "revive if" says what would bring it back.

### Shortlist

| # | Idea (what it combines) | Status | Reason | Revive if |
|---|---|---|---|---|
| 1 | **Humanoid memory and cost study**: memory variants V0 to V7 (includes EKF V7, probe, distillation, off-policy-plus-memory as an extension), robustness scorecard, cost axis | **Main** | Best score (82 and 77), fits constraints, hook is the measured cost axis | n/a |
| 2 | **Scorecard-only benchmark** (direction O) | Fallback | Low risk, weaker novelty; already inside #1 | Kill criteria 1 or 2 trigger |
| 3 | **Fast off-policy vs PPO on humanoid** (direction B) | Fallback | Fast recipes exist; open question is comparison under stressors and cost | Memory study blocked by implementation cost |
| 4 | **Constrained RL for joint limits** (direction G) | Reserve | Motivated by Go1 joint-speed violations; not yet checked against literature | Safety results from #1 look interesting |
| 5 | **Perceptive humanoid stairs or boxes with depth student** (N, P3) | Stretch | Strong demo; depth rendering cost unchecked; crowded | #1 finishes early with budget left |
| 6 | **Humanoid motion tracking or dance** (E, D) | Reserve / demo | Needs reference data; low novelty alone | A demo is needed for the CV |
| 7 | **Finish Go1 robustness study** (AB-0, scorecard, report, ROS 2 sim-to-sim) | Unfinished, deprioritized | Not the chosen direction; its scorecard method is reused | A quick finished report is wanted as a portfolio piece |
| 8 | **MPC plus RL on humanoid** | Parked | Crowded, heavy compute and learning cost | Control background grows |

Not shortlisted (scored lower, not pursued): model-based and world models (C), reward design (M), hierarchical (H), offline RL (D), multi-agent (I), exploration (J), generalist (K), theory (P), on-policy algorithms (A).

### Six-question check

| Question | #1 Memory and cost study | #3 Off-policy vs PPO |
|---|---|---|
| One-sentence claim | Under a fixed budget, the cheapest memory design that recovers most of the oracle's robustness is X, and distilling it loses Y | Under stressors and equal wall-clock, fast off-policy methods match or lose to PPO on a humanoid |
| Closest three papers and difference | 2303.03381, 2401.16889, 2607.26434; difference: per-stressor map plus measured cost on a humanoid | 2512.01996, 2505.22642, FastDSAC; difference: robustness under stressors (unchecked) |
| Falsifiable | Yes: no variant beats V0 under any stressor, or all within noise | Yes |
| Fair comparison | Planned: same budget, 3 to 5 seeds, tuned per variant | Needs tuned baselines for both families |
| So what | Tells small labs how little memory they need | Tells small labs which algorithm to choose |
| Compute moat | Low; fits the budget if runs cost about 3.5 USD (guess) | Medium; off-policy replay buffers use more memory (unchecked) |

### Gaps to close before the pilot
- Target venue and deadline not chosen.
- No humanoid has been run yet in this project.
- Cost per run is a guess until measured.
