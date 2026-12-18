# 11. Reading the papers: what to take from each

Created 2026-12-07 · Prerequisite: files 01–07 and 10
Source: PDFs in `../research/papers/08_project_core/`. **Depth of checking:** I read each abstract and searched the text for the specific facts quoted here. I did not read the papers cover to cover.

---

## 1. How to read one (about 45 minutes)

1. Abstract and figures.
2. Find five things: **observation, action, reward, training setup, evaluation**.
3. Ask: simulation or real robot? How many seeds or trials?
4. Write three lines: what they did, what we can reuse, what does not transfer to us.

## 2. Order

```text
 Core      1 PPO → 2 Walk in Minutes → 3 MuJoCo Playground → 4 Rapid Locomotion → 5 Evaluation practice
 Next      6 RMA → 7 DreamWaQ → 8 Walk These Ways
 Optional  9 Agile But Safe · 10 DrEureka · 11 Reaching the Limit · 12 Extreme Parkour · 13 Survey
```

---

## 3. Core five

### 1. Proximal Policy Optimization (Schulman 2017) · `2017_ppo.pdf`
- **Idea:** a clipped objective that allows several minibatch passes over the same data.
- **Check it yourself:** equation (7) is the code in file 05.
- **Worth knowing:** the paper's example is ε = 0.2, and in its comparison 0.2 scored 0.82 against 0.70 for 0.3. **Our runs use 0.3** (Brax default). Their benchmarks are not our task, so this is a possible later ablation, not a bug.
- **Skip:** Atari results.

### 2. Learning to Walk in Minutes (Rudin 2021) · `2021_rudin_walk_in_minutes.pdf`
- **Idea:** thousands of robots on one GPU; flat-ground policies in under 4 minutes, uneven terrain in 20; a game-like terrain curriculum; tested on the real ANYmal.
- **Reuse:** the whole recipe, and the terrain curriculum for phase 4.
- **Compare with ours:** they collect short segments (25 steps = 0.5 s). On time-outs they **add the critic's predicted future** to the target (bootstrapping). Brax instead zeroes that step's error (file 04). Two valid-looking choices; know which one you run.

### 3. MuJoCo Playground (2025) · `2025_mujoco_playground.pdf`
- **Idea:** the framework we use, with zero-shot sim-to-real results.
- **Reuse:** their Go1 recipe trains on flat ground with **restricted command ranges**, then **fine-tunes** on rough terrain with wider ranges, with domain randomisation. That is our warm-start approach (experiment B).
- **Note:** their timings use two RTX 4090s.

### 4. Rapid Locomotion (Margolis 2022) · `2022_rapid_locomotion.pdf`
- **Idea:** up to 3.9 m/s on the real MIT Mini Cheetah, using (i) an **adaptive curriculum** on velocity commands and (ii) online system identification by teacher-student training.
- **Reuse:** the **Grid Adaptive** curriculum: the command distribution over (vx, yaw) grows where tracking succeeds. Their figures compare no curriculum, box-adaptive and grid-adaptive.
- **Does not transfer:** a different robot. Their speed is not a target for a Go1.

### 5. Robot Learning as an Empirical Science (2024) · `2024_empirical_science_eval.pdf`
- **Idea:** success rate alone is not enough. Report conditions, several metrics, statistics and failure modes.
- **Reuse:** the reporting checklist for our report (file 10).

---

## 4. Next three

| Paper | Idea | What we take |
|---|---|---|
| **RMA** (`2021_rma.pdf`) | phase 1: policy with privileged environment factors compressed to a vector; phase 2: an adaptation module predicts that vector from the history of states and actions | how to handle friction or payload the robot cannot measure |
| **DreamWaQ** (`2023_dreamwaq.pdf`) | asymmetric actor-critic plus an estimator network that **estimates body velocity** and context from proprioception | a learned answer to the velocity problem (file 02), and AB-5 |
| **Walk These Ways** (`2022_walk_these_ways.pdf`) | one policy with extra "behaviour parameters" that select different gaits at run time | how to command a gait, if ours ends up with a poor one |

> **proprioception**: sensing the robot's own body (joints, IMU), no cameras.
> **teacher-student**: first train with information only the simulator has, then train a second network to reproduce it from real sensors.

## 5. Optional

| Paper | One verified point | Read if |
|---|---|---|
| **Agile But Safe** | fast agile policy plus a recovery policy, switched by a learned reach-avoid value; reports 3.1 m/s peak | you want a safety layer like your command gate |
| **DrEureka** | a language model writes rewards and randomisation ranges; quadruped forward speed 1.83 ± 0.07 vs 1.32 ± 0.44 m/s for the human design in their table | you want to use your LLM-agent background |
| **Reaching the Limit** | in drone racing, RL's advantage is "not that it optimizes its objective better but that it optimizes a better objective" | linking back to your MPC work |
| **Extreme Parkour** | one network from a depth camera to joint control | adding vision |
| **Locomotion survey** | history and open problems | writing the related-work section |

---

## 6. Map: which paper answers which of our problems

| Our problem | Read |
|---|---|
| stands still at high commands | Rapid Locomotion |
| cannot start from standstill into high speed | Rapid Locomotion, Walk These Ways |
| velocity is not measurable on a real robot | DreamWaQ, RMA |
| payload and friction robustness | RMA, Playground |
| reward tuning is slow | DrEureka |
| what may we claim | Evaluation practice |

## 7. Self-check
1. Which paper's ε differs from ours, and how?
2. What two components does Rapid Locomotion credit?
3. What does RMA's second phase learn?
4. How does Rudin treat a time-out, and how does Brax?

<details><summary>Answers</summary>

1. PPO: 0.2 in the paper's example and best in its comparison; we run 0.3.
2. An adaptive velocity-command curriculum and online system identification.
3. To predict the environment vector from the history of states and actions.
4. Rudin bootstraps with the critic's prediction; Brax zeroes that step's error.
</details>
