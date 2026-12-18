# 06. Reward design: the reward is the specification

Created 2026-12-07 · Prerequisite: `05_ppo.md` · Next: `07_curriculum_and_randomization.md`
Source: `go1/joystick.py` (`_reward_*`, `_cost_*`); experiment numbers from `../journal/2026-12-06_environment-setup-and-first-smoke-test.md` (audit 2026-12-07; **single seed, flat ground**).

---

## 1. The idea

PPO does not know what "run" means. It maximises one number. **Whatever earns the most of that number is what you get**, whether or not you meant it.

> **Analogy.** In MPC, a wrong Q matrix gives wrong driving, and you can see which weight caused it. A wrong reward does the same, except an optimiser has millions of tries to find the loophole.

> **reward shaping**: adding terms that guide learning towards the behaviour you want.
> **reward hacking**: the policy scores well while not doing what you intended.
> **local optimum**: behaviour that is better than all small changes to it, but not the best overall.

---

## 2. Every term of the Go1 reward

`reward = clip( Σ weight × term × 0.02 , 0, ∞ )`

| Term | Weight | Formula (from the code) | Intent | Possible loophole |
|---|---|---|---|---|
| `tracking_lin_vel` | +1.0 | exp(−‖v_cmd − v‖²/0.25) | follow vx, vy | nearly flat far from target |
| `tracking_ang_vel` | +0.5 | exp(−(w_cmd − w)²/0.25) | follow turn rate | earned by standing if w_cmd is small |
| `pose` | +0.5 | exp(−Σ k(q − q_default)²), k = 1, 1, 0.1 (hip, thigh, calf) | natural posture | **maximised by not moving** |
| `feet_air_time` | +0.1 | Σ (air time − 0.1 s) at touchdown | take real steps | |
| `orientation` | −5.0 | up_x² + up_y² | stay level | |
| `lin_vel_z` | −0.5 | v_z² | do not bounce | penalises flight phases of fast gaits |
| `ang_vel_xy` | −0.05 | w_x² + w_y² | do not wobble | |
| `torques` | −0.0002 | √(Στ²) + Σ\|τ\| | gentle motors | |
| `energy` | −0.001 | Σ \|q̇\|·\|τ\| | efficient | grows with speed |
| `action_rate` | −0.01 | Σ (a_t − a_{t−1})² | smooth | |
| `feet_slip` | −0.1 | Σ foot speed² while in contact | no skating | |
| `feet_clearance` | −2.0 | Σ \|foot height − 0.1\| × √(foot speed) | lift feet in swing | grows with speed |
| `feet_height` | −0.2 | Σ (swing peak/0.1 − 1)² at touchdown | 10 cm swing | |
| `dof_pos_limits` | −1.0 | amount beyond soft joint limits | protect joints | |
| `stand_still` | −1.0 | Σ\|q − q_default\|, only if command ≈ 0 | stand quietly | |
| `termination` | −1.0 | 1 if fallen | avoid falls | mostly hidden by the clip at 0 |

**Three families:** *task* (tracking), *style* (pose, feet), *safety and cost* (the penalties). When a policy misbehaves, ask which family is winning.

---

## 3. The tracking kernel and σ

`R(e) = exp(−e²/σ)`, with e the speed error.

| error (m/s) | σ = 0.25 (stock) | σ = 1.0 |
|---|---|---|
| 0.1 | 0.961 | 0.990 |
| 0.5 | 0.368 | 0.779 |
| 1.0 | 0.018 | 0.368 |
| 2.0 | 0.0000001 | 0.018 |
| 3.0 | ≈0 | 0.0001 |

The slope `dR/de = −(2e/σ)·exp(−e²/σ)` is steepest at `e = √(σ/2)`: **0.35 m/s** for σ = 0.25, **0.71 m/s** for σ = 1.0.

- **Small σ:** precise near the target, blind far from it.
- **Large σ:** gives a hint from further away, but small errors cost little, so tracking gets sloppy.

---

## 4. Case study: standing still pays more than running

Our audit evaluated the stock reward at a **3.0 m/s command** (per unit time):

```text
 running (baseline gait):   total 0.51     tracking +0.71,  energy −0.34,  feet_clearance −0.44, ...
 standing still:            total 0.92–0.95    pose ≈ +0.49,  yaw tracking ≈ +0.50
```

**Standing scores almost twice as much as running.** A policy that stands is not broken; it is **correct** for the reward we gave it.

Why:
1. `pose` pays for being near the default posture, which is free when standing.
2. `tracking_ang_vel` pays when the commanded turn is zero and you do not turn.
3. At speed, `energy` and `feet_clearance` grow, while the tracking term can never exceed 1.0.

> **Sanity check on energy.** −0.34 with weight −0.001 means about 340 W of mechanical power. Cost of transport = P/(m·g·v) = 340/(12.74 × 9.81 × 2.64) ≈ 1.0, consistent with the 1.05 we measured at that command.

> **Lesson.** Before training a new reward, **compute it by hand for the lazy behaviour and for the wanted behaviour.** The wanted one must win clearly. This takes minutes and would have predicted the result.

---

## 5. The σ experiment (what we tried)

**Prediction:** σ = 1.0 gives a signal at large errors, so the policy will no longer give up on fast commands.
Setup (experiment C): warm start from the baseline, forward range 3.5, σ = 1.0, 100M steps. Compared with experiment B (same, σ = 0.25).

| Final result | B (σ = 0.25) | C (σ = 1.0) |
|---|---|---|
| speed at 3.0 command, ramped up | 2.91 m/s | 2.74 m/s |
| starting from standstill at 3.5 / 4.0 | 0 | 0 |
| lateral 0.5 command (ramped) | 0.47 | 0.20 |

**Verdict: not adopted.** The prediction did not hold, and precision got worse. A negative result with a stated prediction is still knowledge.

---

## 6. How to change a reward safely

1. State the problem as a **measured** behaviour ("stands still from standstill at 3 m/s").
2. Compute the reward by hand for the bad and the good behaviour.
3. Change **one** term.
4. Write the prediction and the pass rule **before** training.
5. Evaluate with **fixed commands**, never with the training reward. Rewards from different weights are **not comparable**.
6. Watch the video.

## 7. Candidate changes (proposals, **not tested**)

| Proposal | Targets | Risk |
|---|---|---|
| Scale σ with command size | flat reward at high commands | tracking sloppy at speed |
| Lower `pose` weight when a speed is commanded | standing pays too much | odd posture |
| Reduce `feet_clearance` penalty at high command | running penalised | feet drag |
| **Joint-speed penalty** `Σ max(0, \|q̇\| − 0.9·q̇_max)²` | speeds beyond the real motors | lower top speed (that is honest) |

## 7.1 Designing the other parts

So far this project uses the stock task. The changes tried are the forward command range, `tracking_sigma` and warm starting.

| Part | Ask yourself | Options (not tested) |
|---|---|---|
| observation | can a real robot measure it? anything missing? | short history; drop linear velocity; terrain heights |
| commands | does practice cover what you test? | curriculum (file 07) |
| randomisation, pushes | what differs in reality? | kicks, mass, friction (file 07) |
| episode end | does failing end the attempt? | end on unsafe body or joint states |

## 7.2 A behaviour with no ready reward: dancing

| Approach | Idea | Difficulty |
|---|---|---|
| scripted joint targets, no RL | sine waves into PD | very easy, falls on bold moves |
| **track your own script** | reward closeness to a reference written in code, plus upright and smooth | easy to medium |
| reward design only | reward beats, tilt, which foot lifts | medium, unpredictable |
| motion imitation | track animal or animator clips | hard, needs data |

For the second, add a **clock** to the observation (sin and cos of the beat phase), or the policy cannot know where in the dance it is. Example reference: `height(t) = 0.28 + 0.04 sin(2π·2t)` (0.28 m is an approximate standing height).

## 8. Misconceptions

| You might think | Actually |
|---|---|
| "Higher reward = better robot" | only under the *same* reward, and even then check behaviour |
| "More penalties = safer" | too many and doing nothing wins |
| "The policy failed to learn" | it may have learnt exactly what you asked |
| "0 % falls means it stayed up" | termination needs >90° tilt; sagging or lying low is not counted |

## 9. Self-check
1. Which two terms reward standing still at a pure forward command?
2. With σ = 0.25, what is the tracking reward at 1 m/s error?
3. Why can experiment C's training reward not be compared with B's?
4. What should you compute before launching a run with a new reward?

<details><summary>Answers</summary>

1. `pose` and `tracking_ang_vel`.
2. exp(−4) = 0.018.
3. σ differs, so the same behaviour scores differently.
4. The reward of the lazy behaviour and of the wanted behaviour.
</details>
