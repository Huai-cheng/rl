# 02. Your FS stack vs RL: where the thinking happens

Rewritten 2026-12-07 · Prerequisite: `01_meet_the_problem.md` · Next: `03_math_and_nets.md`
Source: `joystick.py` and `locomotion_params.py` (installed `mujoco_playground`). General statements about MPC vs RL are engineering background, not results we measured. Paper claims are marked *unverified*.

---

## 1. The idea in one paragraph

On your FS car, **MPC** solves an optimisation problem **every control step**. An **RL controller** solves (approximately) one big optimisation **once, before you drive**, and stores the answer in a neural network. While driving it only looks the answer up.

> **Analogy.** MPC is a driver who re-plans from a map at every corner. RL is a driver who has practised the circuit thousands of times and now reacts from habit.

> **policy**: the rule that turns an observation into an action. Your pure-pursuit formula is a policy. So is your MPC. In RL, the policy is a neural network (file 03) whose numbers were found by practice.

---

## 2. Three controllers you can compare

| | Pure pursuit / Stanley | MPC (your OSQP controller) | RL policy (this project) |
|---|---|---|---|
| Who designed the behaviour | you, as a formula | you, as a model + cost; a solver finds the actions | you, as a reward; training finds the behaviour |
| Work done at runtime | one formula | solve a QP | one network evaluation |
| Needs a model at runtime | geometry only | yes | no |
| Tuning | lookahead, gains | Q, R, horizon, model | reward weights, curriculum, randomisation |

---

## 3. Model-based vs model-free

> **model** (control sense): a function predicting the next state from the current state and input, `x_{k+1} = f(x_k, u_k)`.
> **model-based**: the method uses that function to choose actions.
> **model-free**: the method learns which actions work from trial results, without ever being given `f`.

- Your MPC is **model-based**: no bicycle model, no MPC.
- **PPO**, our algorithm, is **model-free**: it never sees an equation of the robot.

**But is there not a model inside the simulator?** Yes. MuJoCo is a very detailed `f`. The difference is *how it is used*:

```text
 MPC:  model ──► solver reads its equations/derivatives ──► action
 PPO:  simulator ──► black box: "I tried this, that happened" ──► better policy
```

So "model-free" does **not** mean "no simulator". It means the learning algorithm treats the simulator as a box it can only poke. A practical consequence: a wrong simulator teaches wrong habits, just as a wrong bicycle model gives wrong MPC commands.

---

## 4. Online vs offline optimisation ("amortized MPC")

MPC, every 20 ms:

```text
 minimise over u_0..u_{N-1}:   Σ (x_k − x_ref)ᵀQ(x_k − x_ref) + u_kᵀ R u_k
 subject to:                   x_{k+1} = f(x_k,u_k),  limits on u and x
```

RL, once, over the network's numbers θ:

```text
 maximise over θ:   E [ Σ γ^t r_t ]      with actions a_t chosen by the policy π_θ
```

Read in words: "find the settings θ that make the average total future reward as large as possible; rewards further away count less (γ < 1)". File 03 reads every symbol.

| | Online (MPC) | Offline (RL) |
|---|---|---|
| Optimises | an **action sequence** for the current state | a **function** that works for all states it practised |
| Pays the cost | at every step | once, in training |
| Unfamiliar situation | still solves it, if the model holds | may behave badly: it never practised it |

> **amortize**: spread a large one-off cost over many uses. Training is the one-off cost; every later control step is cheap.

---

## 5. Why not simply run MPC on the robot dog?

You can: model-based control of quadrupeds is established. The question is what it costs.

| MPC is stronger when... | RL is stronger when... |
|---|---|
| limits **must** be respected (hard constraints) | the physics is hard to write down: feet hitting and leaving the ground, slipping |
| you need to explain why an action was chosen | the best behaviour is not obvious (which gait at 3 m/s?) |
| you have a good model and no time to train | you have a fast simulator and a GPU |
| the task changes often (edit the cost, done) | onboard compute is small |

The contact problem is the key one. A car has four tyres that stay on the road. A dog's feet keep switching between "in the air" and "pushing", so the equations change many times a second, and an MPC usually needs a fixed or separately planned footstep schedule. A learned policy meets all those cases in practice and absorbs them. (*Reaching the Limit* argues for drone racing that RL wins because it optimises the task itself rather than tracking a precomputed reference. The paper's own wording: RL's advantage is that it "optimizes a better objective" (file 11).)

**Honest costs of RL:** no guarantee on limits, harder to debug, results vary with the random seed (file 10), and changing the goal can mean retraining.

---

## 6. Your pipeline, stage by stage

```text
 FS car:  sensors ─► EKF / SLAM ─► planner ─► MPC ─────────► steering, throttle
                     (estimate)    (path)     (control)
 Go1:     sensors ────────────────────────► POLICY NETWORK ─► 12 joint targets ─► PD ─► torques
                              command ────►
```

| Stage | FS car | Go1 in this project | In the code |
|---|---|---|---|
| Estimation | EKF, GraphSLAM | none designed: noisy readings go straight to the policy | `_get_obs`, `noise_config` |
| Planning | centre line, racing line, speed profile | only the command (vx, vy, wz), drawn at random in training | `command_config` |
| Control | MPC | the policy plus the PD loop | `step`, `Kp`, `Kd` |
| Safety | command gate, safe stop | fall termination and penalties; **no hard gate** | `_get_termination` |
| Objective | Q and R | reward weights | `reward_config.scales` |

### 6.1 Estimation: the part your EKF skill is for

The policy's 48 numbers start with the body's **linear velocity**. The simulator hands it over with ±0.1 m/s of noise. A real Go1 has **no sensor for it**.

```text
 real robot:  IMU (acceleration) ─┐
              joint angles +      ├─► estimator (EKF) ─► velocity ─► policy
              which feet touch  ──┘
```

Three ways to deal with it:
1. **Build the estimator** (your EKF, with leg odometry as the correction step).
2. **Remove velocity from the observation** and let the policy infer it, usually with a history of readings.
3. **Learn the estimator** with the policy (DreamWaQ estimates body velocity with a network, file 11).

This is a good optional ablation for you: train with and without velocity in the observation and compare tracking error.

**What a real robot would measure and estimate:**

| Quantity | Source | In the policy's input? |
|---|---|---|
| joint angles, velocities | encoders | yes |
| angular velocity | gyroscope | yes |
| roll, pitch | IMU plus filter | yes (gravity vector) |
| linear velocity | **estimated** | yes |
| z height | leg angles and foot contact | no |
| x, y, yaw | drift without an outside reference | no |

**EKF for a legged robot.** *Predict:* integrate the IMU (dead reckoning, drifts). *Correct:* leg odometry: a planted foot should not move, so joint readings give body velocity. Slip and flight phases (common when running) weaken this correction.

**State estimation, localisation and SLAM are different problems:**

| Problem | Question | Needs | For the policy? |
|---|---|---|---|
| state estimation | how fast am I moving, am I tilted? | IMU, encoders | **yes** |
| localisation | where am I on a **given** map? | also lidar, camera or GNSS | no |
| SLAM | build the map **while** locating myself | also lidar or camera | no |

EKF-SLAM and GraphSLAM are alternative ways to do SLAM. In GraphSLAM the nodes are past poses, odometry edges come from dead reckoning (the EKF output can supply them), and loop closures remove the drift. File 12 shows where each sits in a full robot.

### 6.2 Planning
There is no planner. The command is the "plan". Adding a layer that chooses commands (go to a point, avoid a cone) would be your planner sitting **on top** of the learned controller. That is a hierarchy, and a natural later extension.

The policy does not care who sends the command: random sampling in training, a script in evaluation, a joystick, or a navigation planner (file 12). The sender must stay within the speeds the policy was trained and tested on.

### 6.3 Safety
Penalties only make bad actions *less likely*. For hardware you would keep something like your command gate outside the network: limit commands, check tilt, cut torque.

---

## 7. Objective: your Q and R become reward weights

| MPC term | Go1 reward term | Weight |
|---|---|---|
| tracking error | `tracking_lin_vel`, `tracking_ang_vel` | +1.0, +0.5 |
| input effort | `torques`, `energy` | −0.0002, −0.001 |
| input rate Δu | `action_rate` | −0.01 |
| stay upright and level | `orientation`, `lin_vel_z`, `ang_vel_xy` | −5.0, −0.5, −0.05 |

Two differences: an MPC cost is usually **quadratic** (so the solver is fast), while a reward can be **any computable function**; and MPC adds limits as constraints, while here they are only more penalty terms.

### 7.1 The tracking reward by hand

```python
error = sum((command_xy - velocity_xy)**2)
reward = exp(-error / 0.25)
```

| Command 1.0 m/s, actual | error | reward |
|---|---|---|
| 1.0 | 0 | 1.000 |
| 0.8 (and 0.1 sideways) | 0.05 | 0.819 |
| 0.5 | 0.25 | 0.368 |
| 0.0 | 1.00 | 0.018 |
| standing, command 1.5 | 2.25 | 0.00012 |

> **Pause and predict.** With a quadratic cost, is the slope large or small far from the target? With this reward?
> *(Quadratic: the slope grows with distance. This bell shape: the slope almost vanishes. A robot that is far from the command gets nearly no hint. This motivates the speed curriculum, file 07.)*

---

## 8. The sim-to-real gap

> **sim-to-real gap**: the difference between simulator and reality that makes a policy work in one and fail in the other.

| Source of the gap | Example | Usual remedy |
|---|---|---|
| wrong physical values | friction, mass, motor strength | **domain randomisation**: vary them during training |
| delays | command reaches motor late | simulate random delay |
| sensor errors | noise, bias | add noise (already in the stock env) |
| missing physics | motor heating, gear backlash | model it, or adapt from real data |

> **domain randomisation**: train over many slightly different worlds, so reality looks like just one more of them. Compare designing a controller robust to a *range* of tyre friction instead of one value.

We have no real robot, so the honest proxy is **sim-to-sim**: test the trained policy in a simulator configured differently, and report the drop.

---

## 9. Hybrids, and what could go back to your car

| Hybrid | Idea | On the FS car |
|---|---|---|
| **Residual RL** | `u = u_MPC + u_policy`, policy output kept small | learn corrections at the grip limit; MPC stays as the safe base |
| **Learned model inside MPC** | learn the part of `f` you got wrong | tyre-model residual |
| **RL tunes the MPC** | policy chooses weights or references | adapt Q, R per corner |
| **Safety filter around RL** | a check overrides unsafe actions | your command gate |

Residual RL was ranked first for your CV in `../research/SURVEY.md`. This quadruped project teaches the machinery you would need for it.

---

## 10. Design choices

| ID | Choice | Alternative | Why |
|---|---|---|---|
| D-07 | RL controller, not MPC | convex MPC for legs | the goal is to learn RL; contact-rich task |
| D-08 | Model-free (PPO) | model-based RL (Dreamer, TD-MPC) | simulation is cheap; PPO is the standard baseline |
| D-09 | No ROS 2 during training | ROS 2 in the loop | training needs thousands of GPU-parallel steps; message passing would be the bottleneck. ROS 2 belongs in a later deployment wrapper |
| D-10 | Keep velocity in the observation for now | remove or estimate it | stock setting first; vary it later |

## 11. Misconceptions

| You might think | Actually |
|---|---|
| "Model-free means no simulator" | it means the algorithm does not use the equations |
| "RL is better than MPC" | different trade-offs; MPC wins on guarantees |
| "The network plans ahead like MPC" | it outputs one action; foresight is baked in by training |
| "No estimator is needed" | only because the simulator hands over velocity |

## 12. Self-check
1. Is PPO model-based or model-free, given that it trains in MuJoCo?
2. What does MPC optimise, and what does RL optimise?
3. Name the observation entry a real Go1 cannot measure, and one way to handle it.
4. Why is a hard constraint easier in MPC than in this RL setup?
5. Standing still with command 1.5 m/s: why is this a poor starting point for learning?

<details><summary>Answers</summary>

1. Model-free: it only observes outcomes.
2. MPC: an action sequence for the current state. RL: the parameters of a policy for all states.
3. Base linear velocity; build an EKF, drop it and use history, or learn an estimator.
4. MPC states it in the optimisation problem; here it is only a penalty that training may trade against reward.
5. Reward is about 0.00012 and nearly flat, so small improvements are barely rewarded.
</details>

## 13. Glossary
amortize · domain randomisation · model · model-based · model-free · online / offline optimisation · policy · residual RL · sim-to-real gap · sim-to-sim
