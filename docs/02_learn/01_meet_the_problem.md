# 01. Meet the problem: the robot, what it senses, what it does

Created 2026-12-07 · Prerequisites: none · Next: `02_fs_stack_vs_rl.md`
Source: the real environment, loaded on the CPU with `code/01_probe_env.py` (output quoted in section 9); code read from
`.venv/lib/python3.12/site-packages/mujoco_playground/_src/locomotion/go1/` (`joystick.py`, `go1_constants.py`) and
`.../config/locomotion_params.py`. No paper claims in this file.

**How this file teaches.** Every new word appears in a box like this:

> **word**: one-sentence plain definition.

then an example with real numbers. Short **Pause and predict** blocks ask you to guess before the answer appears. Guess first; it is how the numbers stick.

---

## 1. The goal in one paragraph

We have a simulated four-legged robot dog, the **Unitree Go1**. At every moment it is given a **command**: "move forward at 1.0 m/s and turn at 0.2 rad/s". We want a controller that makes the robot do exactly that, **as fast as possible without falling over**, on flat ground first, then rougher ground. The controller will be a neural network trained by trial and error (RL). This file is only about the *problem*: what the robot is, what the controller is allowed to know, and what it is allowed to do. Nothing here needs RL yet.

> **command**: the three numbers the "joystick" gives the robot: **vx** (forward speed, m/s), **vy** (sideways speed, m/s), **wz** (turning speed, rad/s).

| Command (vx, vy, wz) | What the robot should do |
|---|---|
| (1.0, 0, 0) | walk straight ahead at 1 m/s (3.6 km/h) |
| (0, 0, 1.0) | spin on the spot: 1 rad/s = 57.3°/s, one full turn in 2π ≈ 6.3 s |
| (0.5, 0.5, 0) | drift diagonally forward-and-sideways at about 0.71 m/s (√(0.5²+0.5²)) |
| (0, 0, 0) | **stand still** (this counts: the policy must also learn to stop) |

The stock task samples commands up to about 1.5 m/s forward. **Our project's job** is to push this much higher (the plan says 3–4 m/s), but first we need to understand the robot.

---

## 2. The robot

> **quadruped**: a four-legged robot.
> **joint**: a place where two parts of the robot rotate relative to each other, driven by a motor.
> **degrees of freedom (DoF)**: the number of independent ways the robot can move. Each motorised joint adds one.

The Go1 has 4 legs × 3 joints = **12 motorised joints**:

```text
              FRONT
        FL  ┌───────┐  FR            F = front, R = rear
        ●───┤       ├───●            L = left,  R = right
            │ trunk │                So "FR" = front-right leg.
        ●───┤       ├───●
        RL  └───────┘  RR            each leg:  hip ─ thigh ─ calf ─ foot
              REAR                              │       │       │
                                         swings the   swings the   bends the
        side view of one leg:             leg sideways  leg fwd/back  knee
                  trunk
                    │ hip joint (sideways swing, comes out of the page)
                    ● thigh joint  (swings the whole leg forward/back)
                   /
                  /   thigh link
                 ● calf joint (the "knee")
                  \
                   \  calf link
                    ● foot
```

**Order matters.** Every 12-number vector in this project (actions, joint angles, joint velocities) uses the same order, read from the model:

```text
index:  0       1        2       3       4        5       6       7        8       9       10       11
joint:  FR_hip  FR_thigh FR_calf FL_hip  FL_thigh FL_calf RR_hip  RR_thigh RR_calf RL_hip  RL_thigh RL_calf
```

### 2.1 Numbers describing a joint

> **joint angle q**: how far a joint is rotated, in **radians**. (Convert: 1 rad = 57.3°, so 0.1 rad ≈ 5.7° and 0.9 rad ≈ 51.6°.)
> **joint velocity q̇** ("q-dot"): how fast the angle changes, in rad/s.
> **torque τ**: the twisting force a motor applies at a joint, in newton-metres (N·m).

> **Feeling for torque.** 23.7 N·m is what it takes to hold a 10 kg weight hanging about 24 cm away from the joint (10 × 9.81 N × 0.24 m ≈ 23.5 N·m). That is the strongest the hip and thigh motors can push.

Real values from the model (front-right leg shown; the script prints all twelve):

| Joint | Default q (rad / °) | Allowed range q (rad) | Max torque (N·m) |
|---|---|---|---|
| hip | +0.10 / 5.7° (−0.10 on left legs) | −0.86 … +0.86 | 23.7 |
| thigh | 0.90 / 51.6° | −0.69 … +4.50 | 23.7 |
| calf | −1.80 / −103° | −2.82 … −0.89 | 35.55 |

### 2.2 The default pose

> **default pose**: the standing posture the robot starts in and the "zero" around which actions are measured.

It is the 12 numbers `[0.1, 0.9, −1.8, −0.1, 0.9, −1.8, 0.1, 0.9, −1.8, −0.1, 0.9, −1.8]`: a slight splay of the hips, thighs tilted forward ~52°, knees bent ~103°. (The hip sign flips on the left side so both sides splay outward symmetrically.)

### 2.3 The floating base: why the code says `[7:]` and `[6:]`

A robot arm is bolted down. A quadruped is not: its body (the **trunk**, or **base**) floats free, so it has **6 extra DoF**: 3 for position (x, y, z) and 3 for orientation (roll, pitch, yaw).

> **floating base**: a body that is not attached to the world, so its own position and orientation are part of the state.

**Why 12 joint angles are not enough.** They give the robot's *shape*, not where it is or which way up it is. Flip the standing robot onto its back without moving a joint: all 12 angles are unchanged, yet one robot stands and the other has fallen.

**No motor drives these 6.** The robot moves its body only by pushing its feet against the ground. This is a large part of why walking is hard.

MuJoCo stores them like this:

| Array | Contents | Length |
|---|---|---|
| `data.qpos` (positions) | base position (3) + base orientation as a **quaternion** (4) + 12 joint angles | 7 + 12 = **19** |
| `data.qvel` (velocities) | base linear velocity (3) + base angular velocity (3) + 12 joint velocities | 6 + 12 = **18** |

Orientation takes 4 numbers in `qpos` (a quaternion) but 3 in `qvel`: that is why 19 ≠ 18. In `joystick.py` you will see:

```python
joint_angles = data.qpos[7:]   # skip the 7 base numbers  -> the 12 joint angles
joint_vel    = data.qvel[6:]   # skip the 6 base numbers  -> the 12 joint velocities
```

```text
 index:   0  1  2 │ 3  4  5  6     │ 7 ........ 18
 qpos:    x  y  z │ quaternion (4)  │ 12 joint angles       upright = [1, 0, 0, 0]

 index:   0  1  2 │ 3  4  5         │ 6 ........ 17
 qvel:    vx vy vz│ wx wy wz        │ 12 joint velocities
```

### 2.4 The motion words side by side

Axes: x forward, y left, z up.

| Quantity | What you would see |
|---|---|
| x, y / z | where on the floor / how high the body is |
| vx, vy, vz | running forward / sidestepping / bouncing (**linear velocity**) |
| roll, pitch, yaw | leaning sideways / nose up or down / compass heading (**orientation**) |
| roll, pitch, yaw rate | rocking / nodding / turning (**angular velocity**) |
| joint angle | how bent one joint is now |
| joint velocity | how fast that joint is bending or straightening |

**Joint velocity is not angular velocity.** Both are rotation speeds, of different things:

| | Joint velocity | Angular velocity |
|---|---|---|
| What rotates | one leg joint | the whole trunk |
| Relative to | the part it is attached to | the world |
| How many | 12 | 3 |
| Real sensor | motor encoder | gyroscope |

Try it: sit and swing your lower leg (joint velocity, no trunk angular velocity). Now tip over stiff like a tree (trunk angular velocity, no joint velocity).

(The gyro measures rotation about the body's own axes. When roughly level these match the roll, pitch and yaw rates; when strongly tilted they are not exactly equal.)

> **Pause and predict.** The robot has a camera? A GPS? Guess what it can sense, then read section 3.
> *(Answer: neither. This task is "blind": no camera, no position, only body motion and joint readings.)*

---

## 3. What the controller sees: the observation

> **observation**: the list of numbers the controller is allowed to look at each step.

Here it is a vector of **48 numbers**, built in `_get_obs` (`joystick.py`, `state = jp.hstack([...])`):

| Slice | Name | Size | Meaning | Unit | Noise added (±, uniform) |
|---|---|---|---|---|---|
| `[0:3]` | base linear velocity | 3 | how fast the body moves forward / sideways / up, measured in the body's own axes | m/s | 0.1 |
| `[3:6]` | gyro | 3 | how fast the body rotates about its three axes | rad/s | 0.2 |
| `[6:9]` | gravity vector | 3 | which way "down" is, in the body's axes | unitless | 0.05 |
| `[9:21]` | joint angles − default | 12 | how far each joint is from the standing pose | rad | 0.03 |
| `[21:33]` | joint velocities | 12 | how fast each joint is moving | rad/s | 1.5 |
| `[33:45]` | last action | 12 | what the controller did one step ago | scaled | none |
| `[45:48]` | command | 3 | the joystick (vx, vy, wz) | m/s, rad/s | none |
| | **total** | **48** | | | |

(3 + 3 + 3 + 12 + 12 + 12 + 3 = 48.)

### 3.1 The new words, one by one

> **body frame vs world frame**: a *frame* is a set of axes. The **world frame** is fixed to the ground. The **body frame** is glued to the robot and turns with it. "Forward speed 1 m/s in the body frame" means "along the direction the nose points", no matter which compass direction that is.

> **gyro** (gyroscope): a sensor measuring rotation speed. Spinning left at 1 rad/s gives gyro z ≈ 1.

> **gravity vector**: a unit-length arrow pointing "down", but written in the **body** frame. It tells the robot how it is tilted. When level it points straight down the body's z axis, about (0, 0, −1). If the robot pitches 10° the arrow gains a sideways component of sin 10° ≈ 0.17 and its z part shrinks to cos 10° ≈ 0.98. So three small numbers tell the controller its tilt, with no camera.

> **noise**: random error added to a measurement, imitating a real sensor. Here, uniform: for the base linear velocity each reading is the true value plus a random amount between −0.1 and +0.1 m/s (code: `(2*u − 1) * level * scale`, with `u` random in [0, 1]). A uniform error with half-width *w* has standard deviation *w*/√3, so ≈ 0.058 m/s here.

> **Pause and predict.** A real Go1 cannot directly measure its forward speed. So where would the real robot get `[0:3]`?
> *(Answer: it would have to **estimate** it, by fusing the IMU with leg kinematics. That is an EKF-type problem, the thing you built on the FS car. Here the simulator just hands over the true value plus noise, so estimation is "simulated" by the noise term. Remember this when we talk about sim-to-real.)*

### 3.1b Which number is which

| Slice | In simulation | On a real robot |
|---|---|---|
| `[0:3]` linear velocity | `get_local_linvel` | **estimator** (no direct sensor) |
| `[3:6]` gyro | `get_gyro` | IMU |
| `[6:9]` gravity | `get_gravity` | IMU plus a filter (gives roll and pitch) |
| `[9:21]` joint angles | `qpos[7:]` − default | encoders |
| `[21:33]` joint velocities | `qvel[6:]` | encoders |
| `[33:45]` last action | stored | stored in software |
| `[45:48]` command | `info["command"]` | joystick or planner |

| Leg | Angle | Velocity | Last action | (each: hip, thigh, calf) |
|---|---|---|---|---|
| front-right | 9–11 | 21–23 | 33–35 | |
| front-left | 12–14 | 24–26 | 36–38 | |
| rear-right | 15–17 | 27–29 | 39–41 | |
| rear-left | 18–20 | 30–32 | 42–44 | |

So `obs[11]` is how far the front-right knee is from standing, and `obs[23]` how fast it moves. `obs[45]` is the forward speed you **want**, `obs[0]` the speed it **has**.

### 3.2 What is **not** in the observation
- **No position** (x, y). The robot knows how fast it moves, never where it is.
- **No camera, no terrain.** It cannot see a step coming. It feels the ground only through its joints.
- **No long memory.** Only the *previous* action is included (`history_len = 1` in the config), so the controller cannot recall what happened 10 steps ago, except indirectly.

### 3.3 The second observation: what the critic sees

The environment returns **two** vectors: `state` (48) for the controller, and `privileged_state` (123) for the training helper (file 04 explains why). The 123 numbers are the 48 plus:

| Extra group | Size | Why it's "privileged" |
|---|---|---|
| noise-free gyro, accelerometer, gravity, linear velocity, angular velocity | 15 | true values |
| noise-free joint angles and velocities | 24 | true values |
| actual motor torques | 12 | not measurable on this robot |
| foot contact flags | 4 | |
| foot velocities | 12 | |
| time each foot has been in the air | 4 | |
| external push force on the torso | 3 | knows when the robot is being shoved |
| "a push is happening" flag | 1 | |

48 + 15 + 24 + 12 + 4 + 12 + 4 + 3 + 1 = **123**. ✔ (The config confirms: `policy_obs_key="state"`, `value_obs_key="privileged_state"`.)

---

## 4. What the controller does: the action

> **action**: the numbers the controller outputs each step: here **12**, one per joint.

The action is **not** a torque. It is an offset from the default pose, converted to a **target angle** (`step`, `joystick.py`):

```python
motor_targets = self._default_pose + action * self._config.action_scale     # action_scale = 0.5
```

So `action = ±1` means ±0.5 rad (±28.6°) around the default pose. Example for the front-right knee:

```text
default q = −1.80,  action = +0.4  →  target = −1.80 + 0.4 × 0.5 = −1.60 rad
```

**Why not output the angle directly?**

| Part of the formula | What it buys |
|---|---|
| default pose **+** | output 0 means "stand". Without it, an untrained network (outputs near 0) would ask for 0 rad everywhere, outside the calf's range |
| **0.5 ×** | limits how far exploration can fling a leg |
| action in −1…+1 | all 12 outputs have the same scale |

The cost is a limited range: a calf target can only lie in −2.30…−1.30 rad.

**The action is a destination, not a step.** It is measured from the fixed default pose, never from the current angle or the previous target:

```text
 action +1, then +1 again   →  target −1.30, then −1.30   (not −0.80)

          −2.30           −1.80           −1.30
            |───────────────|───────────────|
 action    −1               0              +1
                      default (never changes, not learned)
```

### 4.1 From target to torque: the PD controller

The target goes to a small fixed controller inside the simulator, **run at 250 Hz** (4 ms), which turns "where I want the joint" into a torque:

> **PD controller**: torque = Kp × (target − current angle) − Kd × (current velocity).
> **Kp (stiffness)**: how hard it pulls toward the target, N·m per radian of error.
> **Kd (damping)**: how hard it resists motion, N·m per rad/s. It stops overshoot, like a shock absorber.

Real values: **Kp = 35**, **Kd = 0.5**.

Worked example, a thigh joint: target 1.10 rad, currently at 1.00 rad, moving at 2.0 rad/s:

```text
τ = 35 × (1.10 − 1.00) − 0.5 × 2.0 = 3.5 − 1.0 = 2.5 N·m
```

**When does the motor run out of strength?** Max torque is 23.7 N·m, so the pull saturates when

```text
Kp × error = 23.7   →   error = 23.7 / 35 ≈ 0.68 rad   (calf: 35.55 / 35 ≈ 1.02 rad)
```

A joint resting **at the default pose** that gets `action = +1` is 0.5 rad from its target and asks for 35 × 0.5 = 17.5 N·m, under the limit. A joint that starts on the far side of the default can be up to about 1 rad away (35 N·m), which would be capped for a hip or thigh. This matters most at high speed, which is where our goal pushes.

**A spring needs stretch to hold a load.** To hold 7 N·m while still, a joint must sit 7 / 35 = 0.2 rad from its target. So the joint does not always reach the target, and the policy can aim past a position to push harder.

> **Why does the controller output targets instead of raw torques?** The PD loop acts as built-in springs and dampers, so a clumsy network output still produces a smooth, stable leg motion. Most legged-RL work does this. We use it because the stock environment does. See decision D-02.

> **Your analogy.** PD at 250 Hz is the fast inner loop; the network at 50 Hz is the outer loop. On the FS car, your steering actuator's low-level controller and the MPC above it have the same relationship.

---

## 5. One step, end to end

```text
 time 0 ms                                                                20 ms
   │ 1. read observation (48 numbers, noisy)                                │
   │ 2. controller → 12 numbers (action)                                    │
   │ 3. targets = default pose + 0.5 × action                               │
   │ 4. PD + physics, five tiny steps of 4 ms:  ├─┤├─┤├─┤├─┤├─┤              │
   │ 5. check: did the robot fall?  compute reward                          │
   ▼                                                                        ▼
 new observation, reward, "done?"  →  next step
```

**The same step with numbers (made-up state), front-right knee:**

```text
 observe    angle −1.90, velocity +1.0     → obs[11] = −0.10, obs[23] = +1.0
 network    48 numbers in → knee mean 0.424
 action     tanh(0.424) = 0.40
 target     −1.80 + 0.5 × 0.40 = −1.60 rad
 torque     35 × (−1.60 − (−1.90)) − 0.5 × 1.0 = 10.0 N·m     (limit 35.55)
```

The target stays fixed for 20 ms, but PD recomputes the torque every 4 ms as the joint moves.

**Wording.** The **policy** (not a "planner") outputs an **action**, which becomes a **target joint angle**; the PD controller turns it into motor **torque** (a twist in N·m, not a force).

| Quantity | Value | Where it comes from |
|---|---|---|
| Controller rate | 50 Hz | `ctrl_dt = 0.02` |
| Physics rate | 250 Hz | `sim_dt = 0.004` |
| Physics steps per controller step | 5 | 0.02 / 0.004 |
| Steps per episode | 1000 | `episode_length` |
| Simulated time per episode | 20 s | 1000 × 0.02 |
| Physics steps per episode | 5000 | 1000 × 5 |

> **episode**: one attempt from a fresh start until it ends (the robot falls, or the time limit hits).

### When does an episode end?

```python
fall_termination = self.get_upvector(data)[-1] < 0.0       # _get_termination
```

The **up-vector** is an arrow along the robot's own "up" direction. Its z component equals cos(tilt), where tilt is the angle between the robot's up and the real up. It turns negative once the tilt passes 90°:

```text
tilt 80°  → cos = +0.17  → keeps going (barely)
tilt 91°  → cos = −0.02  → episode over
```

So "fell" here means **rolled or flipped past 90°**, not "belly touched the ground". A robot that sags, or lies low while tilted less than 90°, does **not** count as fallen, so evaluate that separately. Separately, an episode also stops after 1000 steps; file 04 explains why those two endings are treated differently in learning.

---

## 6. What the command looks like during training

At the start of an episode the environment draws a command. A probe with a fixed seed gave `(1.41, −0.61, 0.71)`: a fast, left-turning, sideways-drifting command. In `command_config`, `a = [1.5, 0.8, 1.2]` is the maximum size per axis and `b = [0.9, 0.25, 0.5]` the chance that a newly drawn value is non-zero (`sample_command`). Commands change at random times, 5 s apart on average. File 07 walks through it.

---

## 7. The tool stack, in one table

| Tool | What it is | Our use | Covered in |
|---|---|---|---|
| **MuJoCo** | A fast physics engine: bodies, joints, contacts | simulates the Go1 | 08 |
| **MJX** | MuJoCo rewritten in JAX so it runs on a GPU | thousands of robots at once | 08 |
| **JAX** | A numerical library (like NumPy) that compiles to GPU and can run many copies in parallel | everything numeric | 08 |
| **Brax** | RL algorithms written in JAX; contains the PPO we train with | training (`brax_ppo_config`) | 05 |
| **MuJoCo Playground** | A package of ready-made environments and training settings, incl. `Go1JoystickFlatTerrain` | the stock task we copy and edit | 09 |
| **TensorBoard** | A web page of training curves | watching training | 05 |
| **uv** | Python environment manager | `.venv` | `PLAN.md` |

Where things live: the code Python imports is in `.venv/lib/python3.12/site-packages/mujoco_playground/`; `third_party/mujoco_playground/` is a git clone for reference. **Rule from `PLAN.md`: never edit either; copy the environment to `src/envs/fast_go.py`.**

Two notes:
- **Go1 vs Go2.** The registry ships the Go1. The physics recipe is the same for the Go2, so we use the Go1 and treat Go2 as a later swap.
- **Backends.** The default config says `impl="warp"` (a GPU backend). My probe used `impl="jax"` on the CPU so it would not disturb a training run on the GPU. They should behave alike, but I have not compared them.

---

## 8. Design choices we inherit (and whether we may change them)

| ID | Choice | Alternative | Inherited from | Change it? |
|---|---|---|---|---|
| D-01 | Use the **Go1** model | Go2, other robots | stock registry | later (phase 4) |
| D-02 | Action = offset from default pose → PD target | raw torques | stock env | no |
| D-03 | Controller sees 48 numbers, critic sees 123 | same inputs for both | stock config | no |
| D-04 | Blind: no camera, no position | add vision / terrain map | stock env | only for rough terrain, if at all |
| D-05 | Control at 50 Hz | 100 Hz, 200 Hz | stock env | maybe, as an ablation |
| D-06 | Train on the GPU with MJX | CPU MuJoCo | `PLAN.md` | no |

---

## 9. Run it yourself

```bash
cd ~/rl_robot
.venv/bin/python docs/02_learn/code/01_probe_env.py
```

Expected output (first lines; it runs on the CPU in under a minute):

```text
action_size      : 12
observation sizes: {'privileged_state': 123, 'state': 48}
...
control dt       : 0.02 s  ->  50 Hz
physics substeps : 5 (sim_dt = 0.004 s)
total mass       : 12.74 kg
```

Check that every number in sections 2–5 matches. If one does not, the guide is wrong, not the robot. Tell me and I will fix it.

---

## 10. Common misconceptions

| You might think... | Actually... |
|---|---|
| "The command is a place to go" | It is a **velocity**: speed and turn rate. The robot has no goal position |
| "The controller outputs motor torques" | It outputs **target angles** as offsets from the default pose; a PD loop makes the torques |
| "The robot can see the ground" | It is blind; it senses the ground only through its joints |
| "The robot knows where it is" | No position in the observation, only velocities and tilt |
| "Action 0 means do nothing / limp" | Action 0 means **hold the default standing pose** |
| "A fall means the body touched the floor" | It means tilt > 90° (`upvector z < 0`) |
| "The policy sees the true velocity" | It sees the true velocity **plus noise**; the critic sees it noise-free |

---

## 11. Self-check

1. How many numbers does the controller see, and how many does it output?
2. A calf has default −1.8 rad. The action is −0.6. What is the target?
3. A thigh joint: target 0.95, current 0.80, velocity −1.0 rad/s. What torque does the PD controller (Kp 35, Kd 0.5) apply?
4. Why does `qpos` have 19 numbers but `qvel` only 18?
5. What does the controller know about its position in the world?
6. If the robot is tilted 95°, does the episode end? Why?

<details><summary>Answers</summary>

1. 48 in, 12 out.
2. −1.8 + (−0.6 × 0.5) = **−2.10 rad** (inside the calf's allowed range −2.82…−0.89).
3. 35 × (0.95 − 0.80) − 0.5 × (−1.0) = 5.25 + 0.5 = **5.75 N·m** (the damping term adds because the joint is moving away from the target).
4. The base orientation is a quaternion (4 numbers) in `qpos`, but its rate of change needs only 3 numbers in `qvel`: 7 + 12 = 19 versus 6 + 12 = 18.
5. Nothing. It gets velocities and tilt, no (x, y).
6. Yes: cos 95° = −0.087 < 0, so `upvector[-1] < 0` triggers the termination.
</details>

---

## 12. Glossary (introduced here)

action · base / trunk · body frame · calf · command · default pose · degrees of freedom · episode · floating base · gravity vector · gyro · hip · joint · joint angle (q) · joint velocity (q̇) · noise · observation · PD controller (Kp, Kd) · quadruped · quaternion · thigh · torque · up-vector · world frame

**Next:** `02_fs_stack_vs_rl.md`. It puts this robot next to your FS pipeline (estimation, planning, control), explains why an RL controller is called "amortized MPC", and adds the missing background: model-based vs model-free, and online vs offline optimisation.
