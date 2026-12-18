# Learning Guide: RL Locomotion (Go1 fast running)

> Correction 2026-12-06: Section 3's table and Section 4's arithmetic used the script's *flag* defaults. The Go1 task's own config overrides them. Values actually printed by the smoke run (`logs/smoke.log`): learning_rate **3e-4**, entropy_cost **0.01**, unroll_length **20**, num_minibatches **32**, num_updates_per_batch **4**, batch_size 256, discounting 0.97, reward_scaling 1.0, observation normalisation on, policy and value MLPs (512, 256, 128). Brax uses batch_size × unroll_length × num_minibatches = 163,840 env steps per training step, so the "10,240 samples per update" figure in Section 4 is wrong. Environment values from the same log: Kp 35, Kd 0.5, action_scale 0.5, control step 0.02 s (50 Hz), physics step 0.004 s (250 Hz), episode length 1000.

Read this alongside the project. Each section ends with a **Check yourself** question. If you can answer it in your own words, move on.
Facts about our setup were checked on this machine. General RL facts are from the literature (see Section 9).

---

## 0. Terminal basics used in this project

**Environment variable:** a named setting that a program reads when it starts.
```bash
export NAME=value     # set it for this terminal and the programs started from it
echo $NAME            # print it (the $ is required; `echo NAME` prints the word NAME)
unset NAME            # remove it
```
They vanish when you close the terminal unless you add the `export` line to `~/.bashrc`.

| Variable | What it does | Why we set it |
|---|---|---|
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | By default JAX reserves ~75% of GPU memory at startup. `false` makes it take memory as needed. | Lets `nvidia-smi` show real usage, and leaves room for rendering on an 8 GB GPU |
| `MUJOCO_GL=egl` | Chooses how MuJoCo draws images with no window: `egl` = GPU offscreen, `osmesa` = CPU fallback, `glfw` = a window | Needed to render the rollout video |
| `UV_HTTP_TIMEOUT`, `UV_CONCURRENT_DOWNLOADS` | uv download patience and parallelism | Your connection is slow |

Other things you've used:
- **`.venv`:** a private folder of Python packages for this project. `source .venv/bin/activate` switches to it.
- **`2>&1 | tee file`:** show output on screen *and* save it to a file.
- **`nvidia-smi`:** GPU memory and utilisation. **`htop`:** CPU and RAM.

**Check yourself:** what does `echo XLA_PYTHON_CLIENT_PREALLOCATE` print, and what should you type instead?

---

## 1. The big picture: your F1 stack vs. an RL policy

A robot repeats this loop many times a second:

```
sensors → ESTIMATION → PLANNING → CONTROL → actuators → (world) → sensors
```

| Block | Your Formula Student car | Our quadruped |
|---|---|---|
| **Estimation** ("where am I, how fast?") | EKF, GraphSLAM | The simulator gives clean state; real robots use a state estimator |
| **Planning** ("where should I go?") | Centre line, racing line, speed profile | A human (joystick) or higher layer gives a velocity command: "go forward at 2 m/s" |
| **Control** ("which actuator commands?") | Pure pursuit, Stanley, MPC → steering and throttle | The policy outputs 12 joint position targets |

**How RL changes this:**
- **Our project: RL replaces control** (and the low-level "where to put each foot" part of planning). It is a neural network, trained offline, that maps observations straight to joint commands. It acts like an **MPC that was solved in advance**: MPC optimises online every step; RL pays that cost during training and runs a quick forward pass afterwards.
- **Other RL uses on your car:** *residual RL* (MPC stays, RL adds small corrections), *learned planner* (RL picks the racing line), *end-to-end* (cones → steering).
- **RL does not remove the need for the rest.** Real robots still need estimation, and they still need a safety layer (your command-gate supervisor idea transfers directly).

| | Classical (your stack) | RL policy |
|---|---|---|
| Needs a model of the system | Yes (MPC needs dynamics) | No, it learns from simulation |
| Behaviour guarantees | Easier to analyse | Hard to guarantee, so test heavily |
| Design effort | Tune cost weights | Tune reward and training setup |
| Compute | Online | Offline (hours of GPU), then cheap |

**Check yourself:** in our quadruped, which of estimation, planning and control does the neural network replace?

---

## 2. RL vocabulary

| Term | Meaning | In our project |
|---|---|---|
| **Environment** | The world the agent acts in | MuJoCo simulation of Go1 on flat ground |
| **State / observation** | What the agent sees | Joint angles/velocities, body tilt, spin, last action, joystick command |
| **Action** | What the agent does | 12 target joint angles |
| **Reward** | A number scoring each step | High when real speed matches the command |
| **Policy π(a\|s)** | The decision function, a neural network | Our trained walker |
| **Episode** | One attempt, from reset until fall or time-out | 1000 steps by default (`episode_length`) |
| **Return** | Total discounted future reward | What the policy maximises |
| **Discount γ** | How much future reward matters (0.97 in our config) | 0.97 looks ahead about 1/(1−0.97) ≈ 33 steps |
| **Value function V(s)** | Predicted return from a state | The "critic" network |
| **Advantage** | How much better an action was than average | The signal that updates the policy |
| **On-policy** | Learns only from data made by the current policy | PPO is on-policy |

Training loop: **act → collect rewards → compute advantage → nudge the policy toward better actions → repeat.**

**Check yourself:** why does a discount of 0.97 make the robot care about the next second of walking more than the next minute?

---

## 3. PPO (Proximal Policy Optimization)

**Idea:** improve the policy with gradient steps, but **limit how far each update moves it**. Big policy changes can wreck a walker that was working, so PPO *clips* the update.

**Actor-critic:** two networks.
- **Actor** = the policy (observation → action).
- **Critic** = the value function (observation → predicted return). It reduces noise in the learning signal.
- **Asymmetric critic (used in our task):** the config shows `policy_obs_key="state"` and `value_obs_key="privileged_state"`. The critic sees extra simulator-only info (true velocities, contacts) that real sensors wouldn't have. This is fine because the critic is discarded after training, and only the actor goes on the robot.

**GAE** (Generalised Advantage Estimation) mixes short- and long-horizon estimates of advantage to balance bias and variance.

**Hyperparameters in our script** (defaults from `locomotion_params.py` and `train_jax_ppo.py`):

| Flag | Default | Effect |
|---|---|---|
| `num_envs` | 1024 | Parallel robots. More = more data per step, more GPU memory |
| `num_timesteps` | 200M for Go1 joystick | Total simulation steps = training length |
| `unroll_length` | 10 | Steps collected per env before each update |
| `batch_size`, `num_minibatches` | 256 / varies | How the collected data is split for gradient steps |
| `discounting` | 0.97 | γ |
| `learning_rate` | 5e-4 | Gradient step size. Too high gives NaN or collapse |
| `entropy_cost` | 5e-3 | Bonus for exploring (random) actions. Too low: stuck. Too high: never settles |
| `clipping_epsilon` | PPO clip range | Limits update size |
| `reward_scaling` | 0.1 | Keeps reward numbers in a good range |

**What healthy training looks like (TensorBoard):**
- Episode reward rises, then plateaus.
- Episode length rises toward the maximum (fewer falls).
- Policy entropy slowly falls.
- Warning signs: reward drops suddenly, NaN, or flat at zero.

**Check yourself:** why does PPO clip updates, and which network goes onto the real robot?

---

## 4. Massively parallel simulation

Older RL ran one robot and took days. The key result of *Learning to Walk in Minutes* (Rudin et al.) is to **run thousands of robots at once on one GPU** and train PPO on all their data together.

Arithmetic for our smoke test:
- 1024 robots × 10 steps per unroll = **10,240 samples per update**.
- 5,000,000 steps ÷ 10,240 ≈ **~490 updates**.
- The full stock run, 200M steps, ≈ **~19,500 updates**.

More robots help up to a point, because the data comes from similar policies and returns diminish. Memory is the limit on an 8 GB GPU.

**Check yourself:** if you halve `num_envs` but keep `num_timesteps`, what changes: the number of updates, or the samples per update?

---

## 5. The simulation tools

| Tool | Role |
|---|---|
| **MuJoCo** | Physics engine: bodies, joints, contacts, friction. CPU. |
| **MJX** | MuJoCo rewritten in JAX so it runs on the GPU, thousands of copies at once |
| **JAX** | Array library with `jit` (compile whole programs to GPU code), `vmap` (run one function across many copies), automatic differentiation. This is why the first run pauses to "compile" |
| **Brax** | Provides the PPO training code we use |
| **MuJoCo Playground (0.2.0)** | Ready-made environments (Go1 joystick, etc.) and the config for them |
| **TensorBoard** | Browser dashboard for training curves |

**Two clocks in the simulation:**
- The **physics step** (small, e.g. 2–4 ms) is how often MuJoCo integrates the equations.
- The **control step** (e.g. 20 ms = 50 Hz) is how often the policy picks a new action. Several physics steps happen per control step.

**PD control:** the policy does *not* output torque. It outputs a target joint angle; a simple built-in controller turns that into torque: `torque = Kp·(target − angle) − Kd·velocity`. This makes learning much easier and matches how real robot motors work. It resembles the low-level layer under your own MPC.

**Check yourself:** why is "output a target angle" an easier action space to learn than "output a torque"?

---

## 6. Locomotion-specific ideas

1. **Velocity-command tracking:** the standard task. Reward ≈ exp(−error²) of linear velocity and yaw rate vs. the command.
2. **Reward shaping:** add small terms that penalise torque, action jerkiness, feet slipping, body tilt and high energy, and optionally reward feet air time. The reward is a *design* choice, and poor design is the main failure cause. A policy will **exploit loopholes** (reward hacking): e.g. vibrate its feet if that scores.
3. **Termination:** the episode ends on a fall (body too low or tilted). Without it the robot learns nothing from falling.
4. **Curriculum:** start easy (slow commands, flat ground), and widen as the robot succeeds. **This is the core of our project:** a speed curriculum.
5. **Domain randomization:** change friction, mass, motor strength and push the robot during training so the policy survives mismatch between simulation and reality.
6. **Teacher-student / privileged learning:** train a policy using information real sensors lack, then distil it into one that uses only real sensors. Related ideas: RMA (adaptation from history), observation history.
7. **Sim-to-real gap:** the simulator is never perfect. Randomization, history and (later) real-data fine-tuning address it. Our project stays in simulation, and the "sim-to-sim" stretch phase tests the gap cheaply.
8. **Gait:** a regular footfall pattern (trot, bound, gallop). At higher speeds the policy usually shifts gait. Reward terms such as feet air time influence this.

**Check yourself:** name two ways a policy could "cheat" a velocity-tracking reward, and one reward term that would discourage each.

---

## 7. Tools and ROS 2: do we need it?

- **Training and evaluation: no ROS 2.** Everything runs inside Python/JAX/MuJoCo. ROS 2 would only slow it.
- **Where ROS 2 would appear:** deployment. A real robot runs the policy as a node: subscribe to IMU and joint states and the command, publish joint targets at a fixed rate. That is the same pattern as your F1 control node, and the policy is just a small neural network in place of MPC.
- **A good optional stretch,** because it joins this project to your CV: wrap the trained policy in a ROS 2 node with a velocity command topic and a safety gate in front, then test it against a simulated Go1. Do this only after the main results.
- **Not needed:** Gazebo, Isaac Lab (see our earlier decision: heavy on 8 GB, hard on WSL2, huge downloads at your connection speed).

---

## 8. How we evaluate (your ablation method)

Metrics per run, averaged over several seeds:
- **Maximum stable speed** the robot can hold.
- **Tracking error** (commanded vs. real velocity), per speed range.
- **Fall rate.**
- **Cost of transport:** energy used per metre.

Rules:
- Write hypotheses *before* the runs (pre-registration).
- Use ≥ 5 seeds, because RL results vary a lot from seed to seed.
- Keep a change only if the improvement is larger than 2 standard errors with **no** rise in fall rate.
- Report failed experiments, too.

---

## 9. Reading list (in this order)

Our downloaded papers and notes are in `research/papers/01_rl_locomotion/` and `research/notes/01_rl_locomotion.md`. Read the **abstract, figures and method** first, and skip derivations on a first pass.

1. **PPO** (Schulman et al., 2017): the algorithm.
2. **Learning to Walk in Minutes Using Massively Parallel Deep RL** (Rudin et al., 2021): our whole recipe.
3. **Learning Agile and Dynamic Motor Skills for Legged Robots** (Hwangbo et al., 2019): first strong sim-to-real quadruped result.
4. **RMA: Rapid Motor Adaptation** (Kumar et al., 2021): adapting to unseen terrain.
5. **Rapid Locomotion via RL** (Margolis et al., 2022): fast running; closest to our goal.
6. **Walk These Ways** (Margolis & Agrawal, 2022): controllable gaits.
7. **MuJoCo Playground** (2025): the framework.

**Questions to keep asking of every paper:** What is the observation? What is the action? What is the reward? How long did it train, on what hardware? How was it evaluated, with how many seeds?

---

## 10. What to do after the smoke test

Open the TensorBoard curves and the video, then answer:
1. Did reward go up? By how much?
2. Does the robot move, or stand still, or fall? What does that tell you about the reward?
3. How many steps per second did training achieve?
4. How long would the full 200M-step run take at that rate?

These four numbers decide our plan for Phase 1.
