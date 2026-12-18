# Robot Learning, Explained for a Classical Roboticist

**Audience:** someone who already knows ROS 2, EKF, GraphSLAM/GTSAM, MPC and pure pursuit (Formula Student driverless), and has used transformers and LLM agents. You know the vocabulary of estimation and control. This guide maps robot learning onto what you already know.

**The big idea:** classical robotics *writes down* models (dynamics, sensor noise, cost functions) and solves for actions. Robot learning *fits* some or all of those pieces from data or simulation. Each of the seven fields below replaces a different block of your stack with a network:

| Your classical block | Learned replacement | Field |
|---|---|---|
| Hand-tuned low-level controller / gait | RL policy trained in sim | 1 |
| Hand-written task logic + motion planner | Policy cloned from demonstrations | 2 |
| Whole stack, per task | One big pretrained policy for many tasks | 3 |
| Mission planner / behavior tree | LLM/VLM that plans and calls skills | 4 |
| Vehicle/process model in your EKF/MPC | Learned dynamics model ("world model") | 5 |
| Costmap, planner, sometimes the full driving stack | Learned costmaps, end-to-end driving, RL racing | 6 |
| Rosbags, Gazebo, test track days | Datasets, GPU simulators, benchmarks | 7 |

---

## 1. Reinforcement Learning for Locomotion and Sim-to-Real

### Core intuition
MPC solves an optimization *online* every control cycle using a model. RL solves the optimization *offline*, across millions of simulated trials, and bakes the answer into a neural network that just runs a forward pass at 50 to 1000 Hz. Think of it as "amortized MPC": you pay the cost once in training, then inference is cheap. The reward function plays the role of your MPC cost function, and you tune it about as painfully.

The catch is the reality gap: the simulator is wrong (friction, motor latency, mass). Sim-to-real is the set of tricks that make a policy robust to that wrongness, much like you'd inflate the process noise Q in an EKF so the filter doesn't trust a bad model too much.

### Typical pipeline
1. **Build the sim:** robot URDF/MJCF in Isaac Lab, MuJoCo/MJX or Genesis. Thousands of robots in parallel on one GPU.
2. **Define observations:** joint positions/velocities, IMU, previous action, velocity command. Actions are usually joint position targets fed to a PD controller (so the network doesn't do torque control directly).
3. **Write the reward:** track commanded velocity (+), penalize torque, joint acceleration, foot slip, falling (-). Dozens of terms with weights.
4. **Domain randomization:** each episode, randomize friction, payload, motor strength, latency, terrain, sensor noise, and push the robot.
5. **Train with PPO** for ~10^9 environment steps (often under an hour on one GPU for a quadruped).
6. **Teacher-student distillation:** the teacher sees privileged info (true friction, terrain heightmap); a student with only onboard sensors learns to imitate it, implicitly estimating the hidden parameters from history (like a learned observer).
7. **Deploy:** export to ONNX/TorchScript, run in a ROS 2 node or on the robot's embedded computer, iterate on reward and randomization.

### Glossary
- **Policy π(a|s):** the controller; maps observation to action.
- **Reward / return:** per-step score / discounted sum of rewards.
- **PPO (Proximal Policy Optimization):** the workhorse on-policy algorithm. Collects batches of rollouts, updates the policy with a clipped objective so it doesn't change too much per step. Stable, parallelizes well.
- **SAC:** off-policy, sample-efficient alternative; more common for real-world or manipulation RL.
- **Value function / critic:** network estimating expected future return; used to reduce variance of the policy update. **Asymmetric actor-critic:** critic gets privileged sim state, actor doesn't.
- **Domain randomization:** train across a distribution of simulators so reality looks like "just another sample."
- **System identification:** measure real parameters (motor model, latency) to narrow that distribution; often learned actuator networks.
- **Teacher-student / privileged learning:** see step 6.
- **Curriculum:** start on flat ground, gradually increase terrain difficulty.
- **Sim-to-real gap:** performance drop from sim to hardware.

### What good results look like
A quadruped (ANYmal, Unitree Go2) or humanoid (Unitree G1/H1) walking zero-shot outdoors over stairs, grass and gravel, recovering from kicks, with the same policy that was trained purely in sim. State of the art (2025–2026): humanoid whole-body control, parkour, and motion tracking of human mocap (dancing, martial arts) on Unitree G1-class robots. A sim number alone (e.g. "reward 35") is meaningless; hardware success rate and robustness tests are what count.

### Compute
- **Laptop (CPU / small GPU):** MuJoCo classic control, toy quadruped in MJX, learning the PPO loop. Fine.
- **Single consumer GPU (RTX 3090/4090, 24 GB):** full quadruped locomotion in Isaac Lab in 20 to 60 minutes. Humanoid walking in a few hours. This is the sweet spot for a student.
- **Multi-GPU:** large humanoid motion-tracking or multi-skill policies, big sweeps.

---

## 2. Manipulation via Imitation Learning and Diffusion Policies

### Core intuition
For manipulation, rewards are hard to write ("fold the shirt nicely") and contact is hard to simulate. So instead you **demonstrate** the task (teleoperation) and train a network to copy you: supervised learning from observation to action. This is **behavior cloning (BC)**. It's like recording a human driver on your car and training a regressor from camera image to steering angle, which is exactly what early end-to-end driving did.

Two problems arise. First, **multimodality**: if half your demos go left around an obstacle and half go right, a mean-squared-error regressor averages them and drives into it. Second, **compounding error**: small mistakes lead to states never seen in demos. Diffusion policies and action chunking address these.

### Typical pipeline
1. **Teleoperation setup:** leader-follower arms (ALOHA, SO-100/SO-101 from LeRobot), VR headset, or a handheld gripper (UMI).
2. **Collect 50 to 200 demonstrations** of one task with wrist + external cameras, joint states, gripper. Save as a LeRobot dataset (or HDF5/rosbag).
3. **Train a policy:** ACT (Action Chunking Transformer) or Diffusion Policy. Input: last 1–2 images + proprioception. Output: a chunk of the next ~16–100 actions.
4. **Deploy:** execute the chunk (or part of it), re-plan, repeat at ~10–50 Hz.
5. **Evaluate:** 20+ real trials, report success rate; add demos for failure modes (DAgger-style correction).

### Glossary
- **Behavior cloning:** supervised imitation of expert actions.
- **Covariate shift / compounding error:** the policy drifts into states not in the training data.
- **DAgger:** have the expert label the states the policy actually visits, then retrain.
- **Action chunking:** predict a sequence of future actions at once, executed open-loop for a short horizon. Reduces jitter and compounding error, similar to executing the first part of an MPC horizon.
- **Temporal ensembling:** average overlapping chunk predictions for smoothness.
- **Diffusion policy:** generate actions by starting from Gaussian noise and iteratively denoising, conditioned on observations. Represents multimodal distributions (both "left" and "right") cleanly. Same math as image diffusion, applied to action trajectories.
- **Flow matching:** a faster, simpler cousin of diffusion (fewer denoising steps); used in π0.
- **Proprioception:** robot's own joint/gripper state.
- **Teleoperation:** human controlling the robot to produce demos.

### What good results look like
80–95% success on a single task (e.g. pick a cup and place it on a plate, insert a battery) with ~100 demos, robust to small position changes and distractors. Weak results: works only when objects are exactly where they were during demos. Bimanual deformable tasks (folding cloth, tying shoelaces) are the impressive frontier.

### Compute
- **Laptop:** run inference, train tiny policies on sim datasets (PushT).
- **Single GPU (12–24 GB):** ACT or Diffusion Policy on one real task in a few hours. Very accessible; a full LeRobot SO-101 setup costs a few hundred euros.
- **Cluster:** only needed when you scale to many tasks, which leads to field 3.

---

## 3. Vision-Language-Action Models (VLAs) and Robot Foundation Models

### Core intuition
Field 2 trains one specialist per task. VLAs are the "GPT moment" attempt: take a pretrained vision-language model (which already knows what a "red mug" is), add an action output, and train on hundreds of thousands of robot episodes from many robots. You then give it a camera image and a text instruction ("put the banana in the bowl") and it outputs actions. Analogy from your recommender internship: pretrain a big model on everyone's data, then fine-tune for a specific user or domain.

### Typical pipeline
1. **Start from a VLM backbone** (e.g. PaliGemma, Qwen-VL, Llama-based) pretrained on internet images and text.
2. **Add an action head:** either discretize actions into tokens (RT-2, OpenVLA: 256 bins per dimension, output like words) or attach a continuous action expert using diffusion/flow matching (π0, π0.5, GR00T N1.x, SmolVLA).
3. **Pretrain on cross-embodiment robot data:** Open X-Embodiment (1M+ episodes, 22 robot types), DROID, and large private datasets.
4. **Fine-tune on your robot:** collect ~50–500 demos, fine-tune with LoRA or full fine-tuning.
5. **Deploy:** model runs on a GPU (often off-board), outputs action chunks; sometimes a high-level "System 2" VLM reasons slowly while a fast "System 1" action module runs at high rate.

### Glossary
- **VLA:** Vision-Language-Action model.
- **Tokenization (of actions):** converting continuous actions into discrete tokens; e.g. uniform binning, or FAST (frequency-space compression of action chunks, from Physical Intelligence) which tokenizes much more efficiently.
- **Cross-embodiment:** training one model on data from different robots (different arms, grippers, mobile bases).
- **LoRA (Low-Rank Adaptation):** fine-tune by learning small low-rank update matrices instead of all weights; cuts memory drastically. Same as in LLM fine-tuning.
- **Action expert:** separate smaller transformer that produces continuous actions, attending to the VLM's features.
- **Generalist policy:** one model, many tasks, follows language instructions.
- **Zero-shot vs. few-shot:** works with no new data vs. with a handful of demos.
- **Dual-system (System 1/System 2):** slow reasoning + fast control (Figure Helix, GR00T N1).

### What good results look like
Following novel instructions with unseen objects in unseen rooms ("open-world generalization", π0.5's headline was cleaning new homes). Performance is measured as success rate over many tasks and scenes, ideally in third-party evaluations. Honest status as of late 2025/2026: impressive demos, but zero-shot reliability on a new robot is still low; fine-tuning on your own data remains necessary. Open models to know: OpenVLA / OpenVLA-OFT, π0 / π0.5 (openpi), SmolVLA (LeRobot), NVIDIA GR00T N1.x, Gemini Robotics (closed, with an on-device variant).

### Compute
- **Laptop:** not for training. SmolVLA (~450M params) can run inference on decent hardware.
- **Single GPU (24 GB):** LoRA fine-tuning of OpenVLA (7B) or π0 (~3B) is possible; full fine-tune wants 40–80 GB (A100/H100).
- **Cluster:** pretraining is hundreds to thousands of GPUs over weeks. Not student territory; you consume these models.

---

## 4. VLMs/LLMs for Robotics and Embodied Agents

### Core intuition
This is closest to your LLM-agent internship. The LLM doesn't output motor commands; it sits at the **mission planner / behavior tree** level and calls tools. The tools are robot skills: `navigate_to(x)`, `pick(obj)`, `detect("traffic cone")`. Analogy: your FS state machine (inspection, acceleration, skidpad, autocross) written by hand, versus an LLM that reads the situation and decides which state and parameters to use. Classical planners, SLAM and controllers still do the real-time work underneath.

### Typical pipeline
1. **Perception to text/structure:** open-vocabulary detectors (Grounding DINO, OWL-ViT, SAM 2) or a VLM describes the scene; build a scene graph or semantic map.
2. **Planning:** LLM receives the goal + scene description + available skills, outputs a plan or code (Code-as-Policies style), often in a loop with feedback ("pick failed, object slipped").
3. **Grounding:** check feasibility with affordance or value functions (SayCan multiplies the LLM's preference by a learned "can I actually do this here" score).
4. **Execution:** skills are classical (Nav2, MoveIt) or learned policies (fields 1–3).
5. **Verification:** VLM checks success from images; replans if needed.

### Glossary
- **Grounding:** connecting language symbols to real perception and actions.
- **Affordance:** what actions an object/location allows.
- **Open-vocabulary perception:** detect any object by text prompt, not a fixed class list.
- **Scene graph / 3D semantic map:** objects + relations attached to your SLAM map (ConceptGraphs, HOV-SG).
- **Code-as-Policies:** LLM writes Python that calls robot APIs.
- **Embodied agent:** an agent acting in a physical or simulated 3D environment (Habitat, AI2-THOR, BEHAVIOR).
- **Embodied reasoning:** spatial and physical understanding by VLMs (pointing, trajectory sketching), e.g. Gemini Robotics-ER.

### What good results look like
Long-horizon tasks from vague instructions ("I spilled my drink, help") decomposed correctly, with recovery from failures, in real homes/labs. Benchmarks: task success on ALFRED, BEHAVIOR, EmbodiedBench-style suites; real-world: % of multi-step tasks completed. Main failure: hallucinated plans and poor spatial reasoning.

### Compute
- **Laptop:** fully doable via API calls (GPT/Claude/Gemini) + ROS 2. Your easiest entry point.
- **Single GPU:** run local open VLMs (Qwen-VL 7B quantized), fine-tune with LoRA.
- **Cluster:** only for training new embodied foundation models.

---

## 5. World Models

### Core intuition
You already use a world model: the vehicle model in your EKF prediction step and your MPC is `x_{t+1} = f(x_t, u_t)`. A learned world model fits `f` from data, usually in a **latent space** rather than physical states, because the input is raw images. Once you have it, you can (a) train a policy inside its "dream" without touching the real robot (Dreamer), (b) plan through it like MPC (TD-MPC, sampling-based planning), or (c) use it as a learned simulator to generate training data or evaluate policies (video world models like NVIDIA Cosmos, Genie 3, 1X's world model).

### Typical pipeline (Dreamer-style)
1. **Collect experience** (real or sim).
2. **Encoder** compresses image + state into latent z_t (like a learned state estimate).
3. **Latent dynamics** predicts z_{t+1} from (z_t, a_t); also predict reward and episode termination. Train by reconstructing observations / predicting future latents.
4. **Imagine:** roll out thousands of trajectories inside the model, train actor-critic on imagined returns.
5. **Act in the real environment, collect more data, repeat.**

Video-model pipeline: pretrain a large video diffusion/autoregressive transformer on huge video corpora, condition on actions, then use it to generate synthetic scenarios (e.g. rare driving events) or to score policies.

### Glossary
- **Latent dynamics / latent state:** compact learned state, the counterpart of your EKF state vector but not hand-defined.
- **RSSM:** Recurrent State-Space Model used in Dreamer; combines deterministic recurrent and stochastic latent parts (very Kalman-filter-like in spirit).
- **Model-based RL:** RL that learns and uses a dynamics model.
- **Imagination / dreaming:** training on rollouts generated by the model.
- **JEPA:** predict future embeddings rather than pixels (LeCun's line, V-JEPA 2 used for robot planning).
- **Model exploitation / compounding model error:** the policy finds the model's mistakes; long rollouts drift.
- **Action-conditioned video model:** generates future frames given actions; a neural simulator.

### What good results look like
Dreamer-class agents matching model-free RL with 10–100x fewer environment steps; DreamerV3 solving many domains with fixed hyperparameters. For video world models: physically consistent multi-second rollouts that respond correctly to actions, and policy-evaluation scores in the model that correlate with real-world success. Pretty video alone is not enough.

### Compute
- **Laptop/one GPU:** DreamerV3 / TD-MPC2 on DMControl or small tasks, hours to a day.
- **Multi-GPU:** world models on real robot data.
- **Cluster:** foundation video world models (Cosmos, Genie) need thousands of GPUs; you use their released checkpoints and post-train.

---

## 6. Learned Navigation, Cost Maps, Autonomous Driving and Racing

### Core intuition
This is your home turf. Three levels of learning creep into the stack:
- **Learned perception for mapping:** a learned costmap is like your cone map's traversability layer, but predicted by a network from camera/LiDAR (e.g. off-road traversability learned from where the vehicle drove and how bumpy it was: self-supervised).
- **Learned components inside a classical loop:** learned tire/residual dynamics feeding your MPC, learned cost terms (inverse RL), learned motion prediction of other agents.
- **End-to-end:** sensors in, trajectory or controls out (UniAD, Tesla FSD v12+, Wayve). The modern middle ground outputs a **trajectory** that a classical controller (your pure pursuit/MPC) tracks.

For racing: RL has reached superhuman level in sim (Sony's GT Sophy in Gran Turismo) and in drone racing in reality (UZH's Swift beat human champions). For full-scale cars, A2RL and Indy Autonomous Challenge teams still lean heavily on classical MPC + learned components. Roboracer (formerly F1TENTH) is the main testbed for learned racing on small cars.

### Typical pipeline (learned trajectory planner)
1. **Data:** logs of perception output (cone positions, track boundaries) + driven trajectories, or simulated rollouts.
2. **Representation:** bird's-eye-view (BEV) grid or vectorized map (list of cones/lanes as tokens).
3. **Model:** transformer or CNN predicts future waypoints (or a costmap you plan over).
4. **Safety layer:** classical checks (track bounds, friction circle), MPC tracks the trajectory.
5. **Closed-loop evaluation** in sim (CARLA, nuPlan/NAVSIM, your FS sim) before track testing.

RL racing variant: train in sim with a vehicle model + randomized tire parameters, reward progress along track minus collisions, deploy with a safety filter.

### Glossary
- **BEV (bird's-eye view):** top-down feature grid fused from multiple cameras/LiDAR.
- **Traversability / learned costmap:** network-predicted cost per grid cell.
- **Self-supervised labels:** labels generated automatically from the robot's own experience (where it drove, IMU vibration).
- **Inverse RL:** infer the cost function from expert driving.
- **Residual model / residual policy:** learn only the correction on top of a physics model or classical controller. Very practical for FS.
- **Open-loop vs closed-loop evaluation:** comparing predicted trajectories to logs (open, misleading) vs. actually driving in sim (closed, what matters).
- **Safety filter / control barrier function:** guarantees constraints around a learned policy.
- **Occupancy networks:** predict 3D occupancy instead of object boxes.

### What good results look like
Closed-loop: fewer collisions and infractions, higher route completion (CARLA driving score, NAVSIM PDMS). For racing: lap time vs. your MPC baseline *and* consistency across tire/track variation. For learned costmaps: fewer interventions off-road. A learned component that's 2% faster but occasionally hits a cone is a regression in Formula Student.

### Compute
- **Laptop:** Roboracer gym, small RL racing agents, residual dynamics models on your logs.
- **Single GPU:** RL racing in a GPU-parallel vehicle sim, BEV perception models, NAVSIM baselines.
- **Cluster:** industry end-to-end driving models trained on millions of hours of fleet data.

---

## 7. Data, Simulation and Evaluation Infrastructure

### Core intuition
In robot learning, the bottleneck is not the algorithm but data and evaluation. This field is the "DevOps" of robot learning: the equivalent of your rosbag pipeline, Gazebo/FSSIM setup and test day protocol, scaled up. Language models have the internet; robots have no free internet of actions, so people build teleop fleets, GPU simulators, synthetic data generators, and standard datasets.

### Typical pipeline
1. **Collection:** teleop rigs, UMI handheld grippers, human videos (egocentric), sim with scripted or RL experts.
2. **Format & storage:** standardized datasets (LeRobot format on Hugging Face, RLDS for Open X-Embodiment), with episodes, cameras, states, actions, language annotations.
3. **Augmentation & synthesis:** MimicGen-style automatic demo multiplication, generative augmentation of backgrounds, world-model-generated data.
4. **Simulation:** GPU-parallel physics (Isaac Lab/Isaac Sim, MuJoCo + MJX/MuJoCo Playground, Genesis, ManiSkill3) with photorealistic rendering or Gaussian-splat reconstructions of real scenes (real-to-sim).
5. **Evaluation:** benchmark suites (LIBERO, SimplerEnv, RoboCasa, CALVIN for manipulation; nuPlan/NAVSIM/CARLA for driving) plus real-world A/B trials with statistics.

### Glossary
- **Episode / trajectory:** one demonstration or rollout.
- **RLDS / LeRobotDataset:** standard episode formats.
- **Real-to-sim:** reconstruct real scenes (often with Gaussian splatting) for evaluation or training.
- **Synthetic data:** generated by sim or generative models.
- **Benchmark saturation:** models hit ~95%+ on a benchmark (e.g. LIBERO), so it stops discriminating.
- **Sim-real correlation:** does a sim benchmark rank policies the same way the real world does? (SimplerEnv's main claim.)
- **Real-world eval protocols:** fixed object positions, blind A/B, many trials, confidence intervals; shared physical evaluation efforts like RoboArena.

### What good results look like
Datasets that measurably improve downstream policies; simulators fast enough for 10^5+ steps/s per GPU with transfer to real; benchmarks whose rankings correlate with real performance. Red flags in papers: 10 real trials, no baseline, only cherry-picked videos.

### Compute
- **Laptop:** dataset tooling, LeRobot visualization, MuJoCo.
- **Single RTX GPU:** Isaac Lab, ManiSkill3, rendering-heavy sim.
- **Cluster:** large-scale synthetic data generation, training on 100k+ episode datasets.

---

## How the Fields Connect

Think of it as one stack:

- **Infrastructure (7)** feeds everything: sim for RL (1), datasets for imitation (2) and VLAs (3), benchmarks for all.
- **RL (1)** and **imitation (2)** are the two basic ways to obtain a policy: optimize a reward vs. copy an expert. They are increasingly combined: pretrain by imitation, fine-tune with RL (as in LLMs: pretraining then RLHF). π*0.6-style "RL from experience" on VLAs is this pattern.
- **VLAs (3)** are imitation learning (2) scaled up with a VLM backbone, using diffusion/flow heads and action chunking straight out of field 2.
- **LLM/VLM agents (4)** sit above, calling skills from 1–3; the boundary with 3 is blurring (dual-system VLAs are literally a VLM planner and an action policy in one model).
- **World models (5)** are the learned version of the simulator in (7) and the dynamics model in your MPC; they generate data for (2)/(3), train policies for (1), and evaluate everything.
- **Driving and racing (6)** is the oldest application of all of these: BC for end-to-end driving, RL for racing, world models for scenario generation, VLMs for reasoning about rare events.

The recurring pattern is the same as your classical stack: **estimate state, predict, decide, act, check**. Learning replaces whichever block is too hard to hand-model.

---

## Learning Path (from what you already know)

1. **Field 6 first, inside your FS stack (weeks 1–4).** Train a residual dynamics model on your car logs and plug it into your MPC; then train an RL racing agent in a simple sim (Roboracer gym or your own kinematic/dynamic bicycle model in JAX/PyTorch) and compare lap times with pure pursuit. Teaches RL basics with zero new domain knowledge.
2. **Field 1 (weeks 4–8).** Work through Isaac Lab or MuJoCo Playground locomotion examples; read the "Learning to Walk in Minutes" (Rudin et al.) and RMA/teacher-student papers. Learn PPO properly (CleanRL single-file implementation).
3. **Field 5 (weeks 8–10).** Bridge from your EKF/MPC: read DreamerV3 and TD-MPC2. Notice how RSSM resembles a Kalman filter with learned matrices.
4. **Field 2 (weeks 10–14).** Hugging Face LeRobot tutorials: train ACT and Diffusion Policy on sim datasets, ideally on an SO-101 arm.
5. **Field 4 (in parallel, any time).** Reuse your LLM-agent experience: wrap ROS 2 actions as tools for an LLM, add an open-vocabulary detector.
6. **Field 3 (weeks 14+).** Fine-tune SmolVLA or π0 with LoRA on your LeRobot data; compare to your ACT baseline.
7. **Field 7 (throughout).** Every project above forces you to learn data formats, sim and honest evaluation. Practice reporting success rates with confidence intervals and closed-loop metrics.

**Rule of thumb on hardware (your setup: RTX 4060 8 GB + ~$27 cloud):** the 4060 handles locomotion RL with ~2048 envs, Diffusion Policy/ACT/DP3, TD-MPC2/Dreamer on small tasks, learned costmaps on frozen features, residual-RL-on-MPC, and SmolVLA (450M) fine-tuning. 7B VLAs (OpenVLA) only run 4-bit inference locally; their LoRA fine-tuning needs ~1–2 short cloud A100 runs, which the budget covers once or twice. Foundation-model pretraining is out of reach. (The 24 GB figures above describe a typical lab GPU, not yours.)
