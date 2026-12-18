# 07. Curriculum, running fast, and domain randomisation

Created 2026-12-07 · Prerequisite: `06_reward_design.md` · Next: `08_parallel_sim_and_jax.md` (planned)
Source: `go1/joystick.py` (`sample_command`), `go1/randomize.py`; experiments from `../journal/2026-12-06_environment-setup-and-first-smoke-test.md` (**single seed, flat ground**). Gait and animal-locomotion background is general knowledge, *unverified* here.

---

## 1. Commands: exactly how they are drawn

```python
y = uniform(-a, +a, 3)          # a = [1.5, 0.8, 1.2]   -> candidate (vx, vy, wz)
z = bernoulli(b, 3)             # b = [0.9, 0.25, 0.5]  -> chance the candidate is non-zero
w = bernoulli(0.5, 3)           # coin flip per axis    -> change this axis at all?
new = old - w * (old - y * z)
```

- **a** = maximum size per axis. **b** = probability that a *new* value is non-zero.
- Each axis changes with probability ½; otherwise it keeps its old value.
- The next change comes after a random time with **mean 5 s** (exponential distribution).

So widening `a[0]` from 1.5 to 3.5 also **thins out** the slow commands: the share of new non-zero vx values with |vx| ≤ 1.5 drops from 100 % to 1.5/3.5 = **43 %**.

---

## 2. Why a curriculum

> **curriculum**: present easy tasks first and make them harder as the learner succeeds.

From file 06: a robot far from the commanded speed gets almost no signal, and standing pays well. If most commands are out of reach, "stand" is the best policy.

> **Analogy.** You did not tune the FS controller at 20 m/s on day one. You raised speed as tracking held.

---

## 3. Our three experiments

Baseline: stock range 1.5, 206M steps. It tracks up to about **2.5 m/s** (2.37 achieved, 0 % falls) although it was trained to 1.5; at 3.5 it stops.

| Run | Change | Result |
|---|---|---|
| **A** | range 4.0 from scratch | learnt to turn and stand; **0.00 m/s** for every forward command from 1.0 up |
| **B** | warm start from baseline, range 3.5, +100M | ramped: 1.95, 2.43, 2.91, 3.40, 3.85 m/s at commands 2.0–4.0. From standstill: cannot start at ≥2 m/s |
| **C** | B + σ = 1.0 | not adopted (file 06) |

> **warm start**: begin training from an already trained network instead of random numbers. Here policy, value and observation-normaliser were restored; the optimiser started fresh.

### 3.1 The lesson about evaluation

B was first reported as **failed**: tested by jumping straight to the full command from standstill, it stood still. With the command **ramped over 3 s**, it was the best runner we had.

```text
 step test:  0 ──┐ 3.0          "can it start into this speed?"
 ramp test:  0 ╱╱╱ 3.0          "can it hold this speed?"
```

Same policy, two questions, opposite answers. **Report both**, as you would a step response and a ramp response of a controller. And test the test before believing a negative result.

### 3.2 What we may not claim yet

B has **103M more training steps** than the baseline. Its higher speed (and better payload handling) may come from the extra training rather than the wider range. The missing control run is: *baseline continued 100M steps with the stock range*.

---

## 4. Curriculum designs

| Design | How | Effort |
|---|---|---|
| Staged warm starts | train 1.5, then 2.5, then 3.5, each from the previous | low: only command-line changes |
| Automatic | widen `a[0]` when tracking at the current limit passes a threshold | medium: env code |
| Per-bin adaptive | sample speed bins more as their neighbours are mastered (Grid Adaptive, in Rapid Locomotion, file 11) | higher |

Sketch of the automatic rule:

```text
 if mean tracking reward for commands near the limit > 0.8:   limit += 0.25 m/s
 keep a share of slow commands, so old skills are not forgotten
 evaluate the standstill start separately
```

---

## 5. The physics of running fast

`speed = stride length × stride frequency`. For 3 m/s at 3 strides per second, each stride covers 1 m.

> **gait**: the pattern of which feet touch the ground when.

```text
 trot    diagonal pairs together:   FR+RL │ FL+RR
 pace    same-side pairs:           FR+RR │ FL+RL
 bound   front pair, then rear:     FR+FL │ RR+RL
 gallop  four separate beats, with a moment fully airborne
```

Animals change gait as speed rises. **We have not measured which gait our policies use**; plotting foot contacts against time is a good next diagnostic.

### 5.1 Two motor limits, only one simulated

| Joint | Torque limit (N·m), **enforced** | Speed limit (rad/s, URDF), **not enforced** |
|---|---|---|
| hip | 23.7 | 30.1 |
| thigh | 23.7 | 30.1 |
| calf | 35.55 | 20.06 |

| Policy and command | control steps beyond the speed limit |
|---|---|
| baseline, 2.0 m/s | 0 % |
| baseline, 2.5 m/s | 3 % |
| B, 3.0 m/s | 13 % (99th percentile 1.28× the limit) |
| B, 4.0 m/s | 23 % (1.54×) |

> **This is the most important caveat of the project.** Speeds above about **2.5 m/s** use joint speeds the real Go1 cannot produce. They are simulation results, not hardware claims. An honest report says so, or enforces the limit (a penalty, or better a motor model).

### 5.2 Cost of transport

`CoT = power / (mass × g × speed)`: energy per metre per unit weight; lower is better. Baseline: about 0.84 to 0.90 from 1.0 to 2.5 m/s, 1.05 at 3.0.

---

## 6. Domain randomisation

`go1/randomize.py` defines the variation:

| Quantity | Range |
|---|---|
| floor friction | 0.4 to 1.0 |
| joint friction loss | × 0.9 to 1.1 |
| armature (rotor inertia) | × 1.0 to 1.05 |
| torso centre of mass | ± 0.05 m |
| all link masses | × 0.9 to 1.1 |
| extra torso mass | −1 to +1 kg |
| joint zero position | ± 0.05 rad |

Separately, **pushes** (`pert_config`, velocity kicks of 0–3 m/s) are **off by default**, and sensor noise is **on**.

> **Defining randomisation is not the same as using it.** `--domain_randomization` defaults to **False** in `train_jax_ppo.py`, and the journal records that the smoke test and the baseline ran **without** it. The recorded commands for B do not add it either. So none of our results so far can be called randomised or robust to these variations.

Trade-off: more randomisation gives robustness, usually at some cost in top speed and training time.

**Payload test** (never trained with a load; one seed): at 2.5 m/s with 6 kg, the baseline failed in 82 % of cases and B in 9 %. Confounded by the extra steps (section 3.2).

---

### 6.1 Pushes and loads

Staying balanced under a push or a load is the job of the control layer (policy, its inputs, PD); no planner or SLAM is involved. It is only reliable if trained and tested.

| Goal | How |
|---|---|
| recover from pushes | `pert_config.enable` (off in all our logged runs) |
| carry weight | randomise mass and centre of mass, covering the real payload |
| infer what it cannot sense | observation history, or teacher-student (e.g. RMA) |

Limits: training cannot raise motor torque; the policy reacts only **after** a push; stairs usually need terrain sensing.

**Experiment to run:** same kicks on baseline and push-trained policy, compare fall rate against kick strength.

---

## 6.2 What fits in one night

**Measured** on the RTX 4060 laptop, 1024 envs: 206M steps in 29 min; 200M in 30 min; 100M in 16–21 min. Budget about 35 min per 200M run, so about 10 runs in 8 hours with margin. Stop Windows from sleeping (it paused one run for over an hour).

**Guesses, not measured** (per run, excluding writing and debugging the environment):

| Goal | Rough time |
|---|---|
| quadruped: push or payload robustness | 30–45 min |
| quadruped: get up after a fall; handstand | 30–90 min |
| quadruped: rough terrain, blind | 1–3 h |
| quadruped: fast running | 1–4 h, several tries |
| quadruped: dance tracking a script | 30–60 min, plus hours of setup |
| quadruped: gaps or stairs with vision | days |
| humanoid: walk, push recovery | 1–4 h |
| wheeled: reach a goal, avoid obstacles | 30 min–3 h |
| drone: hover; fly through gates | under 1 h; 1–4 h |

Camera input multiplies the cost and makes 8 GB tight.

**Suggested demo (proposal):** a Go1 that survives pushes and loads. Pushes, randomisation, and both, 2 seeds each, is about 3.5 h of training. Run the extra-steps control (section 3.2, file 10) before claiming anything about payload. First check with a short run that pushes and randomisation really switch on.

---

## 7. Towards reality without a robot

| Check | What it tells you |
|---|---|
| sim-to-sim (CPU MuJoCo, different settings) | dependence on simulator details |
| friction, payload, delay sweeps | where the policy breaks |
| remove velocity from the observation, or estimate it | whether it survives without the "free" sensor |
| joint-speed statistics | whether the motors could do it |

## 8. Suggested next runs (not yet agreed)
1. **Control:** baseline + 100M steps, stock range.
2. **Written pass rule** before training, e.g. at command V: ramp and step speeds, failure rate, tracking error, share of steps over the joint-speed limit.
3. **3 or more seeds** per setting (file 10).
4. Joint-speed penalty, then payload and friction randomisation.

## 9. Self-check
1. What do `a` and `b` control?
2. Why can widening the range from scratch fail completely?
3. What different questions do the step and ramp tests answer?
4. Why is 3.85 m/s not a hardware claim?
5. Why is B's improvement not yet attributable to the wider range?

<details><summary>Answers</summary>

1. `a`: maximum command per axis; `b`: chance a newly drawn value is non-zero.
2. Most commands are unreachable, give almost no tracking signal, and standing pays.
3. Starting into a speed vs holding it.
4. Joint speeds exceed the real motor limits, which the simulator does not enforce.
5. B also had 103M more training steps.
</details>
