# 04. RL core: the decision problem, return, value, advantage

Rewritten 2026-12-07 · Prerequisite: `03_math_and_nets.md` · Next: `05_ppo.md` (planned)
Source: `code/04_gridworld.py` and `code/04_learn_corridor.py` (run; outputs quoted); `locomotion_params.py`; `joystick.py`; Brax `ppo/losses.py` for time-limit handling.

---

## 1. What is new compared with file 03

In file 03 each action was scored on its own. Real control is **sequential**: an action changes the next state, and the payoff may arrive much later. That is the whole subject of this file.

```text
        action a_t
   ┌────────────────────┐
   │                    ▼
 policy            environment
   ▲                    │
   └── observation o_{t+1}, reward r_{t+1}, done
```

In code (`joystick.py`): `reset(rng) -> State` starts an episode; `step(state, action) -> State` returns the new observation, reward and done.

---

### 1.1 No dataset, but you still design the data

There is nothing to collect or label: the policy generates its own experience. You decide what that experience can contain.

| You design | It decides | Ranking analogy |
|---|---|---|
| observation | what the policy sees | feature engineering |
| reward | what counts as good | choice of label |
| commands | what it practises | which queries are in the data |
| randomisation, pushes | which conditions it meets | coverage, augmentation |
| episode end | when an attempt stops | |

### 1.2 Many robots, one pair of networks

All 1024 simulated robots share **one actor and one critic**: batched inference on a 1024 × 48 matrix. They differ in state, command and sampled action, and do not interact. Weights stay fixed while data is collected, then are updated from the pooled experience.

---

## 2. The Markov decision process (MDP)

> **MDP**: the formal description of such a problem: states S, actions A, transition probabilities P(s'|s,a), reward r, discount γ.

| Part | Corridor (section 3) | Go1 |
|---|---|---|
| S | cell 0..4 | positions and velocities of everything |
| A | left, right | 12 numbers in (−1, 1) |
| P | deterministic move | MuJoCo physics, plus random pushes and noise if enabled |
| r | +1 at goal | weighted terms × 0.02, clipped at 0 |
| γ | 0.9 | 0.97 |

### 2.1 The Markov property

> **Markov property**: the next state depends only on the current state and action, not on how you got there.

You know this from the EKF: the state vector must contain enough to predict forward. A pendulum's angle alone is not Markov; angle **and** rate are.

**Why does the Go1 observation contain the last action?** The reward penalises *change* in action (`action_rate`: `Σ(a_t − a_{t−1})²`). Without `a_{t−1}` in view, the policy could not know what it is being penalised for. Adding it to the observation restores the information.

> **partial observability**: the policy sees only part of the state. The Go1 policy gets 48 noisy numbers, with no position, no contact flags and no friction value. Formally a POMDP. Practical remedies: include history, add memory to the network, or help training with a better-informed critic (section 7).

---

## 3. Return and discount

```text
 corridor:  [START 0] [1] [2] [3] [4 GOAL +1]
```

> **trajectory / rollout**: the record o, a, r, o, a, r, ... of one run.
> **return** `G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + ...`

Always going right gives rewards 0,0,0,1, so `G_0 = 0.9³ = 0.729`. With one wasted step, `0.9⁴ = 0.656`. Discounting alone makes the agent prefer quick solutions.

| γ | horizon ≈ 1/(1−γ) | at 50 Hz |
|---|---|---|
| 0.9 | 10 steps | 0.2 s |
| **0.97 (ours)** | **33 steps** | **0.67 s** |
| 0.99 | 100 steps | 2 s |

> **Control view.** γ^t is a decaying exponential weighting, like evaluating a Laplace transform at a positive real s: here `γ = e^(−sΔt)`, so the time constant is about Δt/(1−γ) = 0.67 s. MPC instead cuts off sharply at N steps.

**Two scales to keep apart.** Tracking terms give at most `1.5 × 0.02 = 0.03` per step. Undiscounted over 1000 steps: **30** (what TensorBoard shows). Discounted: `0.03/(1−0.97) =` **1.0** (what the value network predicts).

---

## 4. Value, Q, advantage

| Quantity | The question it answers | Formula |
|---|---|---|
| reward r | how good was this one step? | given by the environment |
| return G | how good was everything afterwards, this time? | discounted sum |
| value V(s) | from here, how good is it **on average**? | E[G \| s] |
| Q(s,a) | and if I first do a? | E[G \| s, a] |
| advantage A(s,a) | is a better than my usual choice? | Q − V |

**Bellman equation** (deterministic case): `V(s) = r + γ V(s')`. It is the recursion of dynamic programming, the same idea behind LQR's Riccati recursion.

For "always right", backwards from the goal: V(3)=1, V(2)=0.9, V(1)=0.81, V(0)=0.729.

```text
 cell 3:  Q(right) = 1.000    Q(left) = 0.9 × V(2) = 0.810    A(left) = −0.190
 cell 2:  Q(right) = 0.900    Q(left) = 0.9 × V(1) = 0.729    A(left) = −0.171
```

(Script `04_gridworld.py` prints these.)

**Estimating advantage in practice.** We do not know V, so a second network learns it. The simplest estimate uses one step:

```text
 δ_t = r_{t+1} + γ V(s_{t+1}) − V(s_t)        "temporal-difference error"
```

Positive δ: things went better than predicted. This is an **innovation**, as in your Kalman filter: measurement minus prediction, used to correct. PPO blends many such δ's (GAE, file 05).

---

### 4.1 δ from zero

| Symbol | Plain meaning |
|---|---|
| step | one decision, every 0.02 s |
| r | points received for that step |
| V | the critic's **guess** of the points still to come |
| γ = 0.97 | a point one step later is worth 0.97 now |
| δ | the **surprise**: new estimate minus old estimate |

The critic expects 10. You take a step, get 1 point, and from the new place it expects 12:

```text
 δ = 1 + 0.97 × 12 − 10 = +2.64     better than expected
```

You stumble instead: 0 points, and it now expects 5:

```text
 δ = 0 + 0.97 × 5 − 10 = −5.15      worse than expected
```

(Round numbers for clarity. Real discounted values here are around 1, section 3.)

δ judges one step only. A fall is often caused several steps earlier, so file 05 passes later surprises backwards (GAE).

---

> **Worked toys for this section:** `04b_policies_and_policy_gradient.md` section 13 (trajectory probability, J as a weighted average, V = Σπ·Q with numbers, and how r, G, V, Q, A link).

---

## 5. Credit assignment

> **credit assignment**: deciding which earlier actions caused a later outcome.

The robot falls at step 200. Which action was the mistake? Probably not the last one. Discounting gives a soft answer: an action k steps before an event is weighted by γ^k.

| Steps before the fall | Time | Weight 0.97^k |
|---|---|---|
| 1 | 20 ms | 0.97 |
| 10 | 0.2 s | 0.74 |
| 33 | 0.66 s | 0.37 |
| 50 | 1 s | 0.22 |

The value network helps: once it has learnt that "tilted 30° and rolling" is bad, the actions leading *into* that state get a negative advantage immediately, without waiting for the fall.

**A subtlety in our reward.** It is clipped at 0, so a fall earns no negative number. Its cost is the **future reward lost**: V of a fallen state is 0, while a healthy running state is worth up to about 1.

---

## 6. Policies and exploration

> **deterministic** policy: one action per observation. **stochastic**: a distribution over actions.

Ours is the tanh-Gaussian of file 03: `u ~ N(μ_θ(o), σ_θ(o)²)`, `a = tanh(u)`.

Why we care about **log π(a|o)**: it is the log-likelihood of the action actually taken, and its gradient is what moves the policy (file 03, section 5). PPO also compares it between the old and the new policy to limit the step size.

> **exploration vs exploitation**: trying new things vs using what already works.
> **entropy**: how spread out the action distribution is. For a Gaussian, `½ ln(2πeσ²)` per dimension. `entropy_cost = 0.01` pays a small bonus for staying spread, so σ does not collapse too early.

---

## 7. Actor and critic, and the asymmetry

> **actor**: the policy network. **critic**: the value network. Together: **actor-critic**.

```text
 TRAINING:  o (48) ───► actor ───► action
            privileged (123) ───► critic ───► V ───► advantage ───► improves actor
 AFTER:     o (48) ───► actor ───► action          (critic deleted)
```

The critic may see true values the robot cannot measure, because it is never deployed. It is the coach in the stands.

> **on-policy** (PPO): learn from data of the current policy, then discard it. **off-policy** (SAC, TD3): reuse old data from a replay buffer. PPO is wasteful with samples, which is fine when a GPU simulator makes them cheap.

---

## 8. Two ways an episode ends

| | **Termination** | **Truncation** |
|---|---|---|
| Cause | the robot fell (tilt > 90°) | 1000 steps reached |
| Is the future really zero? | **yes** | **no**, we just stopped watching |
| Treating V(next) | 0 | must not be taken as 0 |

> **Pause and predict.** If a time-out were treated like a fall, what would the critic learn?
> *(That perfectly good running states near step 1000 are worthless, although the policy cannot even see the step count. A Markov violation that adds noise.)*

What Brax does (`ppo/losses.py`, `compute_gae`):

```python
deltas = rewards + discount * (1 - termination) * values_t_plus_1 - values   # fall: no future
deltas *= (1 - truncation)                                                   # time-out: ignore this δ
```

A fall removes the future term. At a time-out the error is zeroed, so that step teaches nothing rather than something false.

---

## 9. Watch a policy learn

`code/04_learn_corridor.py`: one parameter θ_s per cell, `P(right) = σ(θ_s)`. After each episode, for each visited cell:

```python
adv = G - V[s]                          # better or worse than usual?
theta[s] += 0.5 * adv * (a - p)         # (a − p) is the gradient of log π for a two-way choice
V[s] += 0.1 * (G - V[s])                # the "critic": a running average
```

That is an actor-critic in four lines. Output:

| episode | P(right) in cells 0–3 | average steps to goal |
|---|---|---|
| 1 | 0.52, 0.58, 0.59, 0.51 | 54 |
| 10 | 0.68, 0.72, 0.78, 0.71 | 17.9 |
| 50 | 0.78, 0.87, 0.91, 0.85 | 5.9 |
| 200 | 0.90, 0.95, 0.95, 0.96 | 4.2 |
| 500 | 0.96, 0.98, 0.98, 0.99 | 4.0 (optimal) |

Nobody told it "go right". Try: remove the baseline (`adv = G`) and compare how fast it learns.

---

## 10. What you will see in training logs

| Log quantity | Meaning here | Healthy sign |
|---|---|---|
| episode reward | undiscounted sum, up to ~30 from tracking | rises, then flattens |
| episode length | steps before ending | climbs towards 1000 (fewer falls) |
| value loss | critic's prediction error | falls, with bumps |
| policy std σ | exploration | shrinks gradually |
| entropy loss | the spread bonus | changes smoothly |

Exact metric names depend on the training script; file 05 matches them to our logs.

## 11. What breaks

| Symptom | Likely cause |
|---|---|
| reward flat from the start | no learning signal (command too hard), file 07 |
| σ collapses early, reward stuck | too little entropy bonus |
| high reward, strange motion | reward hacking, file 06 |
| good in training, worse in video | training samples with noise; video uses the mean |

## 12. Self-check
1. Why is the last action part of the observation?
2. What is the return if the goal reward arrives on the 6th step, γ = 0.9?
3. δ is negative. What happens to the probability of that action?
4. Why must a time-out not be treated like a fall?
5. Which network exists after training?

<details><summary>Answers</summary>

1. The action-rate penalty depends on it; without it the problem is not Markov for the policy.
2. 0.9⁵ = 0.590.
3. It decreases.
4. The robot's future is not zero; the critic would learn false values.
5. Only the actor.
</details>

## 13. Glossary
actor · advantage · Bellman equation · credit assignment · critic · entropy · exploration · MDP · Markov property · on/off-policy · partial observability · Q-value · return · rollout / trajectory · temporal-difference error · termination · truncation · value
