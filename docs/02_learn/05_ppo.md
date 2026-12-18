# 05. PPO: how the 192,408 numbers get chosen

Created 2026-12-07, extended 2026-12-17 (sections 1.1, 1.2, 2.2, 3.1, 3.2, 4.2, 5.1, 5.2, 6.1, 9.1, 11 and 12 added from a Q&A session; the toy numbers in them are made up and hand-checked) · Prerequisites: `04_rl_core.md`, `04b_policies_and_policy_gradient.md` · Next: `06_reward_design.md`
Notation: the ratio is **ρ** here (Brax's `rho_s`); file 04b calls it r. Formulas are in code blocks so they render everywhere.
Source: Brax `training/agents/ppo/losses.py` and `train.py` (installed); our run log `logs/baseline_s0.log`; `code/05_ppo_toy.py` (run).
Paper: Schulman et al. 2017, `../research/papers/08_project_core/2017_ppo.pdf` (not re-read for this file; claims about the paper are *unverified*).

---

## 1. The problem PPO solves

File 03 gave the basic rule: make actions with positive advantage more likely.

```text
 ∇J = E[ A · ∇ log π(a|o) ]
```

Two weaknesses:
1. It is only valid **near the policy that collected the data**. Take a big step and the data no longer describes what the new policy does.
2. One bad large step can wreck the policy, which then collects bad data, and it may never recover.

**PPO** (Proximal Policy Optimization): reuse each batch for several updates, but **stop rewarding movement once the policy has moved far enough**. "Proximal" means "stay nearby".

> **Analogy.** You are tuning MPC weights from one lap of logs. Small changes are justified by that lap. Tripling a weight is not: the car would drive a different line, and the old log says nothing about it. This is a **trust region**.

---

## 1.1 Raw policy gradient (REINFORCE) vs PPO: what each part does

The **raw** baseline is the one built by hand in `04b_policies_and_policy_gradient.md`: one MLP for the mean μ, a standalone learned vector log σ, and **no critic**. PPO keeps the same Gaussian actor and adds parts around it.

| Component | Raw (REINFORCE) | PPO |
|---|---|---|
| Actor (μ network, σ) | picks actions; nudged toward good ones | same job |
| Baseline | batch-average return: "how runs go, overall" | the **critic** V(s): "how runs go **from this exact state**" |
| Advantage | G − mean(G): one noisy return minus one global average | **GAE**: blends one-step surprises; less noise; episodes can be cut short |
| Using the data | one gradient step, then discard | **many steps per batch** (ratio + clipping make that safe) |
| Step-size safety | none: only a small learning rate | **clipping**: an action's probability is pushed at most about ±30 % per batch |
| Exploration | whatever σ happens to be | **entropy bonus**: a small reward for not collapsing σ |
| Inference | μ | μ (through tanh in Brax); critic dropped |

Each PPO addition fixes one weakness of the raw version:

| Raw weakness | Cause | PPO fix |
|---|---|---|
| noisy | A comes from one random return | GAE |
| crude baseline | one number for every state | critic |
| needs whole episodes | G needs all future rewards | critic fills in the rest (20-step segments) |
| wasteful | one gradient step per batch | ratio + epochs × minibatches |
| fragile step size | a big step overshoots (toy: α = 0.1 sent μ₁ from 0.40 to about 1.02, past the 0.70 it was moving toward) | clipping |

```text
 RAW (REINFORCE)                          PPO
 ─────────────────────────────            ────────────────────────────────────────────
 loop:                                    loop:
   run full episodes with π_θ               run T steps with π_θ; store log π_old
   G_t = Σ γ^k r                            critic V; δ = r + γV(s') − V(s); A = GAE; normalise
   A_t = G_t − mean(G)                      repeat K epochs × M minibatches:
   L = −mean(log π · A)                       ρ = exp(log π − log π_old)
   ONE gradient step                          L = −mean(min(ρA, clip(ρ)A)) + c1·(V−target)² − c2·H
   discard data                               gradient step (Adam)
                                            discard data
```

---

## 1.2 Why PPO can reuse a batch, built up in steps

**Step 1: what the batch is.** Both algorithms first run the policy and collect a batch of rows `(s, a, log π_old, ...)`. The difference is how many times each learns from it:

| | Gradient steps per batch |
|---|---|
| raw | **1** |
| PPO (ours) | 4 epochs × 32 minibatches = **128** |

Collecting is the slow part, so PPO gets about 128 times more learning out of each collection.

**Step 2: why raw policy gradient must use the batch once.** The gradient formula is an average over actions sampled from the *current* policy:

```text
 ∇J = E_{a ~ π_θ} [ ∇log π_θ(a|s) · A ]
```

After one step the weights are θ₁ but the batch came from θ₀. The batch is **stale**: it describes a policy that no longer exists, so reusing it gives a biased gradient. This is what **on-policy** means. (Ranking analogy: logged data from yesterday's recommender cannot be treated as today's model's output.)

**Step 3: importance sampling, the standard fix.** You have samples from distribution *old* but want an average under *new*. Weight each sample by new/old:

```text
 E_new[f(a)] = E_old[ (p_new(a) / p_old(a)) · f(a) ]
```

Toy: two actions with payoffs L = 1 and R = 3.

```text
              P(L)   P(R)   true average payoff
 old policy   0.5    0.5    0.5×1 + 0.5×3 = 2.0
 new policy   0.2    0.8    0.2×1 + 0.8×3 = 2.6

 samples come only from the OLD policy; reweight each by new/old:
   L: 0.2/0.5 = 0.4  → 0.4 × 1 = 0.4
   R: 0.8/0.5 = 1.6  → 1.6 × 3 = 4.8
 average over old samples (half L, half R) = 0.5×0.4 + 0.5×4.8 = 2.6   ✔ correct
```

This is inverse propensity scoring, which you know from ranking on logged data.

**Step 4: apply it to the policy: that is the ratio.**

```text
 ρ_t = π_θ(a_t|s_t) / π_old(a_t|s_t)        objective:  E_old[ ρ_t · A_t ]
```

The batch stays usable while θ changes. **That is why log π_old is stored during the rollout**: it is the denominator. At the first step θ = old, so ρ = 1 and the gradient equals the raw one: nothing is lost.

**Step 5: why the ratio alone is not enough.** Importance sampling is accurate only while old and new are **close**:
- if ρ grows large (say 5), one sample dominates the average and the estimate becomes noisy;
- it corrects *which actions* are taken, but ignores that a changed policy would also visit *different states*. That error grows as the policy drifts.

So reuse is safe only while the policy stays near the one that collected the data. **Clipping enforces that.**

```text
 ratio      lets you reuse old data (corrects for drift)
 clipping   keeps the drift small, so the correction stays accurate
 together   many safe steps per batch
```

---

## 2. The loop

```text
 ┌─► 1. COLLECT   run the current policy in 1024 robots, 160 steps each
 │   2. JUDGE     critic predicts V; compute advantage for every step (GAE)
 │   3. IMPROVE   4 passes × 32 minibatches = 128 gradient steps (actor and critic)
 └── 4. DISCARD   throw the data away (on-policy), repeat 1260 times
```

## 2.1 The same loop, with what is and is not PPO

```text
┌─ ENVIRONMENT (not PPO) ───────────────────────────────────┐
│  command → simulator, 1024 robots ← PD ← joint targets    │
└──▲──────┬──────────────────┬───────────────────┬──────────┘
   │      │ 48 numbers       │ 123 numbers       │ reward
 action   ▼                  ▼                   │
   │  ┌───────┐          ┌────────┐              │
   └──┤ ACTOR │          │ CRITIC │              │
      └───────┘          └───┬────┘              │
                             │ value V           │
┌─ PPO ──────────────────────▼───────────────────▼──────────┐
│ 1. COLLECT  160 steps per robot, remember each action's   │
│             probability                                   │
│ 2. JUDGE    advantage from rewards and V        (GAE)     │
│ 3. LOSS     actor:   new/old probability × advantage,     │
│                      CLIPPED to 0.7–1.3                   │
│             critic:  (target − V)²                        │
│             bonus:   entropy (keep exploring)             │
│ 4. UPDATE   Adam, 128 small steps, both networks          │
│ 5. DISCARD  the data, go back to 1       (1260 times)     │
└───────────────────────────────────────────────────────────┘
```

| Part | PPO? | Could be swapped for |
|---|---|---|
| Simulator, robot, reward, PD | no, this is the task | another robot or task |
| Actor and critic | shared by actor-critic methods | other network shapes |
| Advantage (GAE) | used by PPO and others | other estimates |
| **Clipped loss, several passes, discard** | **yes** | SAC or TD3, which reuse old data |

### 2.2 The action during training in our run: μ + σ·ε, then tanh

Checked in `brax/training/distribution.py`:

```text
 x = μ + σ · ε          ε ~ N(0, 1)        (_NormalDistribution.sample, line 102)
 a = tanh(x)                                (postprocess, TanhBijector)
 motor target = DEFAULT_POSE + 0.5 · a
```

- The random part is still ε, from a random number generator. Nothing random is trained.
- tanh comes **after** the noise: the noise is added in the unbounded space, then tanh bounds the action to (−1, 1) (x = 3 becomes a ≈ 0.995).
- The **stored and scored sample is x, not a**. Brax keeps the pre-tanh value as `raw_action`; log π is computed on it, minus a correction for the tanh squash (`forward_log_det_jacobian`, line 78). The ratio ρ uses this log-probability.
- At inference there is no noise: Brax's `mode()` returns tanh(μ). I confirmed `mode()` exists but did not trace which function our evaluation scripts call.

---

## 3. Step 2: GAE (generalised advantage estimation)

From file 04, the one-step surprise:

```text
 δ_t = r_t + γ V(s_{t+1}) − V(s_t)
```

Using δ alone trusts the critic completely. Using the full observed return trusts it not at all, but is very noisy. GAE blends them with λ:

```text
 A_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + ...
 computed backwards:   A_t = δ_t + γλ · A_{t+1}
```

| λ | Advantage is | Bias | Noise |
|---|---|---|---|
| 0 | δ only | high if the critic is wrong | low |
| 1 | observed return − V | low | high |
| **0.95** (Brax default, ours) | blend | moderate | moderate |

**By hand.** γ = 0.97, λ = 0.95, so γλ = 0.9215. Three steps; the robot falls on the third.

```text
 δ = [ +0.01, +0.02, −0.50 ]      (at the fall: no reward, no future, but V had predicted 0.5)

 A3 = −0.50
 A2 = +0.02 + 0.9215 × (−0.50)   = −0.4407
 A1 = +0.01 + 0.9215 × (−0.4407) = −0.3962
```

Steps 1 and 2 looked fine on their own (δ > 0), but get **negative** advantage because they led to the fall. That is credit assignment working.

The critic's training target is `A_t + V(s_t)`. Advantages are then **normalised** within the batch (subtract mean, divide by std; `normalize_advantage=True`), so the step size does not depend on the reward's scale.

### 3.1 Brax detail: what is computed when, and how Brax's advantage differs from textbook GAE

Checked in `brax/training/agents/ppo/losses.py` (`compute_gae`, lines 36–100; `compute_ppo_loss`, lines 196–275).

**What is stored and what is recomputed.** The rollout stores observation, raw action, reward and **log π_old** (`behaviour_action_log_probs`). It does **not** store the advantages or the critic target. The critic's values, the GAE advantages and the critic target are **recomputed from the current critic inside every minibatch's loss** (targets under `stop_gradient`). So "collect → judge → improve" in sections 2 and 2.1 is the conceptual order; in code, "judge" happens inside each minibatch step. Two consequences:
- minibatches are made of **whole segments** (section 6.1), because GAE needs the 20 consecutive steps;
- advantage normalisation is per minibatch, not per batch.

(The value stored at rollout time, `policy_extras['value']`, is only used for optional value clipping, which is off.)

**Two quantities from `compute_gae`:**

```text
 vs_t = V_t + Σ_k (γλ)^k δ_{t+k}            critic target (the textbook λ-return)
 A_t  = r_t + γ · vs_{t+1} − V_t             policy advantage (V-trace style)
```

Textbook GAE has `A_t = δ_t + γλ · A_{t+1}`. Brax's is `A_t = δ_t + γ · (vs_{t+1} − V_{t+1})`: λ enters one step later. Same critic target, slightly different advantage.

Toy (γ = 1, λ = 0.95, rewards [2, 2, 3], then the episode ends, critic V = [5, 4, 3]):

```text
 δ        = [2+4−5, 2+3−4, 3+0−3] = [1, 1, 0]
 vs       = [6.95, 5, 3]                     same in both versions
 textbook A = [1.95, 1, 0]
 Brax     A = [2+5−5, 2+3−4, 3+0−3] = [2, 1, 0]
```

### 3.2 What λ = 0 and λ = 1 reduce to, and the discount γ

```text
 A_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + ...        δ_t = r_t + γ V(s_{t+1}) − V(s_t)
```

Toy as in 3.1: rewards [2, 2, 3], V = [5, 4, 3], γ = 1, then the episode ends; δ = [1, 1, 0].

| | λ = 0 | λ = 1 | λ = 0.95 (ours) |
|---|---|---|---|
| reduces to | A = δ_t (one-step TD error) | A = G_t − V(s_t) (Monte Carlo) | blend |
| uses | 1 real reward + the critic | all real rewards (critic only as baseline) | blend |
| bias | **high if the critic is wrong** | none | moderate |
| variance | **low** (one step of randomness) | **high** (every later random event) | moderate |
| needs finished episodes? | no | yes | no (critic fills the rest) |
| toy A₀ | 1 | 7 − 5 = 2 | 1.95 |

Bias in numbers: suppose the critic wrongly says V(s₁) = 1 instead of 4. At λ = 0, δ₀ = 2 + 1 − 5 = **−2**: a good action gets a negative advantage, because the estimate inherits the critic's mistake. At λ = 1, A₀ = 7 − 5 = 2 regardless of V(s₁).

Look-ahead of the advantage ≈ 1/(1 − γλ) steps: with γ = 0.97, λ = 0.95, γλ = 0.9215, about **13 steps (0.26 s)**, shorter than the 33 steps γ alone gives.

Brax caveat (derived from the `compute_gae` code in 3.1, not run): at λ = 1 Brax matches G − V exactly; at λ = 0 its advantage is `δ_t + γ·δ_{t+1}` (two steps), not just δ_t. The critic target is textbook GAE at every λ.

**γ weights near rewards more than far ones.** A reward t steps ahead is multiplied by γᵗ:

```text
 steps ahead   time (50 Hz)   weight 0.97^t
      0           0 s           1.000
      1           0.02 s        0.970
     10           0.2 s         0.737
     33           0.66 s        0.366    ≈ 1/e: the "horizon"
     50           1.0 s         0.218
    100           2.0 s         0.048
```

So +1 earned 0.66 s from now counts about 0.37 today; +1 earned 2 s from now counts about 0.05. γ = 0.99 would give a horizon of about 100 steps (2 s); γ = 0.9 about 10 steps (0.2 s).

**λ and γ are fixed hyperparameters.** Chosen before training, constant for the whole run: not learned (no gradient touches them, unlike the weights and σ) and not scheduled. Brax's `gae_lambda` default is 0.95; our Go1 config does not override it and the launch command in `src/run_all.py` passes no such flag (design choice D-13, section 9). Same kind of setting: γ 0.97, ε_clip 0.3, learning rate 3e-4, entropy cost 0.01. Changing λ moves the bias/variance balance above, so it would count as an ablation; changing the task or reward usually matters more.

---

## 4. Step 3: the clipped objective

> **ratio** `ρ = π_new(a|o) / π_old(a|o) = exp(log π_new − log π_old)`: how much more likely the update has made this action.

Example: log-probability goes from 0.5655 to 0.8, so ρ = e^0.2345 = **1.264**.

The code (`losses.py`, lines 238–245):

```python
rho_s = jnp.exp(target_action_log_probs - behaviour_action_log_probs)
surrogate_loss1 = rho_s * advantages
surrogate_loss2 = jnp.clip(rho_s, 1 - clipping_epsilon, 1 + clipping_epsilon) * advantages
policy_loss = -jnp.mean(jnp.minimum(surrogate_loss1, surrogate_loss2))
```

`clipping_epsilon = 0.3` (Brax default; our config does not override it), so the allowed band is 0.7 to 1.3.

| ρ | A | Objective used | Gradient | In words |
|---|---|---|---|---|
| 1.8 | +1 | 1.30 | **cut** | good action, already boosted enough: stop |
| 0.5 | +1 | 0.50 | flows | good action made *less* likely: fix it |
| 1.8 | −1 | −1.80 | flows | bad action made *more* likely: fix it |
| 0.5 | −1 | −0.70 | **cut** | bad action, already suppressed enough: stop |

> **The one thing to remember.** Clipping only removes the incentive to go **further** in the helpful direction. Mistakes are always correctable.

It is a soft limit: it removes the push, it does not forbid the change (other samples in the batch still move the shared weights).

---

### 4.1 One knee, from sample to weight (made-up numbers)

**In ranking terms:** ρ is the importance ratio of inverse propensity scoring, with the old policy as the logging policy. A is a sample weight that can be negative.

The old policy has μ = 0.424, σ = 0.2 and samples u = 0.60 (before tanh). It turns out well: say the normalised advantage is A = +2. After some updates μ = 0.46; assume the other 11 joints are unchanged.

```text
 log ρ = [(0.60 − 0.424)² − (0.60 − 0.46)²] / (2 × 0.2²) = 0.142     → ρ = 1.15
 loss  = −min(1.15 × 2, 1.15 × 2) = −2.31       inside 0.7–1.3: gradient flows

 had ρ reached 1.5:  −min(1.5 × 2, 1.3 × 2) = −2.6                   clipped: no gradient
```

Backpropagation then asks, for each weight, how the loss changes if that weight grows. For a last-layer weight w whose input is h = 0.24:

```text
 ∂L/∂μ = −A × ρ × (u − μ)/σ² = −2 × 1.15 × 3.5 = −8.1
 ∂L/∂w = ∂L/∂μ × h           = −8.1 × 0.24     = −1.9
```

The gradient is negative, so the optimizer raises w, which moves μ towards 0.60. With A = −2 it would move away.

**The loss curve is not your progress meter.** Data and advantages are replaced every iteration, so judge training by episode reward and tracking error.

### 4.2 The clipped loss in five steps, with a full minibatch (real arithmetic)

For teaching I use **ε_clip = 0.2** (band 0.8 to 1.2). Your run uses 0.3; the end of this section redoes it.

**Step 0: what you hold.** Each stored sample carries `a`, `log π_old` and `A`. During the update the *current* actor computes one more number for the same `(s, a)`: `log π_new`.

**Step 1: the ratio.** How much has this action's probability changed since the rollout?

```text
 ρ = exp(log π_new − log π_old)
 example: log π_old = −1.132, log π_new = −0.862  →  ρ = e^0.270 = 1.310   (31 % more likely)
```

**Step 2: unclipped term** `ρ · A`. With A = +2: 1.310 × 2 = 2.620. Alone, maximising this would push ρ up forever (the overshoot problem).

**Step 3: clipped term** `clip(ρ, 0.8, 1.2) · A`. ρ = 1.310 becomes 1.2, so 1.2 × 2 = 2.400.

**Step 4: take the min.** min(2.620, 2.400) = 2.400. The clipped term wins, and it is a **constant**: it does not change when the weights change, so its **gradient is zero** and this sample stops pushing.

```text
 winner of the min     gradient from this sample
 unclipped (ρ·A)       active: pushes this action's probability
 clipped (constant)    zero: ignored for the rest of this batch
```

**Step 5: average and flip the sign** (PPO maximises, optimisers minimise): `L = −mean(min(...))`.

**A full minibatch of 5 samples covering every case:**

```text
 sample  situation                              log π_old  log π_new     A
 S1      first pass, nothing changed              −1.132     −1.132     +2
 S2      good action, became much more likely     −1.132     −0.862     +2
 S3      bad action, became much less likely      −0.500     −0.800     −1
 S4      bad action, became MORE likely           −0.500     −0.300     −1
 S5      good action, became LESS likely          −1.000     −1.300     +2

 sample    ρ      ρ·A      clip(ρ)   clip(ρ)·A    min      winner
 S1      1.000   2.000     1.000      2.000      2.000    tie → unclipped
 S2      1.310   2.620     1.200      2.400      2.400    clipped
 S3      0.741  −0.741     0.800     −0.800     −0.800    clipped
 S4      1.221  −1.221     1.200     −1.200     −1.221    unclipped
 S5      0.741   1.482     0.800      1.600      1.482    unclipped

 sum of mins = 2.000 + 2.400 − 0.800 − 1.221 + 1.482 = 3.861
 L = −3.861 / 5 = −0.772
```

Negative numbers make "min" tricky: for S3, −0.800 is smaller than −0.741, so clipped wins; for S4, −1.221 is smaller than −1.200, so unclipped wins.

**Who actually pushes.** Since ρ = exp(log π_new − log π_old), the derivative of ρ with respect to log π_new is ρ itself. An unclipped sample contributes `ρ·A`; a clipped one contributes 0.

```text
 sample  winner     ∂obj/∂logπ    ∂L/∂logπ (× −1/5)   effect
 S1      unclipped    +2.000          −0.400           raise probability
 S2      clipped       0               0               stop: already +31 %
 S3      clipped       0               0               stop: already −26 %
 S4      unclipped    −1.221          +0.244           lower probability
 S5      unclipped    +1.482          −0.296           raise probability
```

- **S1** is normal learning, exactly the raw push.
- **S2, S3** already moved as far as allowed in the direction their advantage wanted: clipping stops them.
- **S4, S5** moved the **wrong** way. S4 is outside the band yet still active. **Clipping never protects a mistake.**

**The shape of the objective against ρ** (flat = zero gradient):

```text
 A > 0 (good action)                      A < 0 (bad action)
 objective                                objective
    │            ┌────── flat (≥ 1.2)     ────────┐ flat (≤ 0.8)
    │          ╱                                   ╲
    │        ╱   slope = A                           ╲  slope = A (negative)
    └──────┼───┼───┼──── ρ                              ╲ keeps going: mistakes always corrected
          0.8 1.0 1.2
```

Each sample gets a one-sided limit: about ±20 % **in the direction its advantage wants**, then it stops. In the wrong direction there is no limit.

**Why min.** It takes the more pessimistic of the two scores. If the policy moved the helpful way past the limit, the clipped term is smaller and wins (zero gradient: "do not take credit for going further"). If it moved the harmful way, the unclipped term is smaller and wins (full penalty stays). The PPO objective is a pessimistic lower bound: an update never looks better than it really is.

**One sample across the epochs** (A = +2, ε = 0.2):

```text
 moment                      log π_new    ρ      winner      pushes?
 epoch 1, first minibatch     −1.132    1.000   unclipped    yes
 a few steps later            −1.000    1.141   unclipped    yes
 later                        −0.950    1.200   boundary     last push
 later still                  −0.862    1.310   clipped      no, stopped
 next batch (new rollout)     log π_old resets to the current value → ρ = 1 → can move again
```

Each batch gives every action a fresh ±ε budget. That is what "proximal" means.

**With your ε = 0.3** (band 0.7 to 1.3): S2 (ρ = 1.310) is still clipped, barely, but S3 (ρ = 0.741) is now **active**, because it is inside the band. A larger ε allows bigger moves per batch: faster learning, less safety.

```python
ratio     = torch.exp(logp_new - logp_old)                 # Step 1
unclipped = ratio * A                                      # Step 2
clipped   = torch.clamp(ratio, 1 - eps, 1 + eps) * A       # Step 3
objective = torch.min(unclipped, clipped)                  # Step 4
loss      = -objective.mean()                              # Step 5
loss.backward()          # clipped samples automatically give zero gradient
```

---

## 5. The whole loss

```text
 total = policy_loss
       + 0.5 × 0.5 × mean( (target − V)² )        critic error (vf_loss_coefficient = 0.5)
       − 0.01 × entropy                            keep exploring (entropy_cost)
```

Then the gradient's length is capped at `max_grad_norm = 1.0`, and Adam applies it with `learning_rate = 3e-4`.

### 5.1 The critic loss, step by step

**The critic network is just an MLP with one output.** No softmax, no σ:

```text
 privileged_state (123 numbers) ─► MLP (512, 256, 128) ─► Linear(128, 1) ─► V(s)     e.g. 5.0
```

Toy head: `V = w·h + b = [3,2,1]·[0.76,0.76,0.46] + 0.74 = 2.28 + 1.52 + 0.46 + 0.74 = 5.0`.
V(s) predicts the **return** (expected discounted sum of future rewards), not one step's reward.

**Its loss is plain regression**, like predicting a click rate:

```text
 supervised regression:  input x, prediction ŷ, label y, loss (ŷ − y)²
 critic:                 input s, prediction V(s), label = target, loss (V(s) − target)²
 L_critic = mean over rows of (V(s) − target)²        (Brax then multiplies by 0.5 × vf_coefficient)
```

"For each visited state, compare what the critic predicted with what actually happened, and shrink the squared gap."

**Where the label (target) comes from.**

```text
 option 1, Monte Carlo:  target = G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...     (λ = 1)
 option 2, PPO (ours):   target = V_t + Σ_k (γλ)^k δ_{t+k}   = "what I predicted, plus how much better it turned out"
```

Option 2 partly trusts the critic's own later predictions. That is **bootstrapping**. In Brax the target is `vs` from `compute_gae` (section 3.1), and the loss is `v_error = vs − baseline`, `v_loss = mean(v_error²) × 0.5 × vf_coefficient`.

**Worked numbers** (the section 3.1 toy: rewards [2, 2, 3], V = [5, 4, 3], λ = 0.95, γ = 1):

```text
  t   V (prediction)   δ    target vs     Monte Carlo G
  0        5           1      6.95             7
  1        4           1      5                5
  2        3           0      3                3

 L = ((5 − 6.95)² + (4 − 5)² + (3 − 3)²) / 3 = (3.80 + 1 + 0) / 3 = 1.60
 ∂L/∂V_t = (2/N)(V_t − target_t) = [−1.30, −0.67, 0]
```

Negative means "predicted too low, push up": V(s₀) and V(s₁) rise, V(s₂) stays because it was already right. Illustrative step on the outputs (α = 0.5): V goes 5 → 5.65, 4 → 4.33, 3 → 3. (The real update goes into the critic's weights through backprop.)

**Four details that matter.**
1. **The target is frozen** (`stop_gradient`). It contains V itself; without the freeze the critic could cheat by moving the target toward its prediction.
2. **It is a moving target.** Each minibatch recomputes the target with the current critic (section 3.1). The critic chases its own improving estimates, which is why `v_loss` never reaches zero.
3. **Actor and critic are separate networks** in our run, so each loss only changes its own weights; they are just summed in `total_loss = policy_loss + v_loss + entropy_loss`.
4. **Asymmetric critic.** The actor sees `state` (48 numbers a real robot can sense); the critic sees `privileged_state` (123 numbers, extra simulator information). Allowed because the critic is only used in training and is dropped at deployment. Better information gives a better V, then better advantages, then better actor updates.

Value clipping (`clipping_epsilon_value`) exists in Brax but defaults to `None` and our config does not set it, so the plain squared error is used.

**Is the critic healthy?**

| Signal | Healthy | Problem |
|---|---|---|
| `v_loss` | drops early, then fairly steady (targets keep moving) | climbs steadily: the critic cannot keep up |
| explained variance (if logged) | toward 1 | near 0 or negative: V is no better than a constant |
| actor learning | steady | stalls: often a bad critic giving noisy advantages |

### 5.2 Advantage normalisation and observation normalisation

Two different rescalings, both on in our run. One rescales the loss weights (advantages), the other the network inputs (observations).

**Advantage normalisation** (`normalize_advantage=True`; `losses.py`, inside the loss, so it is **per minibatch**, not per batch):

```text
 A_norm = (A − mean(A)) / (std(A) + 1e-8)

 toy: A = [2, 1, 0, −3]      mean 0, std = sqrt((4+1+0+9)/4) = 1.871
      A_norm = [1.069, 0.535, 0, −1.604]
      same run with rewards 100× bigger: A = [200, 100, 0, −300] → A_norm identical
```

Why:
- The policy loss is ρ·A, so the gradient is proportional to A. A reward scaled ×100 would make every update ×100 larger. Normalising makes the update size independent of the reward scale, so the learning rate stays meaningful when you edit reward terms (file 06).
- Subtracting the mean makes about half the samples push up and half push down: an extra baseline.
- It does **not** touch the clipping (that is on ρ) or the critic's target. Brax leaves the critic target unnormalised on purpose, so the value network learns the real reward scale (a comment in `losses.py` says so).

**Observation normalisation** (`normalize_observations: true` in `logs/smoke.log`): standardise each of the 48 input numbers with a running mean and std computed from all data seen so far.

```text
 x_norm = (x − mean_running) / std_running                 per input number

 toy, 4 samples:
   joint velocity:  [10, −12, 8, −6]        mean 0,   std 9.27   → [ 1.08, −1.29,  0.86, −0.65]
   joint position:  [0.3, −0.1, 0.2, 0.0]   mean 0.1, std 0.158  → [ 1.27, −1.27,  0.63, −0.63]
 before: 10 vs 0.3 (30× apart); after: both about ±1
```

Why: the 48 inputs have very different scales (joint velocities swing around ±20 rad/s, gravity components about ±1, joint-position offsets about ±0.3). Large inputs dominate the first layer and can saturate the activation; small ones barely register. Same reason you scale features in a ranking model.

How it works in our run:
- "Running" means the statistics are updated with each new batch of rollout data **before** the gradient steps (`train.py`, `running_statistics.update`).
- The actor and the critic both apply it to their inputs.
- **At deployment you must use the frozen statistics from training.** Raw sensor data through different statistics gives the network inputs it has never seen. A sim-to-real checkpoint item.
- Early in training the statistics are crude, so the same raw input maps to a slightly different network input over time. This is normal.

| | Advantage normalisation | Observation normalisation |
|---|---|---|
| rescales | the loss weights A | the network inputs |
| statistics from | the current minibatch | running total over all data so far |
| changes the policy's input? | no | yes |
| used at inference? | no | **yes, with frozen statistics** |
| protects against | reward-scale changes | inputs of mixed scale |

---

## 6. Your baseline run, by arithmetic

| Setting | Value | Meaning |
|---|---|---|
| `num_envs` | **1024** | robots simulated at once (stock default 8192) |
| `unroll_length` | 20 | length of each collected segment |
| `batch_size` | 256 | segments per minibatch |
| `num_minibatches` | 32 | |
| `num_updates_per_batch` | 4 | passes over the same data |

```text
 steps per iteration   = batch × unroll × minibatches = 256 × 20 × 32 = 163,840
 per robot             = 163,840 / 1024               = 160 steps = 3.2 s of experience
 one minibatch         = 256 × 20                     = 5,120 transitions
 gradient steps/iter   = 32 × 4                       = 128
 iterations            = 206,438,400 / 163,840        = 1,260
 gradient steps total  = 1,260 × 128                  = 161,280
```

Cross-check against the log: the first evaluation after zero is at 22,937,600 steps = exactly 140 iterations. ✔

**Speed:** 206.4 million steps in 1748.5 s ≈ **118,000 steps/s**. At 0.02 s per step that is about **48 days of robot experience in 29 minutes**.

> **Rule in the code:** `batch_size × num_minibatches` must be divisible by `num_envs` (`train.py`, line 339). 256 × 32 = 8192, so 1024, 2048, 4096 and 8192 all work.

### 6.1 Row → segment → batch → minibatch → epoch (checked in `ppo/train.py`, lines 538–627)

**The analogy first.** In supervised ranking you had `dataset → minibatches → one gradient step each → a few epochs`. PPO does exactly this. The only difference: the dataset is not on disk, **the robots generate it first**, and afterwards it goes stale.

```text
 robots play for a while   →  that recording IS the dataset ("batch")
 split it into minibatches →  train as usual
```

**Level 0, a row.** One robot at one time step: `(s, a, log π_old, r, ...)`. Everything in files 04b and 05 up to here was about one row. Batching just stacks many rows.

**Level 1, a segment.** One robot's 20 consecutive rows (`unroll_length = 20`). GAE needs consecutive steps, so rows stay grouped like this.

**Level 2, the batch (build the dataset).** 1024 robots walk simultaneously and each makes one row per step:

```text
 one round of 20 steps = 1024 robots × 20 steps = 20,480 rows
 Brax wants 163,840 rows (= 256 × 20 × 32), so it repeats the round 8 times (robots keep walking):
   20,480 × 8 = 163,840 rows;   each robot walked 8 × 20 = 160 steps
 stored as 8192 segments × 20 steps
```

That pile is **the batch**: a fresh dataset the policy has not learned from yet.

**Level 3, a minibatch (one gradient step).** Shuffle the 8192 segments (whole segments, so the time order inside each survives), cut into M = 32 equal piles:

```text
 163,840 rows ÷ 32 = 5,120 rows per minibatch = 256 segments
```

The network does what it does for one row, on a matrix: states shape (5120, obs_dim) → μ shape (5120, 12). Same weights, all rows at once. Then:

```text
 loss = mean over 5,120 rows of [ −min(ρA, clip(ρ)A) + c1·(V − target)² − c2·H ]
 → ONE backward pass → ONE Adam step
```

**Level 4, an epoch.** One pass through all 32 minibatches = 32 gradient steps. The weights change after **every** minibatch, which is why later minibatches need the ratio (their log π_old is out of date).

**Level 5, K epochs.** Repeat the epoch K = 4 times, reshuffling each time: **K × M = 4 × 32 = 128 gradient steps per batch**. Then discard the batch, collect a new one.

```text
 for training_step in ...:
     ── COLLECT (no learning) ────────────────────────────────
     1024 robots × 160 steps = 163,840 rows = 8192 segments × 20; store log π_old
     ── UPDATE ───────────────────────────────────────────────
     for epoch in 1..K (=4):                       # num_updates_per_batch
         shuffle segments
         split into M (=32) minibatches of 5,120   # num_minibatches
         for each minibatch:
             recompute V, GAE, target with the current critic     (section 3.1)
             loss = mean over rows; backward; Adam step           # 1 of 128
     discard the batch
```

**Every term, with our numbers:**

| Term | Size | What it is |
|---|---|---|
| row / sample / transition | 1 | one robot, one time step |
| segment / unroll | 20 rows | one robot's consecutive steps; GAE runs here |
| `num_envs` | 1024 | robots simulated in parallel |
| **batch** | 163,840 rows | everything collected before one update phase |
| **minibatch** | 5,120 rows | one slice → one gradient step |
| M = `num_minibatches` | 32 | slices per epoch |
| **epoch** | 32 steps | one full pass over the batch |
| K = `num_updates_per_batch` | 4 | passes over the same batch ("epoch means going through the same dataset once; ours does it 4 times") |
| gradient steps per batch | 128 | K × M |

**Naming trap:** in Brax, `batch_size = 256` is the number of **segments per minibatch**, not the size of the whole batch.

**Where K and M come from.** They are **hyperparameters you choose**, set in `locomotion_params.py` (`num_updates_per_batch=4`, `num_minibatches=32`). They are not derived from the network architecture; the network only ever sees row-matrices of some size.

| Knob | Bigger means | Too big means |
|---|---|---|
| K (epochs) | more learning per collection | policy drifts far from the data, more clipping, can go unstable |
| M (minibatches) | more, smaller steps | each step uses fewer rows: noisier gradient |
| minibatch size (batch ÷ M) | smoother gradient | fewer steps per batch |

Clipping is what makes K > 1 safe. The raw version is K = 1, M = 1.

**A 6-row version to check by hand** (2 robots × 3 steps, M = 2, K = 2):

```text
 batch:   R1 R2 R3 (robot A)   R4 R5 R6 (robot B)
 epoch 1: shuffle → [R4 R5 R6] step 1   [R1 R2 R3] step 2
 epoch 2: shuffle → [R1 R2 R3] step 3   [R4 R5 R6] step 4
 K × M = 4 gradient steps on 6 rows, then discard.   Raw: 1 step on 6 rows, then discard.
```

**Two different meanings of "batch".** Parallel robots (1024) only speed up *collection*; the raw version can use them too. PPO's real advantage is **reusing the collected batch**, not collecting it in parallel. And "one state" is one **row**, never one batch.

---

## 7. Reading your learning curve

```text
 steps (M)   reward
    0         0.001  |
   23        17.65   |█████████████████▌
   46        20.74   |████████████████████▊
   69        27.18   |███████████████████████████
   92        27.52   |███████████████████████████▌
  115        28.17   |████████████████████████████
  138        28.48   |████████████████████████████▍
  161        29.27   |█████████████████████████████▎
  184        28.91   |████████████████████████████▉
  206        29.59   |█████████████████████████████▌
```

- **Fast rise, long tail.** Most of the gain is in the first 70M steps.
- **Small dips are normal** (161M → 184M).
- **29.6 is not "29.6 out of 30".** The tracking terms cap at 30, but `pose` (+0.5) and `feet_air_time` add to the total and penalties subtract. Reward alone does not tell you how accurately it tracks. Measure tracking error separately.
- **This is one seed.** Another seed would give a different curve (file 10).

---

## 8. When training goes wrong

| Symptom | Likely cause | Try |
|---|---|---|
| flat near 0 | no learning signal | easier commands, check reward terms |
| rises then collapses | steps too large | lower `learning_rate`, lower `clipping_epsilon` |
| plateaus early, stiff motion | σ collapsed | higher `entropy_cost` |
| very noisy curve | batch too small | larger `batch_size` |
| value loss huge | reward scale | check `reward_scaling` |
| out of GPU memory | too many environments | lower `num_envs`, keeping the divisibility rule |

Change **one** thing at a time, with a stated expectation. That is your ablation discipline.

---

## 9. Design choices

| ID | Choice | Alternative | Why |
|---|---|---|---|
| D-11 | PPO | SAC, TD3 | stable, simple, suits massive parallel simulation |
| D-12 | 1024 envs (baseline) | 8192 (stock) | 8 GB GPU |
| D-13 | Keep stock λ, ε, learning rate | tune them | change the task first, the optimiser later |

Note on D-12: changing `num_envs` also changes how much experience each robot contributes per iteration (160 steps here, 20 at 8192), so results are not directly comparable with stock settings.

### 9.1 Where our project differs from the textbook toys

Checked against the code, config and installed Brax on 2026-12-17. The toy examples in files 04b and 05 simplified all of these.

| Topic | Toy / textbook | Our project |
|---|---|---|
| Hidden activation | tanh | **swish** (Brax default, `ppo/networks.py:97`) |
| Network size | 3 hidden units, 2 joints | 512 → 256 → 128, **12 joints** |
| σ | standalone vector (Spinning Up) | from the **MLP head** (softplus + 0.001), actions through **tanh** |
| Critic input | same as actor | actor 48 numbers; critic **123 privileged** numbers |
| Advantage | textbook GAE, stored at rollout | Brax's V-trace-style form, **recomputed per minibatch** (3.1) |
| Clip range | 0.2 (teaching) | **0.3** (Brax default) |
| Time-outs | — | `bootstrap_on_timeout` defaults to **False** (`train.py:212`); **not confirmed whether our config overrides it** (open item: truncation vs termination) |
| KL early stop | in Spinning Up's PPO | none |
| Scale | — | 1024 robots (stock 8192), 163,840 rows per batch, 128 steps per batch |
| Reward | "forward speed" | ~15 weighted terms (`logs/smoke.log`) |
| Action | joint angle directly | PD target: `DEFAULT_POSE + 0.5·a`, Kp 35, Kd 0.5, 50 Hz control, 250 Hz physics |
| Noise | none | observation noise on (`noise_config` level 1.0); pushes **off** by default (`pert_config.enable: false`) |
| Domain randomisation | "done on purpose" | `src/run_all.py` enables it only for variants with `dr` or `load_max`, so a stock run is not randomised |

Project-only machinery: environment variants in `src/course_env.py` (bump terrain, action delay, payload, joint-speed penalty, optional stock randomisation, switched by `GO1_VARIANT`); warm starts via `--load_checkpoint_path` (model B is the baseline continued for 103M more steps, not trained from scratch); evaluation and demo scripts.

Not checked: whether any past run overrides `bootstrap_on_timeout`, `clipping_epsilon` or `gae_lambda`; only the stock config and `logs/smoke.log` were read.

## 10. Misconceptions

| You might think | Actually |
|---|---|
| "Clipping limits the action" | it limits how far one update is *encouraged* to change a probability |
| "More update passes = faster learning" | too many overfit one batch |
| "PPO remembers old experience" | it discards data after each iteration |
| "Higher reward = faster robot" | reward mixes many terms |

## 11. Summary: raw policy gradient vs PPO

```text
 RAW:  Gaussian actor (MLP → μ, standalone log σ), no critic
       full episodes → G_t → A = G − mean(G) → L = −mean(log π · A) → ONE step → discard

 PPO:  same Gaussian actor (+ critic) with these additions, each fixing one weakness:
       critic V(s)       state-specific baseline                 loss: (V − target)²
       GAE               less noisy A, episodes can be cut       δ = r + γV(s') − V(s), blended with λ
       ratio ρ           reuse old data (importance sampling)    ρ = exp(log π_new − log π_old)
       clipping          keeps the reuse safe                    min(ρA, clip(ρ, 1±ε)A)
       epochs × minibatches  uses the batch K × M times          4 × 32 = 128 steps
       advantage normalisation, entropy bonus (−c2·H), grad-norm cap
```

| | Raw (REINFORCE) | PPO (our run) |
|---|---|---|
| Policy | Gaussian, σ vector | Gaussian, σ from the MLP head, tanh-squashed (Brax default) |
| Critic | none | V(s), privileged inputs |
| Baseline | mean(G) | V(s) |
| Advantage | G − mean(G) | GAE (λ = 0.95), normalised |
| Episodes | must finish | cut at 20 steps |
| Objective | log π · A | min(ρA, clip(ρ)A), ε = 0.3 |
| Gradient steps per batch | 1 | 4 × 32 = 128 |
| Exploration control | none | entropy 0.01 |
| Other safety | none | `max_grad_norm` 1.0 |
| Inference | μ | tanh(μ), critic dropped |

**Training vs inference**

| | Rollout | Update | Inference |
|---|---|---|---|
| actor forward | yes | yes | yes |
| random draw (ε) | yes | no (reuses stored action) | no |
| action | tanh(μ + σ⊙ε) | n/a | tanh(μ) |
| log π | stored (old) | recomputed (new) | no |
| critic | no | yes (V, GAE, target, trained) | no, dropped |
| reward | collected | used | not used |
| backprop + Adam | no | yes | no |
| weights change | no | yes | no |

Inference is `observation → actor (frozen) → tanh(μ) → DEFAULT_POSE + 0.5·a → PD controller → motors` at 50 Hz. No reward, no noise, no critic.

**PPO's full loss:** `L = −L_CLIP + c1·L_critic − c2·H`. Our values: c1 = 0.5 (`vf_coefficient`, times the 0.5 in the code), c2 = `entropy_cost` = 0.01.

**Our settings** (`logs/smoke.log` and Brax defaults): γ 0.97 · λ 0.95 · ε 0.3 · 4 epochs × 32 minibatches · entropy 0.01 · Adam 3e-4 · grad norm 1.0 · unroll 20 · networks (512, 256, 128) · observation and advantage normalisation on.

---

## 12. What is left to learn: checklist

**Done (you can explain each with a toy example):**
- [x] deterministic vs stochastic policy; categorical vs Gaussian; log π and its gradient (04b)
- [x] J, ∇J, the surrogate loss, the log-derivative trick, backprop vs Adam (04b)
- [x] return, discount, V, Q, advantage (04, 04b section 13)
- [x] critic network and critic loss (5.1)
- [x] GAE (3, 3.1)
- [x] ratio, importance sampling, clipping, the min (1.2, 4, 4.2)
- [x] batch / segment / minibatch / epoch, K and M (6.1)
- [x] training vs inference (11)

**Next, in priority order (these affect your runs directly):**
- [ ] **Truncation vs termination** (time-out is not a fall: bootstrap on time-out, use 0 on a fall). `04_rl_core.md` section 8; Brax code `truncation` / `termination` in `compute_gae`.
- [ ] **Reading the training logs**: entropy, KL, clip fraction, value loss, explained variance; what healthy looks like. Sections 7 and 8 here.
- [ ] **Entropy bonus** in practice: what happens to σ over training, and what `entropy_cost` does (section 8, "σ collapsed").
- [x] ~~Observation and advantage normalisation~~ (5.2), λ at 0 and 1, γ weighting (3.2), the training-time action μ + σ·ε then tanh (2.2), where our project differs from the toys (9.1).
- [ ] **Gradient-norm cap**, learning-rate schedule (fixed 3e-4 in ours).
- [ ] Reward design: file 06. Curriculum and randomisation: file 07.

**Good to know, not urgent:** KL early stopping (not used by Brax PPO by default); asymmetric critic details; tanh-squash log-prob correction (Brax handles it); value clipping (off).

**Optional:** TRPO (PPO's predecessor, hard KL constraint); Q-learning side (V*, Q*, optimal Bellman); SAC/TD3 (off-policy, reuse old data differently).

### Do you still need the OpenAI Spinning Up pages?

Not all of them. You have now met nearly everything the pasted sections define. Suggested use:

| Page | Still read? | Why |
|---|---|---|
| Part 1: Key Concepts | **Finish skimming** | Left: Bellman, MDP vocabulary. Skip the optimal V*/Q* parts (Q-learning, not PPO) |
| Part 2: Kinds of RL Algorithms | optional | a map of other methods |
| **Part 3: Intro to Policy Optimization** | **Yes, once** | the formal version of 04b section 6; adds two proofs we only stated: the **expected grad-log-prob lemma** (why subtracting a baseline does not bias ∇J) and **reward-to-go** (why G_t instead of R(τ)) |
| PPO page: Key Equations, Pseudocode, Exploration vs Exploitation | **Yes, short** | the clipped objective in the authors' form; compare with 4.2 |
| PPO page: PyTorch/TensorFlow documentation, saved-model sections | skip | that is their library; we use Brax |

One difference to expect: Spinning Up's PPO uses a standalone log σ vector and stops epochs early when the KL grows too large. Brax (ours) outputs σ from the MLP head, has no KL early stop, and uses a slightly different advantage (3.1). The core equations are the same.

---

## 13. Self-check
1. Why can a single policy-gradient step not be made arbitrarily large?
2. δ = [0, −0.2], γλ = 0.9215. What is A for the first step?
3. ρ = 1.5 and A is positive. Does the gradient flow?
4. With `num_envs = 2048`, how many steps does each robot contribute per iteration?
5. Why is reward 29.6 not proof of 99 % tracking?
6. How many gradient steps does one minibatch of 5,120 rows produce, and how many does one batch produce?
7. Why must the raw version discard its batch after one step?
8. ε = 0.2, ρ = 0.75, A = −1. Does the gradient flow?
9. Critic predicts V = [5, 4, 3] with targets [6.95, 5, 3]. What is the critic loss?
10. Is "one state" one row, one segment or one batch?
11. What does the advantage reduce to at λ = 0 and at λ = 1, and which one is biased?
12. Rewards are multiplied by 100. What happens to the normalised advantages, and to the critic's target?
13. Why must the observation statistics from training be used at deployment?
14. Is λ learned during training?

<details><summary>Answers</summary>

1. The data came from the old policy and only describes behaviour near it.
2. 0 + 0.9215 × (−0.2) = −0.184.
3. No: 1.5 is above 1.3, so it is cut.
4. 163,840 / 2048 = 80.
5. Other positive terms contribute to the total, and penalties subtract.
6. One. 128 (4 epochs × 32 minibatches).
7. The gradient formula assumes data from the current policy; after one step the data is stale. PPO's ratio corrects for the drift and clipping keeps the drift small.
8. No. Unclipped: −0.75; clipped: 0.8 × (−1) = −0.80; the min is −0.80, the clipped constant, so the gradient is zero (a bad action already made 25 % less likely).
9. ((5 − 6.95)² + (4 − 5)² + 0) / 3 = 1.60.
10. One row (one robot at one time step).
11. λ = 0: A = δ_t (one-step TD error), low variance but biased when the critic is wrong. λ = 1: A = G − V (Monte Carlo), unbiased but high variance.
12. The normalised advantages are unchanged (they are rescaled to mean 0, std 1). The critic's target is not normalised, so it scales up 100× and the critic learns the new reward scale.
13. The network was trained on normalised inputs. Raw sensor data through different statistics gives inputs it has never seen.
14. No. λ (like γ) is a fixed hyperparameter chosen before training; only weights and σ are learned.
</details>

## 14. Glossary
actor · advantage normalisation · asymmetric critic · batch · bootstrapping · clipping · critic · discount γ · entropy bonus · epoch · GAE · hyperparameter · importance sampling · iteration · K (updates per batch) · λ · M (minibatches) · minibatch · observation normalisation · on-policy · PPO · ratio ρ · REINFORCE · row · running statistics · segment · stop_gradient · trust region · unroll
