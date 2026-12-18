# 04b. Policies and the policy gradient, worked by hand

Written 2026-12-16 from a Q&A session, extended 2026-12-17 (sections 5.5, 8.0, 8.5, 9.1, 9.2, 13, 14 added) · Prerequisite: `04_rl_core.md` · Next: `05_ppo.md`
Source: Spinning Up "Part 1: Key Concepts" (stochastic policies section); `src/demo_course.py:243` for action scaling. All toy numbers are made up and checked by hand.

Rendering note: formulas are in display blocks only, because inline LaTeX did not render in the viewer.

---

## 1. Deterministic vs stochastic

$$a_t = \mu(s_t) \qquad\text{(deterministic)} \qquad\qquad a_t \sim \pi(\cdot \mid s_t) \qquad\text{(stochastic)}$$

- `s_t` is the state, `a_t` the action, `~` means "is drawn from", `·` is a placeholder for "any action".
- **Deterministic:** same state, same action, every time. Fully determined by the input; plain arithmetic, no random draw. Like MPC or a calculator.
- **Stochastic:** the state picks a **distribution**, then you roll for the action. Same input can give different outputs.
- Rule: if the code contains a random draw (`sample()`, `randn`), it is stochastic.
- Weights changing during training, or random weight initialisation, do **not** make a policy stochastic. The word describes one call with fixed weights.

Why stochastic during training: (1) **exploration**, (2) policy gradients need `log π(a|s)`, which only exists for a distribution. That is how RL learns without differentiating the environment.

**Train stochastic, deploy deterministic.**

Analogy: sampling from a softmax over items in recommendation instead of taking the argmax, to keep getting feedback on non-top items.

---

## 2. Probability distributions

A distribution lists every outcome and how likely it is; probabilities sum to 1.

**Discrete** (fair die 1/6 each; loaded die 0.5, 0.1, 0.1, 0.1, 0.1, 0.1). Sampling = rolling once.

**Continuous:** described by a density. Gaussian N(μ, σ): μ is where the peak is, σ is how wide. (Same object as an EKF state estimate: mean and covariance.)

```
μ = 0.3, σ = 0.05  (narrow, confident)      ▁▃█▃▁
μ = 0.3, σ = 0.3   (wide, uncertain)      ▁▂▃▄▅▆▅▄▃▂▁
```

**Conditional** P(· | something): each condition picks a row, each row is a full distribution.

| | P(rain) | P(no rain) |
|---|---|---|
| given cloudy | 0.7 | 0.3 |
| given clear | 0.05 | 0.95 |

π(· | s) works the same way: the state picks the row, the action is sampled from it.

Fork-in-the-road example:

| state | P(left) | P(straight) | P(right) |
|---|---|---|---|
| obstacle on left | 0.05 | 0.15 | 0.80 |
| obstacle on right | 0.80 | 0.15 | 0.05 |

A deterministic policy is the special case with one entry 1.0. For continuous actions it is the limit σ → 0 (the bell becomes a spike).

| training stage | σ | behaviour |
|---|---|---|
| start | large (~1.0) | flailing |
| middle | shrinking | gait emerging |
| end | small | consistent gait |
| deployment | ignored, use μ | deterministic |

**The environment can be stochastic too:**

$$s_{t+1} \sim P(\cdot \mid s_t, a_t)$$

Randomised friction, pushes, sensor noise. Done on purpose in locomotion (**domain randomization**) so the policy does not overfit one physics setup.

---

## 3. A deterministic MLP policy in PyTorch

```python
pi_net = nn.Sequential(        # chain layers: output of one feeds the next
    nn.Linear(obs_dim, 64),    # y = W x + b, W is 64×obs_dim
    nn.Tanh(),                 # squash each value into (-1, 1); nonlinearity
    nn.Linear(64, 64),
    nn.Tanh(),
    nn.Linear(64, act_dim)     # one number per action
)
action = pi_net(obs)           # (48,) → (12,);   batch (4096, 48) → (4096, 12)
```

`nn.Linear(in, out)` has `in*out + out` parameters. `Tanh` has none and keeps the shape.

**Rules for filling in sizes**

1. Shapes chain: each Linear's `in` equals the previous Linear's `out` (skip activations when matching). Mismatch error: `mat1 and mat2 shapes cannot be multiplied`.
2. First `in` = observation length (e.g. ~48 for a quadruped).
3. Last `out` = number of actions (e.g. 12 joints).
4. Middle widths are hyperparameters (64; locomotion often 512, 256, 128).
5. Alternate Linear and activation; no activation after the last Linear unless you want bounded output. Without activations, stacked Linears collapse to one: W2(W1 x) = (W2 W1) x.

```python
net = nn.Sequential(
    nn.Linear(INPUT_SIZE, H1), nn.Tanh(),
    nn.Linear(H1, H2),         nn.Tanh(),
    nn.Linear(H2, OUTPUT_SIZE)
)
```

Linear acts on the last dimension, so batches work unchanged.

---

## 4. Notation (used for the rest of the file)

| Symbol | Meaning |
|---|---|
| θ | all trained parameters (W1, b1, W2, b2, and log σ for Gaussian) |
| s, a, r | state, action, reward (reward function is designed by you) |
| γ | discount, ~0.99 |
| τ | trajectory (s0, a0, r0, s1, ...) |
| R(τ) | return = Σ γ^t r_t |
| G_t | return-to-go from step t |
| V(s) | critic's estimate of expected return from s |
| A | advantage = G − V(s): better (+) or worse (−) than usual |
| u, h | hidden pre-activation, hidden features = tanh(u) |
| z | logits (categorical) |
| p | probabilities = softmax(z) |
| μ, σ | Gaussian mean (from network) and std (σ = exp(log σ)) |
| ε | Gaussian noise from N(0, I), not trained (Spinning Up calls it z) |
| J(θ) | expected total reward, **maximize** |
| L(θ) | surrogate loss, **minimize**, ∇L = −∇J |
| ∇ (nabla) | gradient: how each weight affects the quantity |
| α | learning rate |
| 1[k=a] | indicator: 1 if k is the action taken, else 0 (the one-hot) |

---

## 5. Categorical policy (discrete actions)

A categorical policy is a classifier whose output you **sample** instead of argmax.

```
obs → MLP → logits (one per action) → softmax → probabilities → sample → action
```

The MLP does not output a "state". Hidden vectors are intermediate features; the head outputs one score per action. **Head rows = number of actions.**

### 5.1 Forward pass, toy network

Two inputs, three hidden units, three actions [left, straight, right].

$$W_1 = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 1 & -1 \end{bmatrix},\; b_1 = 0 \qquad W_2 = \begin{bmatrix} 2 & 1 & 0 \\ 0 & 1 & 0 \\ -1 & 0 & -1 \end{bmatrix},\; b_2 = 0$$

$$s = [1.0,\ 0.5]$$

$$u = W_1 s = [1.0,\ 1.0,\ 0.5] \qquad h = \tanh(u) = [0.76,\ 0.76,\ 0.46]$$

$$z = W_2 h = [2.28,\ 0.76,\ -1.22]$$

Each neuron is a weighted sum of all inputs; row k of W is neuron k's weights. Logits are raw scores, any real number.

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$$

| | left | straight | right | sum |
|---|---|---|---|---|
| logit | 2.28 | 0.76 | −1.22 | |
| e^logit | 9.78 | 2.14 | 0.30 | 12.21 |
| prob | **0.801** | **0.175** | **0.024** | 1.000 |

exp makes values positive and exaggerates gaps; dividing by the sum normalises. Adding a constant to all logits changes nothing; only differences matter.

### 5.2 Sampling

```
0                         0.801         0.976  1
|────────── left ──────────|── straight ──|right|
```

Draw u ~ uniform[0, 1). u = 0.43 → left; 0.88 → straight; 0.99 → right.

- The probabilities are **trained** (they come from the weights). The random number u is **not**. Training moves the boundaries.
- With 0.98 / 0.01 / 0.01 you still pick a 1% action 1% of the time if you keep sampling. That is exploration. At deployment use **argmax**.

### 5.3 Log-likelihood

$$\log \pi_\theta(a \mid s) = \log \big[P_\theta(s)\big]_a$$

Index the probability vector at the action taken, take the log. Left: log 0.801 = −0.22.

```python
logits = net(s)
dist   = torch.distributions.Categorical(logits=logits)   # pass logits, not softmax (numerically stable)
a      = dist.sample()
logp   = dist.log_prob(a)                                 # -0.22
```

### 5.4 The softmax gradient

$$\frac{\partial \log p_a}{\partial z_k} = 1[k=a] - p_k$$

Derivation:

$$\log p_a = z_a - \log \sum_j e^{z_j}$$

$$\frac{\partial z_a}{\partial z_k} = 1[k=a] \qquad\qquad \frac{\partial}{\partial z_k}\log\sum_j e^{z_j} = \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k$$

```
onehot(left) = [1,      0,       0     ]
− p          = [0.801,  0.175,   0.024 ]
= gradient   = [0.199, −0.175,  −0.024 ]
```

To make a more likely: raise its own logit by 1 − p_a, lower each other logit by p_k. Already-likely actions get small pushes. Same as the cross-entropy gradient with the sign flipped.

### 5.5 Cross-entropy: the usual form of the same thing

What you remember from supervised learning is **cross-entropy / negative log-likelihood**. It is the same formula; only the source of the one-hot differs.

$$\text{CE} = -\sum_k y_k \log p_k \;\overset{y\text{ one-hot at }a}{=}\; -\log p_a \qquad\qquad \frac{\partial\,\text{CE}}{\partial z_k} = p_k - y_k$$

That gradient is our formula with the sign flipped (onehot − p = y − p).

| | Supervised classification | Policy gradient (categorical) |
|---|---|---|
| one-hot y comes from | the **true label** in the dataset | the **action the policy sampled** |
| loss | −log p_label | −A · log p_action |
| gradient w.r.t. logits | p − y | −A · (y − p) |
| weight per sample | always 1 | **A** (can be negative) |

Supervised: "make the correct answer more likely." RL: "make the action you took more likely **if it went well** (A > 0), less likely if it went badly (A < 0)."

Other forms you may remember, all with the same "prediction minus label" gradient:
- **Binary (sigmoid), e.g. click / no-click:** BCE = −[y log p + (1−y) log(1−p)], gradient p − y.
- **Soft labels** (label smoothing, distillation): y is not one-hot, e.g. [0.9, 0.05, 0.05]; same CE, same gradient p − y. One-hot is the special case.
- **Dataset log-likelihood (MLE):** log L = Σ log p_θ(y_i | x_i); maximising it = minimising average CE.
- **Gaussian log-likelihood becomes MSE:** with fixed σ, −log p = (y − μ)²/(2σ²) + const. So regression with MSE is Gaussian negative log-likelihood, which is why the Gaussian policy's gradient (a − μ)/σ² looks like a regression error.

One line: **the one-hot is the label.** Supervised learning gets it from the dataset; RL gets it from your own sampled action, and A decides whether to push toward it or away.

---

## 6. J, ∇J, the loss, and the update

### 6.1 Short version

- **J = expected total reward** (average over many episodes, not one step).
- **∇J = gradient = direction** to nudge each weight so J goes up.
- **Update:** θ ← θ + α ∇J.
- **Loss L = −A · log π** is only a trick so `loss.backward()` computes −∇J for you.

Hill picture: J is height, ∇J the uphill arrow, the update a step. L flips the hill so PyTorch can go "down". Gradient ascent on J = gradient descent on L.

### 6.2 Where J comes from: we define it

$$r_t = \text{e.g. } 1.0\cdot(\text{forward velocity}) - 0.1\cdot(\text{energy}) - 10\cdot(\text{fell})$$

$$R(\tau) = \sum_{t} \gamma^t r_t \qquad\qquad J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta}\big[R(\tau)\big]$$

It is an average because the policy (and the world) is random. θ sets the probabilities, which decide which episodes happen:

$$P(\tau\mid\theta) = \rho_0(s_0)\prod_t P(s_{t+1}\mid s_t,a_t)\;\pi_\theta(a_t\mid s_t)$$

Only the last factor contains θ.

### 6.3 Why not backprop reward directly

```
θ → net → probs → sample a → env.step(a) → reward
                     ✗            ✗
              (discrete, random)  (simulator not differentiable)
```

### 6.4 Policy gradient theorem (log-derivative trick)

One state:

$$J = \sum_a \pi_\theta(a|s)\,R(a) \;\Rightarrow\; \nabla J = \sum_a \pi_\theta\,\nabla\log\pi_\theta\,R(a) = \mathbb{E}_{a\sim\pi}\big[\nabla\log\pi_\theta(a|s)\,R(a)\big]$$

using ∇π = π ∇log π. Full trajectories: take the log of P(τ|θ); start-state and physics terms have no θ, so their gradients are zero. **The physics drops out.**

$$\nabla_\theta J = \mathbb{E}_\tau\Big[\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\,R(\tau)\Big]$$

Two variance cuts with the same expectation: use G_t (actions cannot affect past rewards), subtract a baseline V(s_t). Result:

$$\boxed{\nabla_\theta J = \mathbb{E}\Big[\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\cdot A_t\Big]}$$

Good action: push its log-prob up. Bad action: push it down. Like cross-entropy where the "label" is the action you happened to take, weighted by A.

### 6.5 From the gradient to the surrogate loss

A is a constant w.r.t. θ, so ∇ can be pulled out:

$$L(\theta) = -\frac{1}{N}\sum_i \log\pi_\theta(a_i\mid s_i)\cdot A_i \qquad\Rightarrow\qquad \nabla L = -\nabla J$$

The loss is reverse-engineered from the gradient. Its value means nothing; only its gradient does.

| | Supervised | Policy gradient |
|---|---|---|
| start from | a loss | an objective J |
| gradient by | autograd | derived by hand (log trick) |
| then | step | build surrogate L, autograd, step |
| loss value meaningful | yes | no |

```python
loss = -(logp * A.detach()).mean()
optimizer.zero_grad()
loss.backward()        # backprop: computes gradients, changes nothing
optimizer.step()       # Adam: changes the weights
```

### 6.6 How the softmax formula fits inside ∇J (chain rule)

The softmax formula is not a separate step; it is the first link of ∇J.

$$\frac{\partial J}{\partial \theta} = \underbrace{A \cdot \frac{\partial \log \pi}{\partial z}}_{\partial J / \partial z} \cdot \underbrace{\frac{\partial z}{\partial \theta}}_{\text{network part}}$$

∂J/∂z is the same J, differentiated w.r.t. the logits (a halfway point). Computed from the output end backward (backprop), because ∂J/∂z is only 3 numbers while ∂z/∂θ alone is huge.

```
θ ──► z ──► log π ──► J                forward
∂J/∂θ ◄── ∂J/∂z ◄── ∂log π/∂z          backward
   ③          ②            ①
```

---

## 7. Categorical: full worked training step

A = +2 (robot collected 7, critic expected 5). One sample, N = 1.

**① softmax link:** [0.199, −0.175, −0.024]

**② × A:**

$$\frac{\partial J}{\partial z} = [+0.398,\ -0.350,\ -0.048]$$

**③ network link.** g means "gradient of J w.r.t. this".

$$g_{W_2} = g_z\,h^\top, \qquad g_{b_2} = g_z$$

```
            h = [0.76   0.76   0.46]
left     +0.398 × h = [+0.302  +0.302  +0.183]
straight −0.350 × h = [−0.266  −0.266  −0.161]
right    −0.048 × h = [−0.036  −0.036  −0.022]
```

$$g_h = W_2^\top g_z = [+0.844,\ +0.048,\ +0.048]$$

$$g_u = g_h \odot (1-h^2) = [0.844(0.420),\ 0.048(0.420),\ 0.048(0.786)] = [+0.354,\ +0.020,\ +0.038]$$

$$g_{W_1} = g_u\,s^\top, \qquad g_{b_1} = g_u$$

```
            s = [1.0    0.5  ]
row 1   +0.354 × s = [+0.354  +0.177]
row 2   +0.020 × s = [+0.020  +0.010]
row 3   +0.038 × s = [+0.038  +0.019]
```

**Loss form:** L = −(2)(−0.22) = 0.44, all gradients flip sign.

**Update** (plain SGD, α = 0.1; Adam is the same direction with adaptive step sizes):

```
W2: left [2.030, 1.030, 0.018]  straight [−0.027, 0.973, −0.016]  right [−1.004, −0.004, −1.002]
b2: [+0.040, −0.035, −0.005]
W1: [1.035, 0.018]  [0.002, 2.001]  [1.004, −0.998]
b1: [+0.035, +0.002, +0.004]
```

**Check** (same state, new weights):

$$u = [1.079,\ 1.005,\ 0.509] \;\rightarrow\; h = [0.793,\ 0.764,\ 0.469] \;\rightarrow\; z = [2.445,\ 0.680,\ -1.274]$$

| | left | straight | right |
|---|---|---|---|
| before | 0.801 | 0.175 | 0.024 |
| after | **0.837** | 0.143 | 0.020 |

If A were −2, every sign flips and left shrinks.

---

## 8. Diagonal Gaussian policy (continuous actions, our robot)

"Diagonal": each joint has its own independent bell curve; covariance is diagonal, so σ is a vector of k numbers.

- **Mean:** a network μθ(s), same as the deterministic MLP.
- **Std, Way 1** (Spinning Up VPG/TRPO/PPO): a standalone learnable vector log σ, same in every state.
- **Std, Way 2:** a network log σθ(s), may share layers with the mean network.
- Store **log σ** because it is unconstrained; σ = exp(log σ) is always positive.

### 8.0 Why μ and σ: the concept map, design decisions, and common questions

Names: **μ (mu)** = mean, the centre of the bell ("where should this joint go?"). **σ (sigma)** = standard deviation, "std", the width ("how much should I explore around that?"). Code names: `log_std` (Spinning Up), `scale` / `std_param` (Brax), `init_noise_std` (its starting value).

```
                         POLICY  (state → action)
                    ┌──────────┴──────────┐
             DETERMINISTIC            STOCHASTIC
             a = μ(s)                 a ~ π(·|s): a distribution, then roll
                                          │
                       which distribution? depends on the ACTION TYPE
                            ┌─────────────┴─────────────┐
                     DISCRETE actions             CONTINUOUS actions
                     (left/right/jump)            (joint angles, any real number)
                            │                            │
                       CATEGORICAL                  GAUSSIAN
                     one prob per option       a bell curve per dimension
                     network → logits → p      network → μ (+ σ)
```

"Categorical or Gaussian?" is not a design preference; it follows from what the actions are. A finite list means categorical; real numbers mean Gaussian.

**Why two numbers.** A categorical distribution needs one probability per option. Continuous actions have infinitely many options, so you describe a **shape with a few numbers**; a Gaussian needs two per joint. For 12 joints the policy produces 12 μ's and 12 σ's. **μ is exactly the deterministic policy**; the Gaussian policy is "the deterministic answer plus learnable noise around it". σ → 0 gives the deterministic policy back.

**Design decisions that categorical does not have:**

| # | Decision | Common choice | Why |
|---|---|---|---|
| 1 | What the network outputs | μ | the "best guess" action |
| 2 | Should σ depend on the state? | no: one standalone vector (Way 1); Brax: yes (section 8.5) | simpler and stable vs flexible |
| 3 | Store σ or log σ? | log σ (or softplus) | σ must be positive; log σ can be anything |
| 4 | Joints correlated or independent? | independent (diagonal) | 12 σ's instead of a 12×12 matrix |
| 5 | Starting σ | 0.5 to 1.0 | enough noise to explore |
| 6 | Actions out of range? | clip, or squash with tanh | a Gaussian can produce any value; joints have limits |

**Questions you might have**

- **Why Gaussian and not another curve?** Simplest choice that does everything: two numbers per joint, sampling is `μ + σ·ε`, simple log-prob, smooth gradients. Others exist (Beta for bounded actions), but Gaussian is the default.
- **Couldn't I bin each joint angle and use categorical?** For one joint, yes (10 bins). For 12 joints that is 10¹² combinations, one logit each: impossible. Gaussian needs 24 numbers.
- **Why does μ come from the network but σ (usually) does not?** Where to put the leg depends on the state; how much to explore mostly does not, so one σ per joint trains more stably. State-dependent σ (Way 2) exists; Brax uses it.
- **Is σ a hyperparameter or learned?** Learned (the ε² − 1 rule). Only its *starting value* is a hyperparameter.
- **Who decides how much noise?** Training. A good sample close to μ shrinks σ; a good sample far away widens it. The entropy bonus stops it shrinking too fast.
- **Does ε come from the network?** No. ε ~ N(0, 1) comes from a random number generator and is never trained, like u in categorical. The network controls where (μ) and how wide (σ).
- **Why write μ + σ·ε instead of sampling directly?** Same thing; it just makes clear which parts are learned (μ, σ) and which is pure randomness (ε).
- **Do I need σ at deployment?** No: use μ.
- **What does "diagonal" lose?** Independent noise per joint, so no directly coordinated exploration; the mean network still coordinates the joints fully. Works fine in practice.
- **The Gaussian can output 5.0 rad. What happens?** The code clips or squashes with tanh into (−1, 1), then scales (`DEFAULT_POSE + 0.5 * action`); the PD controller and joint limits do the rest.
- **Is μ the "best action"?** The policy's current best guess. Early it is bad; training moves it toward actions with positive advantage.
- **Are categorical and Gaussian different algorithms?** No, plug-in choices of distribution. PPO, advantage, loss, backprop and Adam are identical. Three things change: network output, sampling, log-prob formula.
- **Which does our robot use?** Gaussian (12 continuous joint targets). Categorical shows up in games or high-level choices ("walk / turn / stop").

### 8.1 Formulas

$$a = \mu_\theta(s) + \sigma \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)$$

$$\log \pi_\theta(a|s) = -\frac{1}{2}\left(\sum_{i=1}^{k}\left(\frac{(a_i-\mu_i)^2}{\sigma_i^2} + 2\log\sigma_i\right) + k\log 2\pi\right)$$

| term | meaning |
|---|---|
| (a − μ)²/σ² = ε² | distance penalty, in std units |
| 2 log σ | width penalty: wider curve, lower density at any point |
| log 2π | constant, no effect on gradients |

Sum over joints because they are independent: product of probabilities → sum of logs.

$$\frac{\partial\log\pi}{\partial\mu_i} = \frac{a_i-\mu_i}{\sigma_i^2} \qquad\qquad \frac{\partial\log\pi}{\partial\log\sigma_i} = \varepsilon_i^2 - 1$$

- Mean gradient: pull μ toward the action taken (if A > 0). Plays the role of "onehot − p".
- σ gradient: good sample within 1σ → narrow; exactly 1σ → no change; beyond 1σ → widen. Exploration shrinks automatically.

### 8.2 Is σ = 0.5 too big?

Compare σ with the **action range**, not with μ. With range about [−1, 1], σ = 0.5 is noisy but centred (68% within ±0.5 of μ); σ = 2.0 would be near-random; σ = 0.1 near-deterministic.

| setup | initial σ |
|---|---|
| Spinning Up (log σ = −0.5) | ≈ 0.61 |
| Stable-Baselines3 (log σ = 0) | 1.0 |
| rsl_rl `init_noise_std` | 1.0 |

σ usually ends around 0.1–0.3; if it does not shrink, learning is likely stuck. In our code the action is scaled: `d.ctrl[:] = DEFAULT_POSE + ACTION_SCALE * action` with ACTION_SCALE = 0.5 (`src/demo_course.py:243`), so σ = 0.5 is 0.25 rad ≈ 14° of jitter. Our actual run (checked 2026-12-16 in `.venv/.../brax/training/networks.py` and `distribution.py`; Go1 config sets only layer sizes): Brax default `tanh_normal`. **One MLP whose head outputs 2 × act_dim numbers**, split into μ and σ-raw; σ = softplus(σ-raw) + 0.001 (state-dependent, "Way 2b"); sample x = μ + σ⊙ε, then a = tanh(x) to bound actions in (−1, 1). Inference uses tanh(μ).

### 8.3 Full worked training step (2 joints)

**Setup**

$$W_1 = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 1 & -1 \end{bmatrix},\; b_1 = 0 \qquad W_2 = \begin{bmatrix} 0.5 & 0 & 0 \\ 0 & 0 & -0.5 \end{bmatrix},\; b_2 = \begin{bmatrix} 0.02 \\ 0.03 \end{bmatrix} \qquad \log\sigma = [-0.693,\ -0.693]$$

**Stage 1, forward**

$$s = [1.0,\ 0.5] \quad u = [1.0,\ 1.0,\ 0.5] \quad h = [0.76,\ 0.76,\ 0.46] \quad \mu = [0.40,\ -0.20] \quad \sigma = [0.5,\ 0.5]$$

**Stage 2, sample** with ε = [0.6, −1.0]:

$$a = [0.40 + 0.5(0.6),\ -0.20 + 0.5(-1.0)] = [0.70,\ -0.70]$$

| | joint 1 | joint 2 |
|---|---|---|
| ε² | 0.36 | 1.00 |
| 2 log σ | −1.386 | −1.386 |
| log 2π | 1.838 | 1.838 |
| −½ × sum | −0.406 | −0.726 |

$$\log\pi(a|s) = -1.132$$

**Stage 3, environment and scoring:** joint target = DEFAULT_POSE + 0.5·a; A = 7 − 5 = +2.

**Stage 4, ∇J**

$$\frac{\partial\log\pi}{\partial\mu} = [0.30/0.25,\ -0.50/0.25] = [1.2,\ -2.0] \qquad \frac{\partial J}{\partial\mu} = [+2.4,\ -4.0]$$

$$\frac{\partial\log\pi}{\partial\log\sigma} = [-0.64,\ 0] \qquad \frac{\partial J}{\partial\log\sigma} = [-1.28,\ 0]$$

Backprop into the mean network:

```
g_W2:  joint 1  +2.4 × h = [+1.82  +1.82  +1.10]
       joint 2  −4.0 × h = [−3.04  −3.04  −1.84]
g_b2 = [+2.4, −4.0]
g_h  = W2ᵀ g_μ = [1.2, 0, 2.0]
g_u  = g_h ⊙ (1 − h²) = [0.504, 0, 1.572]
g_W1 = g_u sᵀ = [0.504, 0.252]  [0, 0]  [1.572, 0.786]
g_b1 = [0.504, 0, 1.572]
```

**Stage 5, loss:** L = −(2)(−1.132) = 2.264, ∇L = −∇J.

**Stage 6, update** (SGD, α = 0.01):

```
W2: [ 0.518,  0.018,  0.011]   b2: [ 0.044]
    [−0.030, −0.030, −0.518]       [−0.010]
W1: [1.005, 0.003]  [0, 2]  [1.016, −0.992]     b1: [0.005, 0, 0.016]
log σ: [−0.706, −0.693]  →  σ = [0.494, 0.500]
```

**Stage 7, check**

$$u = [1.011,\ 1.0,\ 0.535] \;\rightarrow\; h = [0.767,\ 0.762,\ 0.490] \;\rightarrow\; \mu = [0.46,\ -0.31]$$

| | before | after | action taken |
|---|---|---|---|
| μ joint 1 | 0.40 | **0.46** | 0.70 |
| μ joint 2 | −0.20 | **−0.31** | −0.70 |
| σ joint 1 | 0.500 | **0.494** | |
| log π(that action) | −1.132 | **−0.862** | |

Learning-rate lesson: with α = 0.1, μ1 jumps to about 1.02, overshooting 0.70. This is why PPO clips.

### 8.4 Code

```python
mu_net  = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(),
                        nn.Linear(64, 64), nn.Tanh(),
                        nn.Linear(64, act_dim))
log_std = nn.Parameter(-0.5 * torch.ones(act_dim))       # Way 1

mu   = mu_net(obs)
dist = torch.distributions.Normal(mu, log_std.exp())
a    = dist.sample()                    # μ + σ⊙ε
logp = dist.log_prob(a).sum(-1)         # SUM over joints (common bug to forget)

loss = -(logp * A).mean()
loss.backward(); optimizer.step()

a = mu_net(obs)                         # deployment: mean only
```

### 8.5 Three layouts for σ, and the forward pass for μ and σ

Is it two networks? Three possible layouts:

```
Way 1: ONE network + a standalone vector      (Spinning Up's PPO; rsl_rl)
  s ─► MLP ─► μ
       log σ = [learnable numbers, not a network]

Way 2a: TWO separate networks                  (rare)
  s ─► MLP_μ ─► μ
  s ─► MLP_σ ─► log σ

Way 2b: ONE network, output split in half      (Brax default = our project)
  s ─► MLP ─► [ μ (12) | σ-raw (12) ] ─► σ = softplus(σ-raw) + 0.001
```

Way 1 is **not** two networks: σ is just act_dim learnable numbers next to the network.

**Forward pass for μ** (same toy as 8.3; identical to the deterministic MLP, head rows = number of joints):

$$h = \tanh(W_1 s + b_1) = [0.76,\ 0.76,\ 0.46] \qquad \mu = W_2 h + b_2 = [0.40,\ -0.20]$$

**Forward pass for σ, per layout:**
- Way 1: no forward pass, read the parameter: log σ = [−0.693, −0.693] → σ = exp(log σ) = [0.5, 0.5]. Same in every state; still learned by gradients.
- Way 2a: a second MLP with its own weights: s → MLP_σ → log σ(s) → σ = exp.
- Way 2b: the head has **2 × joints** rows. For 2 joints it outputs 4 numbers `[0.40, −0.20 | 0.0, −0.5]`, and Brax makes σ positive with softplus(x) = log(1 + eˣ):

$$\sigma = \text{softplus}([0.0,\ -0.5]) + 0.001 = [0.694,\ 0.475]$$

Here σ **does** depend on the state.

**What our project actually runs** (checked in the installed Brax, `brax/training/networks.py` and `distribution.py`; the Go1 config sets only layer sizes): `distribution_type='tanh_normal'`, which is Way 2b plus a tanh squash. Toy, 2 joints:

| Step | Formula | Numbers |
|---|---|---|
| 1. trunk | h = MLP(s) | [0.76, 0.76, 0.46] |
| 2. head (2 × joints outputs) | [μ, σ-raw] | [0.40, −0.20 \| 0.0, −0.5] |
| 3. std | softplus(σ-raw) + 0.001 | [0.694, 0.475] |
| 4. sample, ε = [0.6, −1.0] | x = μ + σ⊙ε | [0.816, −0.675] |
| 5. squash to (−1, 1) | a = tanh(x) | [0.673, −0.588] |
| 6. to the motors | DEFAULT_POSE + 0.5·a | offsets +0.34, −0.29 rad |

Brax's log-prob includes a correction for the tanh Jacobian (it works on the pre-tanh sample). At inference, skip steps 3–4: a = tanh(μ) = [0.380, −0.197].

| | Way 1 | Way 2a | Way 2b |
|---|---|---|---|
| networks | 1 + a vector | 2 | 1 (double-width head) |
| σ depends on state? | no | yes | yes |
| used by | Spinning Up, rsl_rl | rare | **Brax (ours)** |
| σ positive via | exp | exp | softplus + 0.001 |

The rest of the math is unchanged. In Way 2b both gradients (μ and σ) flow back through the same trunk.

---

## 9. Actor-critic and what PPO changes

```
           ┌──► ACTOR  (policy) ──► μ (+ log σ)   "what to do"
state s ───┤
           └──► CRITIC (value)  ──► V(s)          "how good is this state", one number
```

μ and σ are **both actor**. The critic is a second network; its V(s) is the "5" in A = 7 − 5.

| | Actor | Critic |
|---|---|---|
| outputs | μ + log σ | V(s) |
| used for | choosing actions | computing A = G − V(s) |
| loss | PPO clipped policy loss | (V(s) − G)² |
| at inference | kept | thrown away |

PPO changes only the actor loss. Ratio of new to old probability:

$$r = \frac{\pi_{\text{new}}(a|s)}{\pi_{\text{old}}(a|s)} = e^{\log\pi_{\text{new}} - \log\pi_{\text{old}}}$$

$$L_{\text{actor}} = -\min\big(r \cdot A,\ \text{clip}(r,\ 0.8,\ 1.2)\cdot A\big)$$

An action may become at most ~20% more or less likely per batch; past that the gradient is zero. This is why log π_old is stored during rollout.

Toy: log π_old = −1.132, log π_new = −0.862, r = e^0.27 = 1.31 > 1.2, A > 0 → PPO stops pushing.

$$L = L_{\text{actor}} + c_1\,(V(s)-G)^2 - c_2\,H(\pi)$$

H is an entropy bonus that keeps σ from collapsing too early.

### 9.1 The critic network is just an MLP with one output

```
s ──► MLP (512, 256, 128) ──► Linear(128, 1) ──► V_φ(s)       e.g. 5.0
```

Head size 1: no softmax, no σ. V_φ(s) predicts the **return** (expected sum of future rewards), not one step's reward. The squared term (V_φ(s) − target)² is only the **training signal** for that network, ordinary MSE regression. V^π(s) is the true value (an ideal quantity); V_φ(s) is the network trying to approximate it; G or the GAE target is the label.

Which algorithms use what in the update:

| Method | Family | Scales updates by | Critic? |
|---|---|---|---|
| REINFORCE (raw) | policy gradient | G (raw return) | no |
| REINFORCE + baseline | policy gradient | G − V = A | yes, simple |
| A2C / A3C | actor-critic | A | yes |
| TRPO | actor-critic | A (GAE) | yes |
| **PPO (ours)** | actor-critic | A (GAE) + **clipping** | yes |
| DQN | value-based | learns Q, acts by argmax Q | Q only |
| SAC / TD3 / DDPG | actor-critic, off-policy | Q directly, not A | Q networks |

r, G, V, Q, J, π are definitions used by all of RL. Using A in the update is shared by modern on-policy policy gradients; **clipping is unique to PPO**.

### 9.2 Where the details live

Critic loss, the clipped loss step by step, GAE (and Brax's exact version), batch / minibatch / epoch, and the raw-vs-PPO summary are in `05_ppo.md` sections 1.1, 1.2, 3.1, 4.2, 5.1, 6.1 and 11. The raw baseline's own math is in section 14 below.

---

## 10. Pipelines

### Training (one iteration, repeated thousands of times)

```
① ROLLOUT  (no_grad)   for many robots × steps:
             μ, σ = actor(s);  V = critic(s)
             a = μ + σ⊙ε  (categorical: a ~ p)      ← action decided here
             store log π_old
             s', r = env.step(a)
② SCORE                G_t = r_t + γ r_{t+1} + ...;   A_t = G_t − V(s_t)
③ LOSS                 log π_new recomputed WITH gradients
                       actor: clipped ratio × A;  critic: (V − G)²;  − entropy
④ BACKPROP             loss.backward()   (softmax/Gaussian link, then network links)
⑤ ADAM                 optimizer.step()
→ back to ① with new θ
```

Rollout runs without gradients because the reward has not arrived yet; there is nothing to learn from at that moment.

Implementation note: this ①→⑤ order is conceptual. In Brax only log π_old, actions and rewards are stored at rollout; V, GAE and the critic target are recomputed with the current critic inside each minibatch's loss (`05_ppo.md` section 3.1).

Real scale: thousands of parallel robots × ~20 steps, several epochs over minibatches. Our actual Brax PPO values are in `LEARNING_GUIDE.md` (correction note at top) and `05_ppo.md`.

### Inference

```
observation ──► actor (frozen) ──► μ ──► DEFAULT_POSE + 0.5·μ ──► PD controller ──► motors
```

No reward, no randomness, no log π, no A, no loss, no backprop, no Adam, no critic, no σ. A fixed function from observation to action at 50 Hz (DT = 0.02). The observation can include the previous action and the command; the network has no other memory. Reward can still be computed in evaluation scripts to score the policy for you, but the policy never sees it.

### Comparison

| | Rollout | Update | Inference |
|---|---|---|---|
| forward | ✅ | ✅ | ✅ |
| σ / random draw | ✅ | ❌ (reuses stored a) | ❌ |
| action | μ + σ⊙ε (or sample p) | n/a | μ (or argmax) |
| log π | stored | recomputed | ❌ |
| reward / A | collected / computed | used | ❌ |
| backprop + Adam | ❌ | ✅ | ❌ |
| weights change | ❌ | ✅ | ❌ |
| critic | ✅ | ✅ | ❌ |

---

## 11. Categorical vs Gaussian

| | Categorical | Diagonal Gaussian |
|---|---|---|
| actions | pick 1 of N | k real numbers |
| network output | logits z → softmax p | mean μ (+ log σ) |
| randomness | u ~ uniform, lands in a region | ε ~ N(0, 1), shift from mean |
| log π | log p[a] | −½ Σ(ε² + 2 log σ + log 2π) |
| link gradient | onehot − p | (a − μ)/σ², and ε² − 1 for log σ |
| meaning | move probability toward a | move the mean toward a |
| deployment | argmax | μ |

Everything else (A, ∇J, loss, backprop, Adam, pipeline) is identical.

---

## 12. Misconceptions cleared in this session

| Misconception | Correction |
|---|---|
| "J is the loss" | J is expected reward (maximize). L is the surrogate loss (minimize), ∇L = −∇J. log π goes into L. |
| "The random number generator is trained" | No. u and ε stay random. Training moves the probabilities / mean / σ. |
| "The MLP outputs a next state" | It outputs one score (or mean) per action. Hidden vectors are features. |
| "The softmax formula is separate from ∇J" | It is the first chain-rule link of ∇J. |
| "σ larger than μ means random" | Compare σ with the action range, not μ. |
| "Actor-critic = μ and σ" | μ and σ are both actor; the critic outputs V(s). |
| "Inference uses reward" | No. Observation in, μ out. |
| "The −½ (three-term) formula is J" | It is **log π** for a Gaussian. J is a probability-weighted average of returns (section 13.4); log π appears inside ∇J. |
| "V^π is the reward" | V^π(s) is the expected **sum of future rewards** from s (a return), not one step's reward. |
| "A = G − V is a reward" | A is the **advantage**: how much better than usual this time went. Positive: make the action more likely. |
| "The usual policy is called a Gaussian distribution" | Two separate choices: the policy **distribution** (Gaussian / categorical) and the **algorithm** (REINFORCE, PPO...). Any pair works. |
| "The critic's output is the squared-error thing" | The critic outputs one number V(s); the squared error is only its training loss. |
| "One state is one batch" | One state is one **row**; a batch is the whole collected dataset (`05_ppo.md` section 6.1). |
| "The robot sees the reward" | Reward is never an input; it only shapes the weights during training. |

---

## 13. Vocabulary from Spinning Up Part 1: trajectory, return, J, value functions

### 13.1 Trajectory τ

A trajectory is the recording of **one episode**: every state, action and reward in order.

$$\tau = (s_0,\ a_0,\ r_0,\ s_1,\ a_1,\ r_1,\ s_2,\ \dots)$$

```
s0 ──a0──► s1 ──a1──► s2 ──a2──► s3 ...
     r0         r1         r2
```

For our robot one trajectory is one episode: up to 1000 control steps (20 s at 50 Hz), fewer if it falls. It is random because the policy samples its actions (σ⊙ε) and the world may be random, so two runs of the same policy give two different τ's. That is why J is an average over trajectories. In practice τ = episode, but PPO collects partial trajectories (20 steps per robot) and the critic's V stands in for "the rest of the episode".

### 13.2 Reward r_t: the score for one step

$$r_t = R(s_t,\ a_t,\ s_{t+1})$$

| Form | Depends on | Locomotion example |
|---|---|---|
| R(s) | state only | "is the body upright?" |
| R(s, a) | state + action | "penalty for large torques" |
| R(s, a, s′) | full transition | "how far did the robot move forward this step?" |

Our reward is a sum of such terms (velocity tracking, energy, falls); see `06_reward_design.md`. Spinning Up overloads the letter R: R(s, a, s′) is the reward function (one step), R(τ) is the return (whole trajectory); the argument tells them apart.

### 13.3 Return R(τ), discount

$$R(\tau) = \sum_{t=0}^{T} r_t \quad\text{(finite horizon, undiscounted)} \qquad\qquad R(\tau) = \sum_{t=0}^{\infty}\gamma^t r_t,\quad 0<\gamma<1 \quad\text{(infinite horizon, discounted)}$$

Worked numbers: rewards [1, 1, 1, 1, 1], γ = 0.9.

| t | r_t | weight γ^t | weighted |
|---|---|---|---|
| 0 | 1 | 1.000 | 1.000 |
| 1 | 1 | 0.900 | 0.900 |
| 2 | 1 | 0.810 | 0.810 |
| 3 | 1 | 0.729 | 0.729 |
| 4 | 1 | 0.656 | 0.656 |
| | | sum | **4.095** (undiscounted: 5) |

Why discount: (1) "cash now beats cash later"; (2) the sum stays finite: 1 per step forever gives Σγᵗ = 1/(1−γ) (10 for γ = 0.9, 100 for 0.99); (3) γ sets how far ahead the robot cares, horizon ≈ 1/(1−γ):

| γ | horizon | at 50 Hz |
|---|---|---|
| 0.9 | 10 steps | 0.2 s |
| **0.97 (ours)** | **~33** | **~0.67 s** (one or two gait cycles) |
| 0.99 | 100 | 2 s |

**The blur in practice:** we care about the undiscounted episode total (what the learning curve plots), but PPO computes V and A with γ = 0.97 (and λ), because discounted estimates are far less noisy. γ is mostly a tool for stable learning. Too low a γ and the robot will not avoid a fall it can see coming; too high and learning gets noisier and slower (0.97 to 0.99 is typical). We sum every step's reward, not just the final one, because walking well is about every step.

### 13.4 Probability of a trajectory, J, and the RL problem

$$P(\tau|\pi) = \rho_0(s_0)\prod_{t=0}^{T-1} P(s_{t+1}|s_t,a_t)\;\pi(a_t|s_t)$$

"The chance of one whole episode = chance of the start state × chance of each action × chance of each landing state, multiplied." ρ₀: start distribution (environment). P(s′|s, a): physics. π(a|s): **your policy**, the only factor that contains θ.

Toy 2-step episode: 1.0 × 0.8 × 0.9 × 0.7 × 1.0 = 0.504.

$$J(\pi) = \int_\tau P(\tau|\pi)\,R(\tau) = \mathbb{E}_{\tau\sim\pi}\big[R(\tau)\big] \qquad\qquad \pi^* = \arg\max_\pi J(\pi)$$

J is the probability-weighted average return. Toy:

| Trajectory | P(τ\|π) | R(τ) | P × R |
|---|---|---|---|
| walks well | 0.5 | 10 | 5.0 |
| stumbles | 0.3 | 4 | 1.2 |
| falls | 0.2 | −5 | −1.0 |
| | | **J =** | **5.2** |

Training shifts probability toward "walks well". **No −½ appears in J**; the −½ Gaussian formula is log π, a building block of ∇J (section 6.4). R(τ) is the score of **one** trajectory; J is the **average** over all of them. argmax means "the input that gives the biggest output", not the biggest value.

### 13.5 The four value functions

All answer "starting from here, how much return do I expect?"; two switches:

| | Follow **my current policy π** | Follow the **best possible policy** |
|---|---|---|
| Start in state s | V^π(s) | V*(s) |
| Start in s, force first action a | Q^π(s, a) | Q*(s, a) |

$$V^\pi(s) = \mathbb{E}_{\tau\sim\pi}\big[R(\tau)\mid s_0=s\big] \qquad Q^\pi(s,a) = \mathbb{E}_{\tau\sim\pi}\big[R(\tau)\mid s_0=s,\ a_0=a\big]$$

V* and Q* are the same with max over policies; they belong to Q-learning (DQN, SAC) and PPO does not use them. V^π is **our critic**; Q^π is concept-only (needed to define A).

Toy: state "standing still", two first actions, then the policy continues.

| First action | Q^π(s, a) |
|---|---|
| step forward | 8 |
| jump | 2 |

The policy picks step forward 75 % and jump 25 %:

$$V^\pi(s) = \mathbb{E}_{a\sim\pi}\big[Q^\pi(s,a)\big] = 0.75(8) + 0.25(2) = 6.5 \qquad\qquad V^*(s) = \max_a Q^*(s,a)$$

$$A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s):\quad \text{step forward } 8 - 6.5 = +1.5,\quad \text{jump } 2 - 6.5 = -4.5$$

In practice PPO does not know Q; it estimates A from rewards that came in plus the critic's V (A = G − V, or GAE).

**Why finite-horizon V needs time:** with 900 steps left, "standing upright" is worth a lot; with 5 left, almost nothing. So V would need V(s, t). With an infinite discounted horizon the future always looks the same, so V(s) suffices. Our project handles time-outs by the truncation-vs-termination distinction (`04_rl_core.md` section 8).

**Bellman:** V^π(s) = E[ r + γ V^π(s′) ]: "the value of your starting point is the reward you expect there plus the value of where you land." The optimal versions add a max over actions (skip for PPO). It is the recursion behind GAE's δ.

### 13.6 How all the terms link (with one toy)

```
r_t        one step's score                       "+1 for this step"
  │  add up from t onward (discounted)
  ▼
G_t        ACTUAL return from step t, one run      "this time I got 7 from here"
  │  average over many runs from the same state
  ▼
V^π(s)     EXPECTED return from state s            "from here I usually get 5"
  │  same, but force the first action
  ▼
Q^π(s,a)   EXPECTED return from s after action a   "after step-forward, usually 8"
  │  compare
  ▼
A = Q − V  ≈  G − V                               "this action beat my usual by +2"

R(τ) = G_0 (return of a whole trajectory);  J(π) = average of R(τ) = average of V^π(s₀) over start states
```

| Term | Formula | Random or average? | Who provides it |
|---|---|---|---|
| r_t | R(s_t, a_t, s_{t+1}) | one sample | your reward function |
| G_t | r_t + γr_{t+1} + ... | one sample | computed from the rollout |
| R(τ) | G_0 | one sample | computed from the rollout |
| V^π(s) | E[G_t \| s_t = s] | average | approximated by the **critic** |
| Q^π(s, a) | E[G_t \| s_t = s, a_t = a] | average | not computed in PPO |
| A | Q − V, estimated by G − V (or GAE) | estimate | rollout + critic |
| J(π) | E[R(τ)] | average | what PPO maximises |

Toy (γ = 1): the robot starts in state s three times.

| Run | rewards r | G (sum) |
|---|---|---|
| 1 | 2, 2, 3 | 7 |
| 2 | 1, 2, 1 | 4 |
| 3 | 2, 1, 1 | 4 |

V^π(s) = (7 + 4 + 4)/3 = **5** (the critic learns to output ≈ 5 by regressing on these G's). A for run 1 = 7 − 5 = **+2**; for runs 2 and 3 = 4 − 5 = **−1**. Subtracting V removes the "this state is just easy or hard" part, leaving "was the action itself good?"

### 13.7 Reading map: do I still need Spinning Up?

Not all of it; see `05_ppo.md` section 12 for the checklist. Of the pasted Part 1 material: return, value, Q, advantage, J are needed; the optimal V*/Q* and the max-Bellman equations are skippable for PPO; the MDP 5-tuple is vocabulary only.

---

## 14. The raw baseline in full: REINFORCE with a Gaussian policy (no critic, σ is a learned vector)

Terminology: the policy **distribution** (Gaussian) and the **algorithm** (REINFORCE, VPG, PPO...) are independent choices. This section is "Gaussian + REINFORCE". `05_ppo.md` section 1.1 lists what PPO adds.

**What exists:** one MLP for μ_θ(s) (head rows = joints), a standalone vector log σ, **no critic**. θ = {MLP weights, log σ}.

**The steps**

1. Forward: h = tanh(W₁ s + b₁), μ = W₂ h + b₂, σ = exp(log σ).
2. Sample (action decided here): a = μ + σ⊙ε, ε ~ N(0, I).
3. Log-probability: the Gaussian formula of section 8.1.
4. Run whole episodes, then returns: G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...
5. Weight per action, two options: plain A_t = G_t, or with a simple baseline A_t = G_t − Ḡ, where Ḡ is just the **average return in the batch** (no network needed).
6. Loss and gradient: L = −(1/N) Σ log π_θ(a_t|s_t) · A_t, so ∇L = −∇J. Links: ∂log π/∂μ_i = (a_i − μ_i)/σ_i² (then backprop into the MLP) and ∂log π/∂log σ_i = ε_i² − 1 (updates the vector directly).
7. One step θ ← θ − α ∇L, then **throw the data away**.

Toy: three runs from the same state, G = [7, 4, 4], Ḡ = 5, so A = [+2, −1, −1]. Run 1 (A = +2) is exactly the section 8.3 example: μ [0.40, −0.20] → [0.46, −0.31], σ₁ 0.5 → 0.494, log π −1.132 → −0.862 (α = 0.01).

**Weaknesses** (each fixed by one PPO addition, see `05_ppo.md` section 1.1):

| Weakness | Cause |
|---|---|
| noisy | A comes from one random return |
| crude baseline | Ḡ is one number for every state |
| one step per batch | the data is stale after one update |
| fragile step size | α = 0.1 sent μ₁ to about 1.02, overshooting 0.70 |
| needs whole episodes | G needs all future rewards |

**VPG with a critic** (A = G − V_φ(s), one step per batch) is the intermediate algorithm sometimes called vanilla policy gradient or close to A2C; PPO then adds GAE, the ratio, clipping and multiple epochs.

**Raw vs PPO in one table**

| | REINFORCE (raw) | PPO |
|---|---|---|
| Mean μ | MLP | MLP (same) |
| Std σ | standalone vector | vector **or** from the MLP (Brax: from the MLP) |
| Critic | none | V_φ network |
| Baseline | batch average Ḡ | V_φ(s), per state |
| Advantage | G − Ḡ | GAE from δ = r + γV(s′) − V(s) |
| Episodes | must finish | can be cut short |
| Objective | log π · A | min(ρA, clip(ρ)A) |
| Uses per batch | 1 | K × M |
| Stored log π_old | not needed | needed for the ratio |
| Entropy bonus | no | yes |
| Inference | μ | μ (tanh(μ) in Brax) |
