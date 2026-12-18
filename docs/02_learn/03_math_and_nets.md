# 03. Math and neural networks: what is inside "the policy"

Created 2026-12-07 · Prerequisite: `02_fs_stack_vs_rl.md` · Next: `04_rl_core.md`
Assumes: calculus, probability, Gaussians, maximum likelihood, Laplace/z-transforms. Assumes **no** neural networks.
Source: `code/03_math_toys.py` (run; outputs quoted). Network shapes and parameter counts checked by building the real Brax networks (`brax/training/agents/ppo/networks.py`).

---

## 1. Notation, read aloud

| Symbol | Say it as | Meaning |
|---|---|---|
| `x ∈ ℝ⁴⁸` | "x is a list of 48 real numbers" | a vector |
| `θ` | "theta" | **all** adjustable numbers of a model, stacked |
| `f_θ(x)` | "f of x, with settings theta" | a function whose behaviour depends on θ |
| `π_θ(a \| o)` | "probability density of action a given observation o" | the policy |
| `a ~ π` | "a is drawn from pi" | random sample |
| `E[·]` | "expected value" | average over the randomness |
| `Σ_t` | "sum over time steps" | |
| `γ^t` | "gamma to the power t" | discount, 0 < γ < 1 |
| `∇_θ J` | "gradient of J with respect to theta" | vector of partial derivatives; points uphill |
| `θ ← θ + η∇J` | "nudge theta uphill by step size eta" | gradient ascent |

---

## 2. A neural network is a function with many knobs

You have fitted `y = wx + b` by least squares. That is a function with two **parameters**.

> **parameter (weight, bias)**: an adjustable number inside the function. Training means choosing these numbers.

A neural network stacks this idea: *matrix times vector, plus vector, then a simple nonlinearity*, repeated.

```text
 h1 = φ(W1 x + b1)
 h2 = φ(W2 h1 + b2)
 y  =    W3 h2 + b3
```

> **layer**: one `W x + b` (plus φ). **hidden layer**: a layer whose output is only used internally.
> **activation φ**: a fixed nonlinear function applied element by element. Without it, stacked layers collapse into one matrix (a product of linear maps is linear).

Brax uses **swish**: `φ(z) = z · σ(z)`, where `σ(z) = 1/(1+e^(−z))`. It is near 0 for very negative z, near z for large positive z, and smooth.

> **Analogy.** A Fourier series builds a complicated signal by adding many simple basis functions with chosen coefficients. A network also builds a complicated function from simple pieces, but the "basis functions" are themselves learned, not fixed sines.

### 2.1 A tiny network by hand: 2 inputs, 2 hidden, 1 output

```text
 x1=1.0 ──┬──► (h1) ──┐
          ╳           ├──► (y)
 x2=0.5 ──┴──► (h2) ──┘

 W1 = [[ 0.8, −0.4],    b1 = [ 0.1,      W2 = [1.5, −1.0]    b2 = 0.2
       [ 0.2,  0.6]]          −0.1]
```

```text
 z1 = 0.8·1.0 − 0.4·0.5 + 0.1 = 0.700      h1 = swish(0.7) = 0.7 · 0.668 = 0.4677
 z2 = 0.2·1.0 + 0.6·0.5 − 0.1 = 0.400      h2 = swish(0.4) = 0.4 · 0.599 = 0.2395
 y  = 1.5·0.4677 − 1.0·0.2395 + 0.2 = 0.6621
```

This network has 4 + 2 + 2 + 1 = **9 parameters**.

### 2.2 The real Go1 policy

```text
 48 ──► 512 ──► 256 ──► 128 ──► 24
 obs    swish   swish   swish   (12 means, 12 spreads)
```

Parameters per layer = inputs × outputs + outputs:

| Layer | Calculation | Count |
|---|---|---|
| 48→512 | 48·512 + 512 | 25,088 |
| 512→256 | 512·256 + 256 | 131,328 |
| 256→128 | 256·128 + 128 | 32,896 |
| 128→24 | 128·24 + 24 | 3,096 |
| **policy** | | **192,408** |
| **value network** (123→512→256→128→1) | | **227,841** |

So "the policy" is: **192,408 numbers plus the recipe above**. Nothing more.

**Why 24 outputs for 12 joints?** For each joint the network outputs a mean and a spread of a Gaussian (section 6).

> **observation normalisation**: before entering the network each observation entry is shifted and scaled, `(x − running mean) / running std`, so that joint velocities (large numbers) do not drown gravity components (small). Config: `normalize_observations=True`.

---

## 3. Training = choosing θ to optimise a number

> **loss**: a number measuring how bad the current θ is (to be minimised). In RL we usually speak of an **objective** J to be maximised. Same thing with a sign flip.

**Gradient descent:** `w ← w − η ∂L/∂w`.

Example: `L(w) = (2w − 6)²`, best value `w = 3`. Gradient `4(2w − 6)`. Step size η = 0.05:

| k | w | L | gradient |
|---|---|---|---|
| 0 | 0.000 | 36.00 | −24.0 |
| 1 | 1.200 | 12.96 | −14.4 |
| 2 | 1.920 | 4.67 | −8.64 |
| 3 | 2.352 | 1.68 | −5.18 |
| 4 | 2.611 | 0.60 | −3.11 |

**Your z-transform view.** The error `e = w − 3` obeys `e_{k+1} = (1 − 8η) e_k`: a first-order discrete system with pole `z = 1 − 8η`. At η = 0.05, z = 0.6, so it converges. It is stable only for `|1 − 8η| < 1`, that is `0 < η < 0.25`. Above that, training **diverges**. That is why the **learning rate** (`learning_rate = 3e-4` in our config) matters.

> **backpropagation**: the chain rule applied layer by layer, from the output backwards, to get ∂L/∂(every parameter) in one pass. In the tiny network, `∂y/∂W2[0] = h1 = 0.4677`. JAX does this for you.

> **minibatch**: instead of using all data for each step, use a random chunk. Noisier, much cheaper. **Adam**: the usual refinement of gradient descent that adapts the step size per parameter.

---

### 3.1 Who does what

```text
 network + weights = the policy ── acts ──► environment ── observations, rewards ──► PPO: loss
        ▲                                                                              │
        └──── Adam updates the weights ◄──── gradient ◄──── backpropagation ◄──────────┘
```

Backprop **computes** the gradient; Adam **uses** it to change the weights. PPO and backprop are not alternatives: PPO defines the loss that backprop differentiates.

| | Your ranking transformer | Go1 policy |
|---|---|---|
| input | user, item and context features | 48 observations |
| architecture | attention + MLP blocks | MLP only |
| data | logged interactions | the policy's own attempts |
| signal | labels (click, purchase) | reward |
| loss | ranking or cross-entropy | PPO clipped loss + value error − entropy |
| backprop, Adam-type optimizer | yes | yes (Adam) |

**Why an MLP.** The input is a short fixed vector, with no images (CNN) and no long history (RNN, transformer).

## 4. Why RL is not ordinary supervised learning

| | Supervised (your recommender) | RL |
|---|---|---|
| Data | given: (input, correct answer) | collected by the policy itself |
| Feedback | "the answer was X" | "that scored 0.53" |
| Correct action known? | yes | **no** |
| Data distribution | fixed | changes as the policy changes |
| Delay | none | reward may reflect actions taken long ago |

> **Analogy.** Supervised learning is marking an exam with the answer key. RL is being told only your total score, and having to work out which answers to change.

So there is no label to subtract the output from. We need another way to get a gradient.

---

## 5. The trick: a gradient from scores only

We want to maximise `J(θ) = E_{a~π_θ}[R(a)]`. We cannot differentiate R: it is a simulator, a black box. But the **distribution** depends on θ, and we can differentiate that:

```text
 ∇J = ∇ ∫ π_θ(a) R(a) da
    = ∫ ∇π_θ(a) R(a) da
    = ∫ π_θ(a) [∇ log π_θ(a)] R(a) da          since ∇π = π ∇log π
    = E[ R(a) · ∇ log π_θ(a) ]
```

**In words:** sample actions, see their scores, and push up the log-probability of each action in proportion to its score.

**Your MLE view.** Maximum likelihood maximises `Σ log π_θ(a_i)` over observed data. Policy gradient maximises a **score-weighted** log-likelihood, `Σ R_i log π_θ(a_i)`, over data you generated yourself: "make the good outcomes more likely".

### 5.1 Baselines

Since `E[∇ log π] = ∫∇π = ∇1 = 0`, we can subtract any constant b without bias:

```text
 ∇J = E[ (R − b) ∇ log π ]
```

With `b` = the average score, above-average actions become more likely and below-average ones less likely. Same expectation, much less noise. In file 04, `R − b` becomes the **advantage**.

---

## 6. A one-parameter policy, by hand

Setup: one action `a`. Policy `a ~ N(μ, σ²)`, σ = 0.3 fixed, learn μ. Hidden best action 0.7. Score: `R(a) = exp(−(a−0.7)²/0.25)`, the same shape as our tracking reward. The learner is **never told** 0.7.

For a Gaussian, `∂ log π / ∂μ = (a − μ)/σ²`.

Start μ = 0. Two samples: `a = +0.3` and `a = −0.3`.

| a | R(a) | R − b (b = 0.2728) | (a−μ)/σ² | product |
|---|---|---|---|---|
| +0.3 | 0.5273 | +0.2545 | +3.33 | 0.848 |
| −0.3 | 0.0183 | −0.2545 | −3.33 | 0.848 |

Gradient estimate = average = **0.848**. With η = 0.1: μ becomes **0.085**. It moved towards 0.7 without knowing 0.7 exists.

Repeating with 64 samples per update (script part 5):

| update | μ | mean score |
|---|---|---|
| 0 | 0.000 | 0.261 |
| 20 | 0.636 | 0.762 |
| 40 | 0.692 | 0.763 |
| 100 | 0.684 | 0.746 |

> **Pause and predict.** μ is essentially at the optimum. Why is the mean score about 0.76 and not 1.0?
> *(Because actions are still random. For x ~ N(0, σ²), E[exp(−x²/0.25)] = 1/√(1 + 2σ²/0.25) = 1/√1.72 = 0.762. Exploration has a price. A real policy learns to shrink σ, and at test time uses the mean only.)*

**This is the core of PPO.** PPO adds: a network in place of the single μ, an advantage in place of `R − b`, and a limit on how far each update may move (file 05).

### 6.1 One detail of the real policy: tanh

Brax uses a **tanh-normal** distribution:

```text
 network → (μ, s) for each joint
 σ = softplus(s) + 0.001            softplus(s) = ln(1+e^s), always positive
 u ~ N(μ, σ²)                       raw sample
 a = tanh(u)                        squashed into (−1, 1)
```

So an action can never exceed ±1, that is ±0.5 rad from the default pose (file 01). The log-probability gets a correction term for the squashing (change of variables); the library handles it. At evaluation, `a = tanh(μ)`.

---

## 7. Run it

```bash
python3 docs/02_learn/code/03_math_toys.py
```

Try: set `lr = 0.3` in part 2 and watch it diverge (pole z = −1.4). Set σ = 0.05 in part 5 and see learning slow down at the start.

## 8. Misconceptions

| You might think | Actually |
|---|---|
| "A network has rules inside" | only numbers and a fixed recipe |
| "Training uses the right actions" | there are none; only scores |
| "More parameters = the robot is smarter" | capacity helps only with enough data and a good reward |
| "The gradient goes through the simulator" | not in PPO; it goes through log π only |
| "Randomness is a bug" | it is how new behaviour is found |

## 9. Self-check
1. How many parameters has a layer mapping 10 inputs to 4 outputs?
2. For `L = (2w−6)²`, what happens at η = 0.125?
3. Why can we subtract a baseline from R?
4. In section 6, if both samples had scored the same, what would the gradient be?
5. Why can an action never be larger than 1?

<details><summary>Answers</summary>

1. 10·4 + 4 = 44.
2. Pole z = 1 − 8·0.125 = 0: it reaches w = 3 in one step.
3. E[∇log π] = 0, so a constant times it averages to zero.
4. R − b = 0 for both, so zero: no information about direction.
5. The sample is passed through tanh.
</details>

## 10. Glossary
activation · Adam · backpropagation · baseline · gradient · hidden layer · layer · learning rate · loss / objective · minibatch · neural network · normalisation · parameter · softplus · swish · tanh-normal
