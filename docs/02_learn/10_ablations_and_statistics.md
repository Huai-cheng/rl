# 10. Ablations and statistics: what we may claim

Created 2026-12-07 · Prerequisite: `07_curriculum_and_randomization.md` · Next: `11_reading_the_papers.md`
Source: `../journal/attempts-index.md` rows 23–28; training times from the journal; evaluation-practice paper (`2024_empirical_science_eval.pdf`, passages searched).
Worked statistics examples use **made-up numbers** and say so.

---

## 1. Status today: no ablation has been completed

| What was run | What it is | Why it is not an ablation result |
|---|---|---|
| Baseline | reference | one seed |
| A: range 4.0 from scratch | screening run | one seed; no pass rule beforehand |
| B: warm start, range 3.5 | screening run | one seed; **+103M steps** confounds the range change; first judged with a wrong test |
| C: B with σ = 1.0 | screening run | one seed; prediction written, no numeric pass rule |
| Payload sweep | diagnostic | one seed per policy; inherits B's confound |

The ablations in `PLAN.md` (curriculum, domain randomisation, air-time reward) are **not run**.

> **screening run**: a cheap single run to decide whether an idea deserves a proper test. Useful, but it is a hint, not a finding.

> **Naming trap.** "Experiments A, B, C" (journal) and "ablations A, B, C" (`PLAN.md`) are different things. Below, planned ablations are **AB-0 to AB-5**.

---

## 2. What an ablation is

> **ablation**: remove or change **one** ingredient, keep everything else equal, and measure the difference.

> **confound**: a second thing that changed together with the first, so you cannot tell which caused the effect.

B vs baseline changed two things:

```text
 baseline:  range 1.5,  206M steps
 B:         range 3.5,  309M steps       ← range AND steps
 control:   range 1.5,  309M steps       ← missing; separates them
```

---

## 3. Seeds: the unit of repetition

> **seed**: the starting number of the random generator. It fixes initial weights, commands, noise and sampling.

Two trainings with different seeds can end with noticeably different robots.

> **The most common mistake.** We evaluate with 128 robots. Those are **128 tests of one policy**, not 128 experiments. They tell you how well *that policy* performs, and nothing about whether *the training method* would do it again. For comparing methods, **n = number of training seeds**.

---

## 4. The statistics you need

For one setting with n seeds giving values x₁..xₙ (one number per seed):

```text
 mean  m = Σx / n
 std   s = √( Σ(x − m)² / (n − 1) )
 standard error  SE = s / √n          uncertainty of the mean
```

For a difference between settings P and Q:

```text
 SE_diff = √( s_P²/n_P + s_Q²/n_Q )
```

**Worked example (made-up numbers).** Tracking RMSE in m/s, lower is better, 5 seeds:

```text
 control:  0.30 0.26 0.34 0.28 0.32   → m = 0.300, s = 0.032
 change:   0.22 0.27 0.19 0.25 0.22   → m = 0.230, s = 0.031

 difference = 0.070,   SE_diff = √(0.032²/5 + 0.031²/5) = 0.020
 difference / SE_diff = 3.5   → passes "more than 2 SE"
```

Cautions:
- With few seeds, "2 SE" is lenient. A 95 % interval needs a multiplier of about 2.3 with 5 seeds per group and about 2.8 with 3 (Student t).
- **How many seeds?** Rough rule for 80 % power at 5 % significance: `n ≈ 16 × (s/d)²` per group, where d is the smallest difference you care about. With s = 0.03 and d = 0.05: n ≈ 6.
- Testing many things at once produces false winners. Choose **one primary metric**.
- For failure counts, report the count and an interval, not only a percentage.

---

## 5. The keep rule (your FS-AI method)

> Keep a change only if the **primary metric** improves by more than 2 SE **and** no guard metric gets worse.

> **pre-registration**: write the question, metric, rule and seed count **before** seeing results.

| Role | Metric (fixed commands, flat ground) |
|---|---|
| **Primary** | vx tracking RMSE at 2.5 m/s, ramped (inside the motor-speed range, mostly) |
| Guard | failure rate (flipped, or low body for >10 % of time) |
| Guard | share of steps beyond joint-speed limits |
| Guard | standstill-start speed at 2.0 m/s |
| Guard | lateral and yaw tracking; heading drift |
| Report only | top ramp speed, cost of transport |

Never use training reward to compare settings with different rewards or command ranges.

---

## 6. Proposed ablations (**not yet agreed**)

| ID | Question | Settings | Needs |
|---|---|---|---|
| **AB-0** | Is B's gain from the range or the extra steps? | continue each baseline 100M: range 1.5 vs 3.5 | commands only |
| AB-1 | Staged curriculum vs one jump | 1.5→2.5→3.5 vs 1.5→3.5, equal total steps | commands only |
| AB-2 | Domain randomisation | on vs off | `--domain_randomization`; test with friction and payload sweeps |
| AB-3 | Air-time reward | `feet_air_time` 0.1 vs 0 | config override |
| AB-4 | Joint-speed penalty | with vs without | new reward term in `src/` |
| AB-5 | Velocity in the observation | present vs removed | environment change |

**Run AB-0 first.** Every claim about B depends on it.

### Cost on your laptop

A 200M-step run took about 29 min; 100M about 16 min.

| AB-0 with 5 seeds | Runs | Time |
|---|---|---|
| extra baselines (seeds 1–4) | 4 × 29 min | ≈ 2 h |
| continuations, range 1.5 | 5 × 16 min | ≈ 1.3 h |
| continuations, range 3.5 (seed 0 exists) | 4 × 16 min | ≈ 1 h |
| **total** | 13 | **≈ 4.5 h**, no cloud needed |

Each continuation starts from **its own seed's** baseline, so the pairs are matched.

---

## 7. Template: fill in before launching

```text
ID:            AB-0                          Date written:
Question:
One change:
Held equal:    steps, num_envs, reward, evaluation harness version
Hypothesis:
Primary metric and direction:
Guards:
Keep rule:     > 2 SE on primary, no guard worse by more than ____
Seeds:         0 1 2 3 4
Exact commands:
Result (all seeds, mean, SE):
Decision:      keep / reject / inconclusive
```

"**Inconclusive**" is a legitimate outcome.

---

## 8. Reporting
The evaluation-practice paper asks for: experimental conditions, several metrics besides success rate, statistical analysis, and a description of failure modes. In practice: number of seeds, every seed's value, what failed and how, and videos including bad ones.

## 9. Misconceptions

| You might think | Actually |
|---|---|
| "128 robots means n = 128" | n is the number of training seeds |
| "The best seed shows what the method can do" | report all seeds |
| "No significant difference means no difference" | possibly too few seeds |
| "I can pick the metric after looking" | that finds winners by chance |

## 10. Self-check
1. Why is B vs baseline confounded?
2. Three seeds give 2.1, 2.5, 2.3. Mean and SE?
3. Why does AB-0 continue each seed from its own baseline?
4. The primary metric improves by 3 SE but failures double. Keep?

<details><summary>Answers</summary>

1. Both command range and training steps differ.
2. Mean 2.30, s = 0.20, SE = 0.20/√3 = 0.115.
3. To remove baseline-to-baseline variation from the comparison.
4. No: a guard got worse.
</details>
