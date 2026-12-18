# Researcher framework: how to think about novelty

**Date:** 2026-12-18. Written for you as a new researcher; applied to the humanoid memory project in [01_direction_and_paper_idea.md](01_direction_and_paper_idea.md).

Core idea: novelty is not "nobody did exactly this". It means a reader learns something they could not have predicted from existing papers.

## 1. Kinds of contribution

| Type | Question it answers | Example in this project |
|---|---|---|
| New method | Can we do it a new way? | A new memory architecture |
| New combination | What happens when A meets B? | Fast off-policy training plus memory |
| **New understanding** | Why does it work, or when does it fail? | A probe of what the memory encodes |
| **Resolving a disagreement** | Who is right when papers conflict? | Transformer vs LSTM (papers disagree) |
| New evaluation | How should we measure it? | A per-stressor robustness scorecard |
| **Efficiency** | Same result, cheaper or faster | Cheapest memory that recovers most of the oracle |
| Negative or null result | What does not work, rigorously? | "Memory does not help against sensor noise" |

Bold rows suit a solo researcher with a small budget: they do not need scale, which is the moat of big labs.

## 2. Think in trade-offs

Every method sits somewhere on several axes at once:

```text
performance, robustness, training cost (steps, time, USD), inference cost (size, latency),
sample efficiency, simplicity, interpretability, safety
```

A result is novel if it (a) moves a point on the frontier (better on one axis without losing another), (b) exposes a trade-off nobody measured, or (c) shows that a supposed trade-off is not one.

- Distillation: move from an expensive model (transformer, privileged teacher) to a cheap one (small MLP); the question is how much performance is lost for the saving.
- Training time and cost: the cost axis of the frontier.
- Performance: the other axis.

## 3. How to find a gap

**Empty-cell method.** Table of methods against axes; fill each cell from papers you have read; empty cells are candidate gaps. "?" = not seen in the papers read so far (not proof that it is unknown).

| Design | Performance | Robustness per stressor | Train cost | Inference cost | Why it works |
|---|---|---|---|---|---|
| Frame stack | partly | ? | ? | ? | ? |
| GRU / LSTM | partly | ? | ? | cheap | ? |
| Transformer | yes (humanoid, 2303.03381) | ? | ? | higher | ? |
| Estimator head | yes (quadruped, DreamWaQ) | ? | ? | ? | partly |
| Distilled to MLP | ? | ? | ? | cheapest | ? |

Other ways to find gaps: papers that disagree (run the controlled version); flip an assumption ("everyone uses 8 GPUs": what happens on one?); scale down (does the finding hold small?); explain instead of just beating.

## 4. Six questions for every idea

1. What is the one-sentence claim?
2. Who are the three closest papers, and what is the exact difference? ("I did not find it" is not proof it does not exist.)
3. Is it falsifiable? What result would prove it wrong?
4. Is the comparison fair? Same budget, tuned baselines, several seeds, confidence intervals.
5. So what? Who would change what they do because of it?
6. Is the moat compute? If winning needs 8 GPUs, it is not for you.

## 5. Common mistakes

- Combining two things only because nobody has, with no reason they should interact.
- A gain with no ablation showing where it comes from.
- Overclaiming (simulation stated as real robot).
- A weak baseline.
- One lucky seed treated as a result.

## 6. This project through the lens

Weak framing: "memory helps humanoids" (already known).
Stronger framing (an efficiency claim, falsifiable, measurable):

> Under a fixed 136 USD budget, the cheapest memory design that recovers most of the oracle's robustness is X, and distilling it to a small MLP loses Y.

A probe of what each memory encodes adds the "why".

## 7. Contribution statement template

> We compare [designs] on [task] under [stressors] at a fixed budget of [cost]. We find [result]. This differs from [closest paper] in [one concrete way].
