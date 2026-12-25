# Week 20 teaching guide: what a group baseline does and does not cancel

**Course navigation:** [Week 19](../week-19-dpo-zoo/teaching_guide.md) ← **Week 20 / 26** → [Week 21](../week-21-reward-hacking-oversight/teaching_guide.md)

[Routes](../docs/LEARNING_MAP.md) · [All weeks](../docs/STUDY_GUIDE.md#week-by-week-teaching-guides) · [Notation](../docs/GLOSSARY.md) · [Progress](../docs/PROGRESS.md)

[Lecture PDF](notes.pdf) · [Workbook](workbook.ipynb) · [Extended reading PDF](extended_reading.pdf)

**You are here:** What information does a within-prompt baseline remove?

**Recall first:** [Week 07](../week-07-policy-gradients/teaching_guide.md), [Week 18](../week-18-rlhf-ppo-llm/teaching_guide.md). If unfamiliar, use the [repair tasks](../docs/LEARNING_MAP.md#if-a-prerequisite-is-missing).

**Visual anchor:** [See the connected diagram](../docs/CONCEPT_ATLAS.md#llm-training-keep-four-roles-separate). Use it to explain the mechanism before the derivation.

Use with [the notes](notes.tex) and [the workbook](workbook.ipynb).
All numerical cases below are finite examples whose expectations can be enumerated.

**Try it on one GPU.** [Train an LLM with online rewards](../llm-lab/lessons/06-online-rloo.md).
Predict the advantages for four recorded answers, then run the same estimator
on your own adapter. [Lesson 4](../llm-lab/lessons/04-preferences-and-rewards.md)
connects DPO to online rewards. Check the [verifier](../llm-lab/llm_lab/data.py)
and [generation evaluation](../llm-lab/llm_lab/evaluate.py) for cutoff failures.

**Statistics companion:** [Zero-sum coefficients do not imply a zero policy gradient](#statistics-bridge-zero-sum-coefficients-do-not-imply-a-zero-policy-gradient) · [Expectation and variance](../docs/statistics/02-expectation-variance.md) · [Resampling and dependence](../docs/statistics/05-resampling-dependence.md) · [Textbook source map](../docs/statistics/SOURCES.md).

**Start here.** Calculate RLOO and GRPO coefficients within one prompt, then multiply them by actual score gradients before comparing estimator variability.

## Learning bridge

Follow [the staged learning path](../docs/LEARNING_PATH.md) when a topic is new.

- **Carry forward:** Retrieve week 7’s baseline cancellation and [week 18’s](../week-18-rlhf-ppo-llm/teaching_guide.md) sampled response probabilities.
- **Add one difficulty:** A group of attempts supplies a within-prompt reference. Verify the answer parser separately: correct algebra cannot repair an incorrect reward label.
- **Try after the worked example:** Use [the finite group-baseline exercises](project/solutions.py). For two rewards (1,0), predict the leave-one-out advantages, then ask whether the positive one certifies genuine answer quality. The browser preference toy explains pair comparison, not GRPO/RLOO training.

<details><summary>Check your prediction</summary>

The advantages are (1,−1): each reward is compared with the other attempt. They certify only relative verifier reward; a flawed parser could reward the wrong answer.

</details>

**Carry it onward:** Suppose all three students learn to pass a mistaken marking rule. The baseline arithmetic remains correct. [Week 21](../week-21-reward-hacking-oversight/teaching_guide.md) asks for a second measure that could reveal what happened to the work itself.


## Choose your explanation depth

What leaving one response out actually changes. Open the layer you need, then continue to the complete derivation and examples below.

<details class="explanation-layer">
<summary>1 · Intuition</summary>

To judge one sampled answer, RLOO compares its reward with the other answers to the same prompt. Leaving the current answer out matters for the baseline argument. Group standardisation adds another change: it scales prompts by their observed reward spread.

</details>

<details class="explanation-layer">
<summary>2 · A numerical case</summary>

For rewards **[1, 0, 1, 0]**, the group mean is **0.5**. Centred rewards are **[0.5, −0.5, 0.5, −0.5]**; leave-one-out advantages are **[2/3, −2/3, 2/3, −2/3]**. Population-standard-deviation GRPO gives approximately **[1, −1, 1, −1]**, with the exact value depending on epsilon.

</details>

<details class="explanation-layer">
<summary>3 · Derivation and assumptions</summary>

For $G>1$, $b_{-i}=(G\bar r-r_i)/(G-1)$, so $r_i-b_{-i}=G(r_i-\bar r)/(G-1)$. The coefficients sum to zero exactly. Conditional independent sampling and a score-function identity justify an action-independent leave-one-out baseline. This algebra alone says nothing about which full gradient estimator has lower variance: the score vectors also matter.

</details>

**Investigate in Jupyter.** Open [Exercise 2](workbook.ipynb#cell-11) and [Exercise 3](workbook.ipynb#cell-14), referencing `project.solutions.exercise_2` and `exercise_3`. Verify the arrays above, then use **[1, 1, 1, 1]** and expect all-zero relative advantages. Keep each prompt on its own row; centring across unrelated prompts changes the estimator. In [Exercise 4](workbook.ipynb#cell-17), remember that its output is coefficient variance, not variance of the complete policy gradient.

## Mechanism at a glance

```mermaid
flowchart LR
    P["One prompt"] --> G["Independent sampled completions"]
    G --> R["Verifier rewards"]
    R --> B["Group-relative coefficients"]
    B --> S["Coefficients times sequence scores"]
```

**Read the diagram:** Zero-sum coefficients need not produce a zero gradient because sequence score gradients differ. If rewards all tie, centred reward coefficients are zero.

## Before starting

Recall the score-function gradient from week 7 and token/sequence probability from week 18.
A verifier supplies the reward; RLOO and GRPO specify how that reward enters an update.
A correct advantage calculation cannot repair an incorrect answer parser.
An outcome reward scores a whole completion, even when its coefficient is broadcast to tokens.

## Analogy: several attempts at the same puzzle

Hand three students sealed copies of the same puzzle. Each chooses a solution independently, using the same strategy, before anyone sees another student's work.

| Classroom comparison | Mathematical object |
|---|---|
| One puzzle | Fixed prompt `x` |
| Independent attempts | Completions `y_1,...,y_G` sampled from one policy |
| Marks | Rewards `r_1,...,r_G` |
| Mean of all *other* marks | Leave-one-out baseline `b_i` |
| Mark minus peer mean | RLOO advantage |
| Deviation divided by the group's standard deviation | GRPO advantage |

The marks are 1, 1 and 0. For the first student the other two marks average 0.5, so the advantage is $1-0.5=0.5$. The second student also gets 0.5. The third sees a peer mean of 1 and gets −1. If the teacher corrects the first mark, its own peer baseline stays at 0.5. A baseline computed from all three marks would move. This is the independence used in the proof, conditional on the puzzle.

If everyone earns 1, all three advantages vanish. The teacher can still report 100% success. The group comparison measures differences between attempts, while the success rate measures how often the task was solved.

The comparison is within one puzzle; pooling easy and difficult puzzles changes the baseline.
The analogy's independence matters: copying another attempt or sampling without replacement
changes the argument below. Similar outputs are allowed; probabilistic independence is the assumption.
The teacher can still mark the wrong answer as correct if the marking rubric is flawed.

## Derivation: why excluding the current sample matters

Fix `x`, let `y_i` be i.i.d. from `p_theta`, and let reward `r(y)` have no direct parameter dependence.
Define the sequence score `S_i=grad_theta log p_theta(y_i|x)`.
Assume the expectations below exist and `G>=2`.
The desired gradient is `g=E[r_i S_i]`.

1. The score has mean zero:

   $$\mathbb E[S_i]=\sum_y p_\theta(y)\nabla\log p_\theta(y)
   =\nabla\sum_y p_\theta(y)=0.$$

2. Form `b_i=sum_{j≠i} r_j/(G−1)`. It is independent of `y_i` conditional on the prompt.
   Thus `E[b_i S_i]=E[b_i] E[S_i]=0`.

3. Subtracting it preserves the gradient:

   $$\mathbb E[(r_i-b_i)S_i]=g.$$

4. Rewrite it for efficient implementation:

   $$A_i^{RLOO}=\frac{G}{G-1}(r_i-\bar r).$$

5. A mean including `r_i` instead gives

   $$\mathbb E[(r_i-\bar r)S_i]=(1-1/G)g.$$

A fixed group size permits correcting this scale with `G/(G−1)`.
Dividing by a **random reward-dependent** standard deviation does more than a fixed rescaling.
GRPO's zero-sum coefficients do not prove an unbiased reward gradient or a bound on group probability.
[RLOO's paper](https://arxiv.org/abs/2402.14740) revisits sequence-level REINFORCE;
[DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces group-relative optimisation.

## Worked example 1: four completions, three kinds of coefficient

**Predict.** In group rewards `(1,0,0,0)`, the successful completion should have a
positive coefficient and the others negative coefficients.

1. Mean reward: `r_bar=1/4=0.25`.
2. Centred rewards: `(0.75,−0.25,−0.25,−0.25)`.
3. RLOO baseline for the success is `0`; its advantage is `1`.
   Each failure's peer baseline is `1/3`; its advantage is `−1/3`.
4. Population group variance is
   `(0.75²+3×0.25²)/4=0.1875`; standard deviation is `sqrt(3)/4≈0.433013`.
5. Ignoring a tiny numerical epsilon, GRPO advantages are
   `(sqrt(3),−1/sqrt(3),−1/sqrt(3),−1/sqrt(3))`
   `≈(1.732051,−0.577350,−0.577350,−0.577350)`.

**Interpret.** These arrays share signs and sum to zero, but their scales differ.
With all rewards `(1,1,1,1)` or `(0,0,0,0)`, the centred numerator is zero:
all reward advantages are zero. Dividing by epsilon does not create a learning signal.
A KL term can still update the policy when the verifier advantage is zero.
At `G=1` no other response can supply a baseline. The trainer and reference exercise raise `ValueError` on this group.

## Worked example 2: enumerate the actual gradient, not just reward variance

Let action `a∈{0,1}`, success probability `p=0.5`, reward `r=a`, and parameter
`theta=log(p/(1−p))`. Its score is `S=a−p`, so `d E[r]/d theta=p(1−p)=0.25`.
Use groups of two independent actions.

**Predict.** RLOO should preserve `0.25` in expectation; centring by the inclusive
mean should shrink it by one half.

| Group | Probability | Mean raw `r S` | Mean inclusive-centred `(r−r_bar)S` | Mean RLOO `(r−r_other)S` |
|---|---:|---:|---:|---:|
| `(0,0)` | 0.25 | 0 | 0 | 0 |
| `(0,1)` | 0.25 | 0.25 | 0.25 | 0.5 |
| `(1,0)` | 0.25 | 0.25 | 0.25 | 0.5 |
| `(1,1)` | 0.25 | 0.5 | 0 | 0 |

Expected gradients are respectively `0.25`, `0.125`, and `0.25`.
Raw group-gradient variance is `0.03125`; RLOO group-gradient variance is `0.0625`.
Here RLOO is unbiased but has **higher** variance than the raw estimator.
An ideal fixed baseline `b=0.5` gives `(a−0.5)²=0.25` for every action, with zero variance.
The finite peer estimate introduces noise that a known constant baseline does not have.

## A small KL calculation worth doing separately

For `p=(0.8,0.2)`, `q=(0.5,0.5)`, let `u=log(q/p)` and `k3=exp(u)−u−1`.
The two values are `0.095004` and `0.583709`.
Their `p`-weighted mean is `0.192745=KL(p||q)`.
The identity uses `E_p[q/p]=1`, requiring the appropriate support in both directions.
Changing the sampling policy to an old policy invalidates that identity without correction.
An unbiased scalar estimate also does not automatically give an unbiased gradient when
samples are treated as fixed during differentiation.

## Bridge to the actual project

- [project/train.py](project/train.py): `rloo_advantages` and `grpo_advantages`
  operate along the group axis. Read `debias` as removing group standardisation,
  not as a blanket proof of an unbiased full training algorithm.
- [project/agent.py](project/agent.py): `token_logprobs` aligns shifted targets;
  `completion_mask` includes the first EOS and excludes later positions.
  Scoring and generation share the same temperature, so an unchanged policy has
  importance ratio one even when the temperature differs from one.
- [project/solutions.py](project/solutions.py): exercise 4 compares variances of
  reward **coefficients**, not complete score-weighted gradients; it cannot prove variance reduction.
- [project/env.py](project/env.py): inspect `extract_final_number` and `exact_match_reward`
  together; parsing a number is weaker than verifying a valid reasoning trace.

The full Dr.GRPO recipe also changes length normalisation; dropping only the standard deviation
is one component. Fixed normalisation and averaging over all valid batch tokens are distinct choices.
See [the Dr.GRPO analysis](https://arxiv.org/abs/2503.20783) for the length and difficulty distinction.
The toy's evaluation samples new draws from the same finite prompt set as SFT
and RL. A new RNG seed does not make those prompts a disjoint held-out test set.

## Notebook investigation: make the grouping axis and verifier visible

Open [the actual Jupyter workbook](workbook.ipynb) and find **Exercises 1, 2, 3 and 5**.
The [GitHub week folder](https://github.com/samuel-zhang01/STUDY-RL/tree/main/week-20-grpo-rloo-rlvr)
contains this notebook, its `project/` imports and tests. Follow the
[download and Jupyter workflow](../docs/LEARNING_MAP.md#download-and-open-the-jupyter-materials)
so the shared `common/` package is available.

Start with two prompt rows: rewards `(1,0,0,0)` and `(1,1,1,1)`.
Compute means within each row. The second row must have zero centred reward coefficients;
flattening both rows before centring would falsely create a comparison between prompts.
Plot three bars per completion for inclusive centring, RLOO and GRPO, with a separate panel for
each prompt. Explain that coefficient magnitude is not yet a parameter-gradient magnitude.

For exercise 1, test a valid final answer, extra trailing text, multiple numbers and no number.
Read the parser's acceptance rule before labelling any string verified. Exercise 5's k3 values
are nonnegative, but unbiased KL estimation depends on the sampling distribution. Enumerate both
actions of the guide's `(0.8,0.2)` distribution with their probability weights; a uniform average
of the two k3 values evaluates a different sampling experiment.

<details>
<summary>Check your interpretation: If every answer in a group is wrong, will dividing by a smaller standard deviation help?</summary>

No. Identical rewards give a zero centred numerator. Sampling or task design must supply reward differences; scaling cannot create them. A separate KL term can still move the policy.

</details>

## Statistics bridge: Zero-sum coefficients do not imply a zero policy gradient

**Model and unit.** For a realized four-completion group, rewards are (0,0,0,1), centered coefficients are (-0.25,-0.25,-0.25,0.75), and scalar score gradients are (1,1,1,-3). These are a constructed group, not repeated-gradient measurements.

**Calculate before running.** The centered coefficients sum to zero, but their score-weighted average is $[(-0.25)(1)+(-0.25)(1)+(-0.25)(1)+0.75(-3)]/4=-0.75$. RLOO coefficients multiply these centered coefficients by $4/3$, giving gradient -1 for this group.

**Interpret the result.** A coefficient variance compares numbers before multiplication by scores. Full gradient variance needs repeated independently sampled groups under a fixed policy and prompt protocol. Completions share a prompt, and a claim across prompts requires an additional prompt-level sampling design.

**Change one assumption.** Set every score to the same number while keeping these coefficients. What gradient follows? Does that special case prove a lower-variance estimator generally?

<details><summary>Check the changed assumption</summary>

The gradient is zero because the common score factors out of the zero coefficient sum. It is a special realized configuration, not a variance theorem across possible groups.

</details>

Work through the [foundation lesson](../docs/statistics/02-expectation-variance.md) and the statistics investigation near the end of the [workbook](workbook.ipynb). Textbook grounding: Siegrist §§4.3, 4.5, 6.2, PDF pp.460, 478, 817; [edition and page details](../docs/statistics/SOURCES.md). These are course-created numerical fixtures, not new benchmark measurements.

## Retrieve and transfer

<details>
<summary>1. Is a detached inclusive group mean independent of the sampled response?</summary>

No. Detaching changes autograd, not statistical dependence. The mean still contains the reward
of that response. Leave-one-out removes the dependence under independent sampling.

</details>

<details>
<summary>2. Can all-zero verifier rewards be repaired by increasing group normalisation?</summary>

No. Their centred advantages remain zero. Change data difficulty, sampling coverage,
or verifier design based on evidence; scaling zero cannot provide reward information.

</details>

<details>
<summary>3. What baseline minimises squared gradient magnitude?</summary>

For a scalar baseline it is `b*=E[r||S||²]/E[||S||²]`, assuming a nonzero denominator.
The reward mean is optimal only under an additional zero-covariance condition.

</details>
