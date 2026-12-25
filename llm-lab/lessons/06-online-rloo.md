# Lesson 6 — Train an LLM with online rewards

A model answers the same question four times. Which answer should get more
weight in the next update? Work it out by hand, then train an adapter with
REINFORCE leave-one-out (RLOO) on one GPU. You can do the calculation without
installing Python.

## Read one real rollout

The prompt was “Add 11 and 5. Return only the integer result.” The four
answers below came from SmolLM2-135M-Instruct after supervised fine-tuning
(SFT). Each reached an end-of-sequence token (EOS). The full stop in the
first answer is part of what the model wrote.

| Sample | Text | Strict reward | Other three, mean | Advantage |
|---|---|---:|---:|---:|
| 1 | `9.` | 0 | 1/3 | −1/3 |
| 2 | `16` | 1 | 0 | +1 |
| 3 | `36` | 0 | 1/3 | −1/3 |
| 4 | `26` | 0 | 1/3 | −1/3 |

First check the arithmetic, then check termination and formatting. The
[verifier](../llm_lab/data.py) accepts one integer matching the expected
string after trimming whitespace. The trainer also requires EOS. An answer
that ends at the token limit without EOS gets zero, even if its last visible
character makes the correct number. See group `add-05-11`, round 2 in the
[recorded run](../results/rloo_training.json).

## From one answer to one gradient

For a fixed prompt $x$, sample $G$ independent answers from the current
policy. Let $r_i$ be the reward for answer $i$. Its baseline leaves out
that answer, so changing its reward cannot change its own baseline.

$$
b_i=\frac{\sum_{j\ne i}r_j}{G-1}, \qquad A_i=r_i-b_i.
$$

Conditional on $x$, the other draws are independent of answer $i$. The
expected score gradient of a normalised policy is zero, so subtracting
their average leaves the expected gradient unchanged. Review the
[policy gradient proof](../../week-07-policy-gradients/teaching_guide.md).
Using the mean of **all** answers instead would multiply these advantages
by $(G-1)/G$. Dividing by a reward-dependent standard deviation would also
change the relative weight of different groups.

Let $s_i$ be the sum of the log probabilities of the tokens actually
sampled for answer $i$. The loss for one prompt is

$$
s_i=\sum_{t=1}^{T_i}\log \pi_\theta(y_{it}\mid x,y_{i,<t}),
\qquad L=-\frac{1}{G}\sum_i A_i s_i .
$$

We treat $A_i$ as a constant during backpropagation. For sample 2,
$\partial L/\partial s_2=-1/4$. For sample 3 it is $+1/12$. Descending
the loss favours the correct answer's log probability in isolation.
The model shares parameters across tokens and prompts, so the combined
step can move an individual answer either way. A zero sum of advantages
does not imply a zero sum of weighted gradients.

**Check yourself.** If the four sequence log probabilities are −5, −2,
−4 and −3, what is the group loss?

<details><summary>Work through the signs</summary>

The weighted sum is $5/3-2+4/3+1=2$. Negate and divide by four to get
$-0.5$. A negative loss is possible. For four rewards of zero or four
rewards of one, every advantage is zero. If the entire batch ties within
each prompt, skip the optimiser step so Adam's momentum cannot move the adapter.

</details>

## Run on your GPU

Download and extract the entire week 20 ZIP or use the repository. Follow
[RTX 5090 setup](../NVIDIA.md) through the kernel checks. Run these commands
inside `llm-lab` with the environment active. Each training directory must be
new. If you already have the lab's 30-step `runs/sft`, reuse it.

**1. Teach the output format.** Train LoRA on the 192-row training split.
The command samples four training examples per optimiser update. Keep
`runs/sft` unchanged for the comparison.

```bash
python -m llm_lab.train --device cuda --method sft --data data/sft_train.jsonl --eval-data data/sft_validation.jsonl --output runs/sft --steps 30 --batch-size 2 --gradient-accumulation 2 --lr 0.0005
```

**2. Record a baseline.** Greedy decoding uses a 12-token cap. Look at
`exact_matches`, `valid_formats` and `length_cutoffs` separately.

```bash
python -m llm_lab.evaluate --device cuda --adapter runs/sft --data data/sft_validation.jsonl --output runs/sft/validation.json
```

**3. Sample, verify and update.** Each of four rounds uses four prompts,
four completions each and up to 12 new tokens per completion. That gives
64 answers, at most 768 sampled answer positions and at most four updates.

```bash
python -m llm_lab.rloo --device cuda --adapter runs/sft --output runs/rloo --rounds 4 --prompts 4 --group-size 4 --microbatch 2
```

**4. Reload and compare.** Use the same validation file and decoding budget.

```bash
python -m llm_lab.evaluate --device cuda --adapter runs/rloo --data data/sft_validation.jsonl --output runs/rloo/validation.json
```

For a quantised SFT adapter, RLOO inherits NF4 from its recorded configuration.
Pass `--quantization nf4` to both evaluation commands as well. Use distinct
output paths. CPU and MPS users can replace `cuda` with their device for
ordinary LoRA. No model runs on the website.

## Inspect the implementation

Open [rloo.py](../llm_lab/rloo.py) beside [training.py](../llm_lab/training.py).
Trace one row of `runs/rloo/rollouts.jsonl` through these three functions.

1. **sample_group** draws from the full softmax at temperature one. Dropout
   is off in both passes. The sampler stops counting at the first EOS or at
   the cap. Fresh draws can repeat the same string. Keep duplicates.
2. **score_sample** preserves token IDs. Prompt labels are masked. The real
   EOS stays in the sum even when padding shares its ID. The score at
   position $t$ predicts token $t+1$. A cutoff receives no fabricated EOS.
3. **update** recomputes likelihoods with gradients enabled on LoRA weights.
   It sums token log probabilities per answer and divides by the original
   number of answers, including tied groups. Microbatches limit backward
   memory. All groups use the same policy until the single optimiser step.

The next round samples from the updated policy. In contrast, [DPO](04-preferences-and-rewards.md)
keeps its preference pairs fixed. This exercise uses no critic, reference KL
penalty, clipping of probability ratios or rollout reuse. It clips the gradient
norm at one. These are distinct operations. Compare
[week 20](../../week-20-grpo-rloo-rlvr/teaching_guide.md),
[Ahmadian et al.](https://arxiv.org/abs/2402.14740) and the
[single-update RLOO equations](https://huggingface.co/docs/trl/rloo_trainer).

## Decide what happened

Inspect `metrics.json` for `optimizer_steps`, `mixed_group_fraction` and
CUDA peaks. A tied batch can contain very good or very poor answers.
Count both before deciding whether to change the task or the starting model.

In the [recorded run](../VALIDATION.md), just five of 16 prompt groups
contained both rewards. The adapter changed three times, yet both checkpoints
got 21 of 32 validation answers right. Find the two changed predictions.
Did either fix a mistake? Continue to [lesson 7](07-verifier-audit.md) to
test whether a weaker reward would make this run look better.
