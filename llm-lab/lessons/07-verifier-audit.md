# Lesson 7 — Audit a reward before scaling up

Suppose a dashboard says 59 of 64 answers passed. Would you spend another
hour training? Decide which test those answers passed first. Use the
[lesson 6 run](06-online-rloo.md) or its [recorded data](../results/rloo_training.json).

## Rescore the same answers

Use the 64 sampled **training** answers. Freeze the text and change only
the verifier. Compare a point for any terminated integer with a point for
the correct terminated integer. Both rules reject a cutoff.

For `9.`, `16`, `36`, `26` on the addition prompt, the weak rule gives
$(0,1,1,1)$. Sample 3 now has advantage $1-2/3=+1/3$ despite being wrong.
Its strict advantage was $-1/3$. A policy that always prints zero and
stops would achieve perfect format compliance on this task.

Run this Python cell from `llm-lab`. It uses only the standard library and
the lab's [answer checker](../llm_lab/data.py). To audit your own run,
replace the assignment to `groups` with the commented line.

```python
import json
from pathlib import Path
from llm_lab.data import score_completion

groups = json.loads(Path("results/rloo_training.json").read_text())["groups"]
# groups = [json.loads(s) for s in Path("runs/rloo/rollouts.jsonl").read_text().splitlines()]
counts = {"exact_match": 0, "valid_format": 0}
total = 0
for group in groups:
    for answer in group["samples"]:
        total += 1
        scores = score_completion(answer["text"], group["expected"])
        for name in counts:
            counts[name] += int(answer["terminated"] and scores[name])
print(counts, "out of", total)
```

<details><summary>Compare with the recorded trace</summary>

The weak rule gives 59/64. The strict rule gives 15/64. All 44 extra
successes are wrong integers. Rescoring tells us which answers would
receive credit. It cannot tell us what a policy trained under that rule
would have sampled in later rounds.

</details>

## Change the sampling budget

On a single RTX 5090, first keep the model fixed. Spend 16 completions per
round in two different ways. Start both experiments from the same SFT
adapter in [lesson 6](06-online-rloo.md). Keep the seed, learning rate,
token limit and backward microbatch fixed.

```bash
python -m llm_lab.rloo --device cuda --adapter runs/sft --output runs/wide --rounds 8 --prompts 8 --group-size 2 --microbatch 2
python -m llm_lab.rloo --device cuda --adapter runs/sft --output runs/deep --rounds 8 --prompts 2 --group-size 8 --microbatch 2
```

**Predict first.** If one prompt has independent success probability $p$,
the chance of seeing both rewards in a group of size $G$ is

$$
1-p^G-(1-p)^G .
$$

At $p=0.1$, it rises from 0.18 for two samples to about 0.570 for eight.
But eight short groups give 1.44 expected mixed groups per round under
that simplified model, versus about 1.14 for two long groups. A higher
mixed **fraction** can coincide with fewer mixed **prompts**. In a real
run $p$ varies across prompts and policy updates. A shared seed alone
does not pair the sampled prompts across these configurations.

## Measure what the GPU bought

Evaluate both saved adapters with the same procedure as the baseline.

```bash
python -m llm_lab.evaluate --device cuda --adapter runs/wide --data data/sft_validation.jsonl --output runs/wide/validation.json
python -m llm_lab.evaluate --device cuda --adapter runs/deep --data data/sft_validation.jsonl --output runs/deep/validation.json
```

Record the model revision, precision, seed and these quantities for every run.

| Quantity | How to read it |
|---|---|
| Exact, valid and cut off | Counts out of 32 in `validation.json` |
| Useful variation | Sum `mixed_groups` across rounds and report its denominator |
| Actual updates | `optimizer_steps`, which excludes fully tied rounds |
| Sample cost | Sum `generated_tokens` and divide by `training_seconds` for useful tokens per second |
| Peak allocation | Divide `cuda_memory.peak_allocated_bytes` by $2^{30}$ for GiB |

The token count ends at each first EOS. Batched sampling still computes
positions for finished rows while the longest answer finishes. PyTorch's
allocated peak includes the resident model and training tensors. Reserved
memory includes allocator slack. Neither measures all memory used by the
driver, display or other applications. Compare runs on the same device.

**Out of memory?** If sampling fails, reduce group size or the token cap.
If backward fails, set `--microbatch 1`. More prompts are processed in
sequence and add time. A shorter cap changes which answers qualify for
reward. Record the change and rerun the baseline with that cap.

## Make a defensible claim

Pair validation predictions by ID. Count right-to-wrong, wrong-to-right,
unchanged and changed-but-still-wrong answers. In the recorded example the
answers to 4 + 19 and 2 + 20 changed. Both remained wrong. Look for
regressions even when the aggregate improves.

Repeat promising configurations with several independent seeds and fresh
output directories. Decide on one configuration using validation. Then run
the same greedy comparison once with `data/sft_test.jsonl` for the SFT
baseline and the selected adapter. Keep the test split out of all further
choices. A single answer moves the reported rate by 3.125 percentage points.

**Hand in** one table, a rollout whose advantage changes sign under the
weak verifier, and one sentence explaining what remains uncertain.
For a harder follow-up, design a new task with a deterministic checker and
new held-out problem groups. Revisit [week 21](../../week-21-reward-hacking-oversight/teaching_guide.md)
before letting any proxy guide training. For a larger model, use the
[one-GPU progression](../NVIDIA.md).
