# What was checked

Checked on 6 September 2026 with Python 3.12.14, PyTorch 2.14.0,
Transformers 5.16.1, PEFT 0.20.0, and Accelerate 1.14.0 on Apple Silicon/MPS.
`pip check` found no dependency conflicts in the validation environment.

## Lightweight checks

- **83 tests passed**, without downloading pretrained weights. They cover
  packed quantisation and error bounds, disjoint data splits, strict reward
  parsing, completion/EOS/padding masks, unequal-length gradient accumulation,
  frozen base weights, adapter save/reload, fixed SFT reference scores for DPO,
  embedded termination markers, precision selection, and device-selection failures. Tiny randomly initialised models exercise the
  training mechanics in seconds.
- **All 35 cells of the eight-exercise numerical workbook executed** in a fresh
  kernel. Its examples use local tensors; the workbook does not train a
  pretrained language model.
- Worked LoRA gradients, DPO margins, group advantages, quantisation codes,
  memory figures, and local lesson links were checked.
- The MPS hardware check executed forward and backward operations successfully.
- One benign PEFT warning in the offline checkpoint test concerns the random
  fixture's missing model-card/config location; the reload comparison passes.

Run the lightweight checks yourself from the repo root:

```bash
make llm-tests PY=python
make llm-notebook PY=python
```

## Earlier short adapter checks

Two short LoRA checks completed on SmolLM2-135M-Instruct: 30 SFT optimizer updates and 20 DPO updates.
They updated **2,442,240 adapter parameters**, with the starting transformer
weights frozen. These recorded runs preceded later input-validation refinements.

The base revision was `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
These are illustrative single-seed checks on synthetic addition, not a model
quality benchmark. The table uses 32 pairs held out from this lab's adaptation;
the model's pretraining exposure is unknown.

| Checkpoint | Complete, strictly formatted integer answers | Correct answers under that strict rule |
|---|---:|---:|
| Starting instruct checkpoint | 0 / 32 | 0 / 32 |
| Reloaded SFT adapter | 32 / 32 | 19 / 32 |

The starting model often answered in prose. This result mixes instruction-format
compliance and answer correctness; it does **not** mean it had zero arithmetic
knowledge. Ten starting-model answers reached the generation cap. The scorer
does not reward an answer cut off before EOS.

SFT validation completion-token NLL fell from **2.8150 to 0.4715**.
DPO validation pair loss fell from **0.6931 to 0.5565**, relative to a frozen
initial-SFT reference. DPO generated-answer evaluation was not run, so no DPO
answer-quality improvement is claimed.

Inspect the recorded evidence:

- [Starting-model answers](results/base_evaluation.json)
- [Reloaded SFT answers](results/sft_evaluation.json)
- [SFT configuration and losses](results/sft_training.json)
- [DPO configuration and losses](results/dpo_training.json)

Final metadata, conservative FP32 fallback, and input-validation refinements were verified with the offline
tests; the earlier pretrained-model runs were not repeated after those changes.
Training checkpoints remain under ignored `runs/`; these small JSON reports
are the evidence intended for Git.

## Online RL on one NVIDIA GPU

On 25 December 2026 the CUDA checks used a desktop **RTX 3080, 10 GB**,
Linux, Python 3.13.18, PyTorch 2.14.0+cu130, Transformers 5.16.1, PEFT
0.20.0, Accelerate 1.14.0 and bitsandbytes 0.50.2. These measurements
do not establish RTX 5090 performance. The 7B recipe remains unmeasured.

Each row starts from a saved SFT adapter, runs fresh on-policy groups and
reloads the output adapter. The last column shows greedy exact matches
before and after RLOO on the same 32 **validation** pairs, with a 12-token
cap. Results use seed 7. See the [run record](results/rloo_training.json)
for revisions, settings, peaks, the first experiment's 64 answers and its
paired validation predictions. The other rows have summary records.

| Model and base precision | Rounds × prompts × answers | Mixed groups | Updates | Peak MiB | Exact before → after |
|---|---|---:|---:|---:|---:|
| 135M BF16 | 4 × 4 × 4 | 5/16 | 3 | 473 | 21 → 21 |
| 135M NF4 | 4 × 4 × 4 | 5/16 | 3 | 379 | 10 → 12 |
| 1.7B BF16 | 2 × 4 × 4 | 2/8 | 1 | 3552 | 31 → 31 |
| 135M BF16 | 8 × 8 × 2 | 11/64 | 7 | 477 | 21 → 21 |
| 135M BF16 | 8 × 2 × 8 | 9/16 | 7 | 477 | 21 → 20 |

Peaks are PyTorch allocated bytes divided by $2^{20}$, rounded to MiB,
from the resident model through online sampling and updates. They exclude
initial loading, the separate SFT process and driver overhead. These short
addition prompts have very different memory needs from long reasoning traces.

The 135M runs used [lesson 6](lessons/06-online-rloo.md)'s 30-step SFT
settings. For NF4 we also set `--quantization nf4 --gradient-checkpointing`
during SFT and `--quantization nf4` during evaluation. An earlier two-step
NF4 setup check yielded zero mixed groups in two online rounds. The trainer
correctly skipped both. The [1.7B recipe](NVIDIA.md) used eight SFT steps.

The saved adapter weights changed in every row. The greedy answer count did
not always change. For the first row, 59 of 64 sampled training answers
were valid integers and only 15 were correct. In [lesson 7](lessons/07-verifier-audit.md)
the larger groups increased the mixed fraction but reduced the number of
mixed prompts. Sampling conditions and prompts vary. These are single-seed
execution checks, too small to rank methods or establish generalisation.
