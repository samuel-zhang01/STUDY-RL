"""One on-policy REINFORCE leave-one-out update per fresh batch of addition prompts.

Run from llm-lab after SFT: python -m llm_lab.rloo --adapter runs/sft --output runs/rloo
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch

from .data import score_completion
from .inference import load_base_components, prompt_token_ids, resolve_device
from .train import file_sha256, hardware_metadata
from .training import collate_completions, completion_logprobs


def advantages(rewards):
    """Only siblings from the SAME prompt belong in a baseline."""
    if len(rewards) < 2:
        raise ValueError("Leave-one-out needs at least two samples.")
    total = sum(rewards)
    return [r - (total - r) / (len(rewards) - 1) for r in rewards]


def score_sample(tokenizer, prefix, tokens, expected):
    """Keep sampled IDs, including the first EOS. Never re-tokenize the answer."""
    eos = tokenizer.eos_token_id
    terminated = eos in tokens
    if terminated:
        tokens = tokens[:tokens.index(eos) + 1]
    text = tokenizer.decode(tokens[:-1] if terminated else tokens, skip_special_tokens=True).strip()
    score = score_completion(text, expected)
    return {
        "input_ids": prefix + tokens, "labels": [-100] * len(prefix) + tokens,
        "text": text, "tokens": len(tokens), "terminated": terminated,
        "valid_format": terminated and score["valid_format"],
        "reward": int(terminated and score["exact_match"]),
    }


@torch.no_grad()
def sample_group(model, tokenizer, row, group_size, max_new_tokens):
    """Sample iid from the same unfiltered policy used to compute the loss."""
    model.eval()  # Disable dropout for sampling AND gradient recomputation.
    prefix = prompt_token_ids(tokenizer, row["prompt"])
    device = next(model.parameters()).device
    ids = torch.tensor([prefix], device=device).expand(group_size, -1)
    finished = torch.zeros(group_size, device=device, dtype=torch.bool)
    for _ in range(max_new_tokens):
        # Short answers let us recompute prefixes without retaining a KV cache.
        logits = model(input_ids=ids, use_cache=False).logits[:, -1].float()
        token = torch.multinomial(logits.softmax(-1), 1)
        ids = torch.cat([ids, token], dim=1)
        finished |= token[:, 0] == tokenizer.eos_token_id
        if finished.all():
            break
    # Rows that finished earlier ignore all draws after their first EOS.
    return [score_sample(tokenizer, prefix, tokens, row["completion"])
            for tokens in ids[:, len(prefix):].tolist()]


def update(model, optimizer, groups, pad_token_id, microbatch):
    """Average sequence losses across the original batch, including tied groups."""
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    active = []
    mixed = 0
    for group in groups:
        weights = advantages([s["reward"] for s in group])
        if any(weights):
            mixed += 1
            active.extend(zip(group, weights))
    stats = dict(updated=bool(active), mixed_groups=mixed, loss=0.0, grad_norm=0.0)
    if not active:
        return stats  # Even zero gradients can move Adam's momentum.
    count = sum(map(len, groups))
    device = next(model.parameters()).device
    for start in range(0, len(active), microbatch):
        rows, weights = zip(*active[start:start + microbatch])
        batch = collate_completions(rows, pad_token_id, device)
        labels = batch.pop("labels")
        logp, _ = completion_logprobs(model(**batch, use_cache=False).logits, labels)
        weights = logp.new_tensor(weights)
        loss = -(weights * logp).sum() / count
        loss.backward()
        stats["loss"] += loss.item()
    stats["grad_norm"] = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True).item()
    optimizer.step()
    return stats


def run(args):
    from peft import PeftModel, prepare_model_for_kbit_training

    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory.")
    adapter = Path(args.adapter)
    initial = json.loads((adapter / "run_config.json").read_text())
    if initial["method"] != "sft":
        raise ValueError("Start this comparison from the lab's SFT adapter.")
    data = Path("data/sft_train.jsonl")
    digest = file_sha256(data)
    if digest != initial["train_data_sha256"]:
        raise ValueError("Use the same addition training split as the SFT adapter.")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    if not 1 <= args.prompts <= len(rows):
        raise ValueError(f"--prompts must be between 1 and {len(rows)}.")
    quantization = initial["quantization"]
    device = resolve_device(args.device, quantization)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    base, tokenizer, info = load_base_components(
        None, adapter, device, quantization, None, 4)
    if tokenizer.eos_token_id is None:
        raise ValueError("The addition verifier requires an EOS token.")
    if quantization == "nf4":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in n for n in trainable):
        raise ValueError("Expected only LoRA adapter parameters to be trainable.")
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0)
    config = {
        **vars(args), **info, "method": "rloo", "environment": hardware_metadata(device),
        "train_data_sha256": digest, "initial_adapter_sha256": file_sha256(adapter / "adapter_model.safetensors"),
        "sampling": "full categorical, temperature 1, dropout off", "reward": "exact_match_and_eos",
        "trainable_parameters": sum(p.numel() for p in trainable.values()),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history = []
    start = time.perf_counter()
    with (output / "rollouts.jsonl").open("w") as trace:
        for number in range(1, args.rounds + 1):
            prompts = rng.sample(rows, args.prompts)
            groups = [sample_group(model, tokenizer, row, args.group_size, args.max_new_tokens)
                      for row in prompts]
            stats = update(model, optimizer, groups, tokenizer.pad_token_id, args.microbatch)
            samples = [s for group in groups for s in group]
            stats.update(round=number, completions=len(samples),
                         exact_matches=sum(s["reward"] for s in samples),
                         valid_formats=sum(s["valid_format"] for s in samples),
                         length_cutoffs=sum(not s["terminated"] for s in samples),
                         generated_tokens=sum(s["tokens"] for s in samples))
            history.append(stats)
            for row, group in zip(prompts, groups):
                weights = advantages([s["reward"] for s in group])
                answers = [dict(text=s["text"], tokens=s["tokens"], terminated=s["terminated"],
                                valid_format=s["valid_format"], reward=s["reward"], advantage=a)
                           for s, a in zip(group, weights)]
                print(json.dumps({"round": number, "id": row["id"], "prompt": row["prompt"],
                                  "expected": row["completion"], "samples": answers}), file=trace)
            print(json.dumps(stats, allow_nan=False), flush=True)
    metrics = dict(optimizer_steps=sum(h["updated"] for h in history),
                   mixed_group_fraction=sum(h["mixed_groups"] for h in history) / (args.rounds * args.prompts),
                   training_seconds=time.perf_counter() - start, train_history=history)
    if device == "cuda":
        metrics["cuda_memory"] = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    model.peft_config["default"].revision = info["base_revision"]
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"Saved {output} after {metrics['optimizer_steps']} updates in {args.rounds} rounds.")
    if not metrics["optimizer_steps"]:
        print("All groups tied. Inspect rollouts.jsonl before increasing the run budget.")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="Saved lab SFT adapter (inherits quantization).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--rounds", type=int, default=4, help="Fresh batches. All-tied batches skip the update.")
    parser.add_argument("--prompts", type=int, default=4, help="Training prompts per round.")
    parser.add_argument("--group-size", type=int, default=4, help="Completions per prompt, at least two.")
    parser.add_argument("--microbatch", type=int, default=2, help="Sequences per backward pass.")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if args.group_size < 2 or min(args.rounds, args.prompts, args.microbatch, args.max_new_tokens) < 1:
        parser.error("Group size must be at least two and all other sizes positive.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive.")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
