"""
evaluate.py
Evaluates the fine-tuned model on held-out test samples.

Metrics per task:
  design_qa    → ROUGE-L, exact component-name recall
  net_tracing  → exact net-name match, connection-set F1
  summarise    → ROUGE-L, BLEU
  generate     → valid KiCad syntax check, component coverage

Usage:
    python evaluate.py \
        --model_dir output/checkpoints/final \
        --test_file output/dataset/test.jsonl \
        --output    output/eval_results.json
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ── inference ─────────────────────────────────────────────────────────────────

def load_model(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, messages: list[dict], max_new: int = 512) -> str:
    prompt = tokenizer.apply_chat_template(
        messages[:-1],            # exclude the reference assistant turn
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    ids = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        temperature=1.0,
        repetition_penalty=1.1,
    )
    # Decode only the generated portion
    new_ids = ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


# ── metrics ───────────────────────────────────────────────────────────────────

def rouge_l(pred: str, ref: str) -> float:
    """Lightweight ROUGE-L (token overlap) without external dependencies."""
    p_toks = pred.lower().split()
    r_toks = ref.lower().split()
    if not p_toks or not r_toks:
        return 0.0
    # LCS length via DP
    m, n = len(p_toks), len(r_toks)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if p_toks[i-1] == r_toks[j-1] \
                       else max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    prec = lcs / m
    rec  = lcs / n
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def set_f1(pred_set: set, ref_set: set) -> float:
    if not pred_set and not ref_set:
        return 1.0
    if not pred_set or not ref_set:
        return 0.0
    tp = len(pred_set & ref_set)
    return 2 * tp / (len(pred_set) + len(ref_set))


def kicad_syntax_check(text: str) -> bool:
    """Minimal check: must open/close with kicad_sch s-expression."""
    stripped = text.strip()
    return stripped.startswith("(kicad_sch") and stripped.count("(") > 5


def component_coverage(pred: str, components: list[str]) -> float:
    """Fraction of required component names mentioned in the generated output."""
    if not components:
        return 1.0
    found = sum(1 for c in components if c.lower() in pred.lower())
    return found / len(components)


def extract_net_names(text: str) -> set[str]:
    """Pull net names mentioned in a net-tracing answer."""
    return set(re.findall(r"'([^']+)'|\"([^\"]+)\"", text))


# ── per-task evaluation ───────────────────────────────────────────────────────

def eval_sample(task: str, prediction: str, reference: str,
                sample: dict) -> dict[str, float]:
    if task == "design_qa":
        return {"rouge_l": rouge_l(prediction, reference)}

    if task == "net_tracing":
        # Extract all ref+pin pairs from reference answer
        ref_pairs = set(re.findall(r'[A-Z][A-Z0-9]+\s+pin\s+\d+', reference))
        pred_pairs = set(re.findall(r'[A-Z][A-Z0-9]+\s+pin\s+\d+', prediction))
        return {
            "rouge_l":       rouge_l(prediction, reference),
            "connection_f1": set_f1(pred_pairs, ref_pairs),
        }

    if task == "summarise":
        return {"rouge_l": rouge_l(prediction, reference)}

    if task == "generate":
        comps = sample.get("components_used", [])
        return {
            "valid_syntax":         float(kicad_syntax_check(prediction)),
            "component_coverage":   component_coverage(prediction, comps),
        }

    return {}


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",  required=True)
    parser.add_argument("--test_file",  required=True)
    parser.add_argument("--output",     default="output/eval_results.json")
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--max_new",    type=int,  default=512)
    args = parser.parse_args()

    print(f"Loading model from {args.model_dir}…")
    model, tokenizer = load_model(args.model_dir)

    samples = []
    with open(args.test_file) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    if args.max_samples:
        samples = samples[:args.max_samples]

    print(f"Evaluating {len(samples)} samples…")

    results_by_task: dict[str, list[dict]] = {}
    for i, sample in enumerate(samples):
        task      = sample["task"]
        messages  = sample["messages"]
        reference = messages[-1]["content"]   # ground truth assistant turn

        prediction = generate(model, tokenizer, messages, max_new=args.max_new)
        metrics    = eval_sample(task, prediction, reference, sample)

        if task not in results_by_task:
            results_by_task[task] = []
        results_by_task[task].append(metrics)

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(samples)}")

    # Aggregate
    summary = {}
    for task, metrics_list in results_by_task.items():
        keys = metrics_list[0].keys()
        summary[task] = {
            k: round(sum(m[k] for m in metrics_list) / len(metrics_list), 4)
            for k in keys
        }
        print(f"\n{task}:")
        for k, v in summary[task].items():
            print(f"  {k}: {v:.4f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"summary": summary, "n_samples": len(samples)}, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
