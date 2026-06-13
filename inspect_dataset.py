"""
inspect_dataset.py — Sanity-check the JSONL splits before training.

Prints:
  - Split sizes and task distribution
  - Token-length histogram (requires tokenizer)
  - A few formatted sample examples
  - Warnings for any malformed records

Usage:
    python inspect_dataset.py                        # stats only
    python inspect_dataset.py --show_samples 3       # print 3 samples per task
    python inspect_dataset.py --token_stats          # requires HF tokenizer download
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",     default="output/dataset")
    p.add_argument("--show_samples", type=int, default=0,
                   help="Print N samples per task type")
    p.add_argument("--token_stats",  action="store_true",
                   help="Compute token length stats (downloads tokenizer if needed)")
    p.add_argument("--model_id",     default="Qwen/Qwen2.5-7B-Instruct")
    return p.parse_args()


def load_jsonl(path: str) -> list[dict]:
    records = []
    bad = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"  ⚠️  Line {i}: JSON decode error — {e}")
                bad += 1
    if bad:
        print(f"  ❌ {bad} bad lines in {path}")
    return records


def validate_record(rec: dict, idx: int) -> list[str]:
    issues = []
    if "task" not in rec:
        issues.append("missing 'task'")
    if "messages" not in rec:
        issues.append("missing 'messages'")
        return issues
    msgs = rec["messages"]
    if not isinstance(msgs, list) or len(msgs) < 2:
        issues.append(f"messages must be list of ≥2, got {type(msgs).__name__}[{len(msgs) if isinstance(msgs, list) else '?'}]")
        return issues
    roles = [m.get("role") for m in msgs]
    if roles[0] != "system":
        issues.append(f"first message role should be 'system', got '{roles[0]}'")
    if roles[-1] != "assistant":
        issues.append(f"last message role should be 'assistant', got '{roles[-1]}'")
    for m in msgs:
        if not m.get("content"):
            issues.append(f"empty content in role '{m.get('role')}'")
    return issues


def print_histogram(values: list[int], label: str, bins: int = 10):
    if not values:
        return
    lo, hi = min(values), max(values)
    step = max(1, (hi - lo) // bins)
    bucket_counts = defaultdict(int)
    for v in values:
        b = ((v - lo) // step) * step + lo
        bucket_counts[b] += 1
    print(f"\n  {label} histogram:")
    for b in sorted(bucket_counts):
        bar = "█" * (bucket_counts[b] * 40 // max(bucket_counts.values()))
        print(f"    {b:5d}–{b+step:<5d} | {bar} {bucket_counts[b]}")


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)

    tokenizer = None
    if args.token_stats:
        from transformers import AutoTokenizer
        print(f"  Loading tokenizer: {args.model_id}")
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)

    print("\n" + "="*60)
    print("CircuitSpec Dataset Inspection")
    print("="*60)

    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.jsonl"
        if not path.exists():
            print(f"\n  [{split}] ⚠️  Not found: {path}")
            continue

        records = load_jsonl(str(path))
        print(f"\n  [{split}]  {len(records):,} records  —  {path}")

        # Task distribution
        task_counts = defaultdict(int)
        for r in records:
            task_counts[r.get("task", "unknown")] += 1
        print("  Task distribution:")
        for task, count in sorted(task_counts.items(), key=lambda x: -x[1]):
            bar = "█" * (count * 30 // max(task_counts.values()))
            print(f"    {task:<22}  {count:>6,}  ({count/len(records)*100:4.1f}%)  {bar}")

        # Validation
        total_issues = 0
        for i, rec in enumerate(records):
            issues = validate_record(rec, i)
            if issues:
                total_issues += len(issues)
                if total_issues <= 5:
                    print(f"  ⚠️  Record {i}: {'; '.join(issues)}")
        if total_issues == 0:
            print(f"  ✅ All records valid")
        else:
            print(f"  ❌ {total_issues} issues found")

        # Token stats
        if tokenizer:
            def fmt(msgs):
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            lengths = []
            for rec in records:
                try:
                    text = fmt(rec["messages"])
                    lengths.append(len(tokenizer(text)["input_ids"]))
                except Exception:
                    pass
            if lengths:
                print(f"\n  Token lengths:  min={min(lengths)}  "
                      f"p50={sorted(lengths)[len(lengths)//2]}  "
                      f"p95={sorted(lengths)[int(len(lengths)*0.95)]}  "
                      f"max={max(lengths)}")
                over_4k = sum(1 for l in lengths if l > 4096)
                over_8k = sum(1 for l in lengths if l > 8192)
                print(f"  Over 4096 tokens: {over_4k:,}  ({over_4k/len(lengths)*100:.1f}%)")
                print(f"  Over 8192 tokens: {over_8k:,}  ({over_8k/len(lengths)*100:.1f}%)")
                print_histogram(lengths, "Token length")

        # Sample printing
        if args.show_samples > 0:
            shown = defaultdict(int)
            print(f"\n  ── {args.show_samples} sample(s) per task ──")
            for rec in records:
                task = rec.get("task", "unknown")
                if shown[task] >= args.show_samples:
                    continue
                shown[task] += 1
                msgs = rec.get("messages", [])
                user_msg = next((m["content"] for m in msgs if m["role"] == "user"), "")
                asst_msg = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                print(f"\n  [{task}]")
                print(f"  USER    : {user_msg[:200]}{'…' if len(user_msg)>200 else ''}")
                print(f"  ASSISTANT: {asst_msg[:300]}{'…' if len(asst_msg)>300 else ''}")

    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()