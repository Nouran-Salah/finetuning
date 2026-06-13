"""
merge_adapter.py — Merge the LoRA adapter into the base model weights.

Produces a self-contained model directory you can:
  - Run locally with transformers
  - Push to HuggingFace Hub
  - Quantise further with llama.cpp / GGUF

Usage:
    python merge_adapter.py
    python merge_adapter.py --adapter checkpoints/.../final_adapter --output merged_model
    python merge_adapter.py --push_to_hub your-username/circuitspec-qwen2.5-7b
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    p.add_argument("--base_model",   default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--adapter",      default="checkpoints/circuitspec-qwen2.5-7b/final_adapter")
    p.add_argument("--output",       default="merged_model/circuitspec-qwen2.5-7b")
    p.add_argument("--push_to_hub",  default=None,
                   help="HuggingFace Hub repo ID to push to (e.g. username/model-name)")
    p.add_argument("--dtype",        default="float16",
                   choices=["float16", "bfloat16", "float32"])
    return p.parse_args()


def main():
    args = parse_args()
    dtype = getattr(torch, args.dtype)

    print(f"\n  Base model : {args.base_model}")
    print(f"  Adapter    : {args.adapter}")
    print(f"  Output     : {args.output}")
    print(f"  dtype      : {args.dtype}\n")

    print("  Loading base model …")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype       = dtype,
        device_map        = "cpu",    # merge on CPU to avoid VRAM limits
        trust_remote_code = True,
        low_cpu_mem_usage = True,
    )

    print("  Loading LoRA adapter …")
    model = PeftModel.from_pretrained(base, args.adapter)

    print("  Merging and unloading LoRA …")
    model = model.merge_and_unload()
    model.eval()

    print("  Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Saving merged model → {output_dir} …")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    # Write a small model card
    card = f"""---
base_model: {args.base_model}
tags:
  - eda
  - kicad
  - circuitspec
  - qlora
  - fine-tuned
license: apache-2.0
---

# CircuitSpec — Fine-tuned Qwen2.5-7B-Instruct

Fine-tuned on the CircuitSpec instruction-tuning dataset derived from
KiCad open-source schematics.

## Capabilities
- Generate structured CircuitSpec JSON from natural-language circuit descriptions
- Trace nets and identify connected components
- Identify missing BOM fields and generate validation checklists
- Summarise schematics in plain English

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{args.output}", torch_dtype="auto", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("{args.output}")

messages = [
    {{"role": "system", "content": "You are an expert EDA assistant ..."}},
    {{"role": "user",   "content": "Generate a CircuitSpec for ..."}}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=2048, temperature=0.1)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""
    (output_dir / "README.md").write_text(card)

    print(f"\n  ✅ Merged model saved → {output_dir}")

    if args.push_to_hub:
        print(f"\n  Pushing to Hub: {args.push_to_hub} …")
        model.push_to_hub(args.push_to_hub, safe_serialization=True)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"  ✅ Pushed → https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()