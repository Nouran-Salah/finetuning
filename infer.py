"""
inference.py — Load the fine-tuned QLoRA adapter and run CircuitSpec generation.

Two modes:
  1. Interactive REPL  (python inference.py)
  2. Batch JSON file   (python inference.py --input prompts.json --output results.json)

The adapter can be used in two ways:
  A. Merged into base weights (fastest, needs ~15 GB VRAM / RAM)
  B. Loaded as PEFT adapter on top of quantised base (lowest memory)
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ── defaults ──────────────────────────────────────────────────────────────────
DEFAULT_ADAPTER = "checkpoints/circuitspec-qwen2.5-7b/final_adapter"
DEFAULT_BASE    = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = (
    "You are an expert EDA assistant. Given a circuit description, output a single "
    "JSON object matching the CircuitSpec schema exactly.\n\n"
    "Required top-level fields:\n"
    "  title, description, confidence_score (0.0–1.0), needs_validation (bool),\n"
    "  components[], nets[], checklist[]\n\n"
    "Output raw JSON only. No markdown fences. No explanation."
)


# ── model loading ─────────────────────────────────────────────────────────────

def load_model(adapter_path: str, base_model_id: str, merge: bool = False):
    """
    Load base model + LoRA adapter.

    merge=True  → merge weights then unload adapter (fast inference, needs more RAM)
    merge=False → keep quantised base + adapter (low memory)
    """
    print(f"  Loading tokenizer from adapter …")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if merge:
        print(f"  Loading base model in fp16 for merging …")
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype    = torch.float16,
            device_map     = "auto",
            trust_remote_code = True,
        )
        print(f"  Merging LoRA adapter …")
        model = PeftModel.from_pretrained(base, adapter_path)
        model = model.merge_and_unload()
        model.eval()
    else:
        print(f"  Loading quantised base model (4-bit) …")
        bnb = BitsAndBytesConfig(
            load_in_4bit           = True,
            bnb_4bit_quant_type    = "nf4",
            bnb_4bit_compute_dtype = torch.bfloat16,
            bnb_4bit_use_double_quant = True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            quantization_config = bnb,
            device_map          = "auto",
            trust_remote_code   = True,
        )
        print(f"  Loading LoRA adapter …")
        model = PeftModel.from_pretrained(base, adapter_path)
        model.eval()

    return model, tokenizer


# ── generation ────────────────────────────────────────────────────────────────

def generate(
    model,
    tokenizer,
    user_prompt: str,
    system_prompt: str  = SYSTEM_PROMPT,
    max_new_tokens: int = 2048,
    temperature: float  = 0.1,
    top_p: float        = 0.9,
    do_sample: bool     = True,
) -> str:
    messages = [
        {"role": "system",    "content": system_prompt},
        {"role": "user",      "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize            = False,
        add_generation_prompt = True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            temperature    = temperature,
            top_p          = top_p,
            do_sample      = do_sample,
            pad_token_id   = tokenizer.pad_token_id,
            eos_token_id   = tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    # Try to parse as JSON for validation
    try:
        parsed = json.loads(raw)
        return json.dumps(parsed, indent=2)
    except json.JSONDecodeError:
        return raw


# ── helpers ───────────────────────────────────────────────────────────────────

def generate_circuitspec(model, tokenizer, description: str, components: list[str]) -> str:
    """High-level helper: description + component list → CircuitSpec JSON."""
    comp_str = ", ".join(components) if components else "see description"
    prompt = (
        f"Generate a complete CircuitSpec JSON for the following circuit.\n\n"
        f"Description: {description}\n\n"
        f"Components: {comp_str}"
    )
    return generate(model, tokenizer, prompt)


def query_component(model, tokenizer, schematic_name: str, ref: str) -> str:
    """High-level helper: return component object for a given ref."""
    prompt = (
        f"Schematic: {schematic_name}\n\n"
        f"Return the full component object for ref '{ref}', "
        f"including all pins_detail entries with their resolved net names."
    )
    return generate(model, tokenizer, prompt)


# ── batch mode ────────────────────────────────────────────────────────────────

def batch_run(model, tokenizer, input_path: str, output_path: str):
    """
    Process a JSON file of prompts and write results.

    Input format (JSON array):
        [
          {"id": "1", "prompt": "Generate CircuitSpec for ..."},
          ...
        ]
    """
    with open(input_path) as f:
        prompts = json.load(f)

    results = []
    for i, item in enumerate(prompts):
        print(f"  [{i+1}/{len(prompts)}] {item.get('id', i)}")
        out = generate(model, tokenizer, item["prompt"])
        results.append({
            "id":       item.get("id", i),
            "prompt":   item["prompt"],
            "response": out,
        })

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  ✅ Results written → {output_path}")


# ── interactive REPL ──────────────────────────────────────────────────────────

def repl(model, tokenizer):
    print("\n" + "="*60)
    print("CircuitSpec REPL — type 'quit' to exit, 'help' for examples")
    print("="*60)

    examples = {
        "1": ("Generate CircuitSpec for an ESP32 + MAX485 RS-485 water-level sensor "
              "with a QDY30A sensor and barrel jack power input. "
              "Components: ESP32-DEVKITC, MAX485 module, Barrel_Jack, Conn_01x04_Female"),
        "2": ("Schematic: my_board\n\n"
              "Return the full component object for ref 'U1', "
              "including all pins_detail entries with their resolved net names."),
    }

    while True:
        print("\nEnter prompt (or 'help', 'quit'):\n> ", end="", flush=True)
        line = sys.stdin.readline().strip()

        if not line:
            continue
        if line.lower() == "quit":
            print("Bye!")
            break
        if line.lower() == "help":
            print("\nExample prompts:")
            for k, v in examples.items():
                print(f"  [{k}] {v[:80]}…")
            print("  Type the number to use an example.")
            continue
        if line in examples:
            line = examples[line]
            print(f"Using: {line[:100]}…\n")

        print("\n─── Response ───────────────────────────────────────────")
        response = generate(model, tokenizer, line)
        print(response)
        print("────────────────────────────────────────────────────────")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="CircuitSpec inference")
    p.add_argument("--adapter",    default=DEFAULT_ADAPTER,
                   help="Path to saved LoRA adapter directory")
    p.add_argument("--base_model", default=DEFAULT_BASE,
                   help="HuggingFace model ID for the base model")
    p.add_argument("--merge",      action="store_true",
                   help="Merge LoRA weights into base before inference (faster)")
    p.add_argument("--input",      default=None,
                   help="JSON file of prompts for batch mode")
    p.add_argument("--output",     default="results.json",
                   help="Output file for batch mode")
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--temperature",    type=float, default=0.1)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("\n" + "="*60)
    print("CircuitSpec Inference")
    print("="*60)
    print(f"  Adapter    : {args.adapter}")
    print(f"  Base model : {args.base_model}")
    print(f"  Merge      : {args.merge}")
    print()

    model, tokenizer = load_model(args.adapter, args.base_model, merge=args.merge)

    if args.input:
        batch_run(model, tokenizer, args.input, args.output)
    else:
        repl(model, tokenizer)