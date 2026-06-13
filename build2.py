"""
build_dataset.py
Converts raw KiCad schematic JSON records into instruction-tuning samples.
Supports incremental saving and resuming from checkpoints.
"""

import json
import random
import pickle
from pathlib import Path
from typing import Any, Dict, List, Set
from datetime import datetime
import gc

# ── helpers ──────────────────────────────────────────────────────────────────

def fmt_components(components: list[str]) -> str:
    return ", ".join(components) if components else "none"


def get_net_count_safely(netlist: dict) -> int:
    """Safely get net_count from netlist, handling missing fields."""
    if "net_count" in netlist:
        return netlist["net_count"]
    elif "nets" in netlist:
        return len(netlist.get("nets", []))
    else:
        return 0


def get_component_count_safely(netlist: dict) -> int:
    """Safely get component_count from netlist."""
    if "component_count" in netlist:
        return netlist["component_count"]
    else:
        # Count unique component references in nets
        comps = set()
        for net in netlist.get("nets", []):
            for conn in net.get("connections", []):
                ref = conn.get("ref", "")
                if ref and not ref.startswith("#"):
                    comps.add(ref)
        return len(comps)


def fmt_netlist_short(netlist: dict) -> str:
    """Compact human-readable netlist summary (≤ ~600 chars)."""
    nets = netlist.get("nets", [])
    if not nets:
        return "  No nets found"
    
    lines = []
    for n in nets[:10]:
        net_name = n.get('net_name', 'unnamed')
        connections = n.get('connections', [])
        conn_str = ", ".join(f"{c.get('ref', '?')}({c.get('pin_name', '?')})" for c in connections[:4])
        if len(connections) > 4:
            conn_str += "…"
        lines.append(f"  {net_name}: {conn_str}")
    
    return "\n".join(lines) if lines else "  No nets found"


def safe_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def get_record_name_safely(record: dict) -> str:
    """Safely get record name."""
    name = record.get('name', 'Unnamed')
    if '/' in name:
        return name.split('/')[-1]
    return name


# ── task builders ─────────────────────────────────────────────────────────────

SYSTEM = (
 """You are an expert EDA assistant. Given a circuit description, \
output a single JSON object matching the CircuitSpec schema exactly.

Required fields:
- title: string
- description: string  
- confidence_score: float 0.0–1.0
- needs_validation: bool
- components[]: each with ref, type, part_number, manufacturerPN, value, footprint, pins[], metadata[]
- nets[]: each with name, net_type (signal|power|ground), connected_pins[{ref, pin}]
- checklist[]: each with type (missing|low_confidence|alternatives), question, category, \
current_value, confidence, priority (1–3), rationale

Rules:
- part_number and manufacturerPN must always be in sync (same value)
- pins[] contains pin name strings e.g. ["VCC","GND","TXD","RXD"]
- metadata[] contains "key: value" strings e.g. ["datasheet: https://...", "position: x=40.6, y=152.4"]
- Generate a checklist item for every missing part_number, missing footprint, or placeholder value
- Output raw JSON only. No markdown. No explanation."""
)

# Pool of question templates for design_qa
QA_TEMPLATES = [
    ("How many nets does this design contain, and what are their names?",
     lambda r: f"The design contains {get_net_count_safely(r.get('netlist', {}))} nets: "
               + ", ".join(n.get('net_name', 'unnamed') for n in r.get('netlist', {}).get('nets', [])) + "."),
    ("What components are used in this design?",
     lambda r: f"The design uses {len(r.get('components_used', []))} component types: "
               + fmt_components(r.get('components_used', [])) + "."),
    ("What power rails are present in this schematic?",
     lambda r: "The power rails are: "
               + ", ".join(n.get('net_name', '') for n in r.get('netlist', {}).get('nets', [])
                           if n.get('net_name', '') in ('+3V3', 'GND', 'VCC', '+5V', '+12V', 'GND1', 'GND2'))
               + "."),
]


def build_design_qa(record: dict) -> list[dict]:
    """Build design QA samples."""
    samples = []
    
    # Safely get required fields
    netlist = record.get('netlist', {})
    components_used = record.get('components_used', [])
    
    # Net-count / component-list questions
    for q_tmpl, answer_func in QA_TEMPLATES:
        try:
            answer = answer_func(record)
            if answer and answer.strip():
                samples.append({
                    "task": "design_qa",
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content":
                         f"Schematic: {record.get('name', 'Unnamed')} — {record.get('description', '')}\n\n"
                         f"Components: {fmt_components(components_used)}\n\n"
                         f"Netlist summary:\n{fmt_netlist_short(netlist)}\n\n"
                         f"Question: {q_tmpl}"},
                        {"role": "assistant", "content": answer},
                    ]
                })
        except Exception:
            continue
    
    return samples


def build_net_tracing(record: dict) -> list[dict]:
    """One sample per net showing what components connect to it."""
    samples = []
    netlist = record.get('netlist', {})
    
    for net in netlist.get('nets', []):
        conns = net.get('connections', [])
        if not conns:
            continue
        
        try:
            conn_str = "\n".join(
                f"  - {c.get('ref', '?')} ({c.get('value', '?')}) pin {c.get('pin_number', '?')} [{c.get('pin_name', '?')}]"
                for c in conns
            )
            samples.append({
                "task": "net_tracing",
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content":
                     f"Schematic: {record.get('name', 'Unnamed')}\n\n"
                     f"YAML netlist:\n{record.get('yaml', '')[:1200]}\n\n"
                     f"Question: Which components and pins connect to the net '{net.get('net_name', 'unnamed')}'?"},
                    {"role": "assistant", "content":
                     f"The net '{net.get('net_name', 'unnamed')}' has {len(conns)} connection(s):\n{conn_str}"},
                ]
            })
        except Exception:
            continue
    
    return samples


def build_summarise(record: dict) -> list[dict]:
    """JSON/netlist → natural language description."""
    try:
        netlist = record.get('netlist', {})
        schematic_json = record.get('schematic_json', {})
        components_used = record.get('components_used', [])
        
        comp_count = get_component_count_safely(netlist)
        net_count = get_net_count_safely(netlist)
        
        # Safely get ICs
        ics = []
        for s in schematic_json.get('schematicSymbols', []):
            props = s.get('properties', [])
            if props and len(props) > 0:
                ref = props[0].get('value', '')
                if ref.startswith('IC'):
                    entry_name = s.get('entryName', '')
                    ics.append(f"{ref} ({entry_name})")
        
        ic_str = ", ".join(ics) if ics else "none"
        
        summary = (
            f"This is a {record.get('category', 'generic')} design ({get_record_name_safely(record)}) "
            f"containing {comp_count} components across {net_count} nets. "
            f"Integrated circuits: {ic_str}. "
            f"Key components include: {fmt_components(components_used[:8])}. "
            f"{record.get('description', '')}"
        )
        
        return [{
            "task": "summarise",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content":
                 "Summarise the following schematic in plain English for an engineer who hasn't seen it.\n\n"
                 f"```json\n{safe_json(schematic_json)[:2000]}\n```\n\n"
                 f"Netlist:\n{fmt_netlist_short(netlist)}"},
                {"role": "assistant", "content": summary},
            ]
        }]
    except Exception:
        return []


def build_generate(record: dict) -> list[dict]:
    """Natural language description → .kicad_sch text."""
    try:
        prompt = (
            f"Generate a valid KiCad schematic in json format for a {record.get('category', 'generic')} board "
            f"called '{get_record_name_safely(record)}' with the following specification:\n\n"
            f"{record.get('description', '')}\n\n"
            f"Required components: {fmt_components(record.get('components_used', []))}\n\n"
            "Output only the raw JSON content."
        )
        
        schematic_content = record.get('schematic', '')
        if not schematic_content:
            schematic_content = "{}"
        
        return [{
            "task": "generate",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": schematic_content},
            ]
        }]
    except Exception:
        return []


# ── main ──────────────────────────────────────────────────────────────────────

class CheckpointManager:
    """Manages saving and loading of processing checkpoints."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.checkpoint_file = output_dir / "checkpoint.pkl"
        self.processed_records_file = output_dir / "processed_records.json"
        self.samples_file = output_dir / "generated_samples.jsonl"
        
    def save_checkpoint(self, processed_indices: Set[int], all_samples: List[dict], 
                       current_index: int, total_records: int):
        """Save current progress."""
        checkpoint_data = {
            "processed_indices": list(processed_indices),
            "current_index": current_index,
            "total_records": total_records,
            "samples_count": len(all_samples),
            "timestamp": datetime.now().isoformat()
        }
        
        with open(self.checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        
        # Also save processed record names for human readability
        with open(self.processed_records_file, 'w', encoding='utf-8') as f:
            json.dump({
                "processed_indices": list(processed_indices),
                "last_index": current_index,
                "total_processed": len(processed_indices),
                "samples_generated": len(all_samples),
                "timestamp": datetime.now().isoformat()
            }, f, indent=2)
    
    def load_checkpoint(self) -> tuple[Set[int], List[dict], int]:
        """Load previous progress. Returns (processed_indices, samples, last_index)."""
        if not self.checkpoint_file.exists():
            return set(), [], 0
        
        try:
            with open(self.checkpoint_file, 'rb') as f:
                checkpoint = pickle.load(f)
            
            # Load previously generated samples from chunks instead
            samples = []
            chunk_files = sorted(self.output_dir.glob("samples_chunk_*.jsonl"))
            for chunk_file in chunk_files:
                with open(chunk_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            samples.append(json.loads(line))
            
            processed_indices = set(checkpoint.get("processed_indices", []))
            last_index = checkpoint.get("current_index", 0)
            
            print(f"📌 Found checkpoint: {len(processed_indices)} records already processed")
            print(f"   Generated {len(samples)} samples so far")
            
            return processed_indices, samples, last_index
        except Exception as e:
            print(f"⚠️ Could not load checkpoint: {e}")
            return set(), [], 0


def save_samples_to_chunks(samples: List[dict], output_dir: Path, chunk_size: int = 50000):
    """Save samples to chunk files without loading all into memory at once."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    num_chunks = (len(samples) + chunk_size - 1) // chunk_size
    
    for i in range(num_chunks):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, len(samples))
        chunk_samples = samples[start_idx:end_idx]
        
        chunk_file = output_dir / f"samples_chunk_{i:04d}.jsonl"
        with open(chunk_file, 'w', encoding='utf-8') as f:
            for sample in chunk_samples:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        
        print(f"  Saved chunk {i+1}/{num_chunks}: {len(chunk_samples)} samples")
        
        # Free memory
        del chunk_samples
        gc.collect()


def load_records_with_checkpoint(input_path: str, output_dir: Path, force_reload: bool = False) -> tuple[List[tuple], Set[int], List[dict], int]:
    """
    Load records and checkpoint information.
    Returns (records, processed_indices, existing_samples, last_index)
    """
    checkpoint_mgr = CheckpointManager(output_dir)
    
    # Load existing checkpoint if not forcing reload
    processed_indices, existing_samples, last_index = set(), [], 0
    if not force_reload:
        processed_indices, existing_samples, last_index = checkpoint_mgr.load_checkpoint()
    
    # Load records
    records = []
    input_p = Path(input_path)
    
    if input_p.is_dir():
        print(f"📁 Scanning directory: {input_path}")
        json_files = list(input_p.rglob("*.json"))
        print(f"Found {len(json_files)} JSON files")
        
        for idx, json_file in enumerate(json_files):
            # Skip if already processed and not forcing reload
            if idx in processed_indices and not force_reload:
                continue
                
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    if isinstance(data, dict):
                        if "netlist" in data or ("schematic_json" in data and "netlist" in data):
                            records.append((idx, data))
                        elif "name" in data and "description" in data:
                            records.append((idx, data))
                    elif isinstance(data, list):
                        for item in data:
                            if isinstance(item, dict) and ("name" in item or "netlist" in item):
                                records.append((idx, item))
            except:
                pass
            
            if (idx + 1) % 1000 == 0:
                print(f"  Scanned {idx + 1}/{len(json_files)} files... ({len(records)} new valid)")
        
        print(f"✅ Found {len(records)} new records to process")
        
    else:
        print(f"📄 Loading file: {input_path}")
        with open(input_path, 'r', encoding='utf-8') as f:
            first = f.read(1)
            f.seek(0)
            if first == '[':
                data = json.load(f)
                records = [(i, item) for i, item in enumerate(data) if isinstance(item, dict)]
            else:
                records = [(i, json.loads(line)) for i, line in enumerate(f) if line.strip()]
    
    return records, processed_indices, existing_samples, last_index


def process_record_with_index(record_data: tuple) -> tuple[int, List[dict], bool]:
    """Process a single record with its index. Returns (index, samples, success)."""
    idx, record = record_data
    
    # Skip records without netlist
    if 'netlist' not in record:
        return idx, [], False
    
    try:
        samples = []
        samples += build_design_qa(record)
        samples += build_net_tracing(record)
        samples += build_summarise(record)
        samples += build_generate(record)
        return idx, samples, True
    except Exception:
        return idx, [], False


def main(input_path: str, output_dir: str, seed: int = 42, max_records: int = None, 
         force_reload: bool = False, save_interval: int = 100) -> None:
    """
    Load circuit records from file or folder and generate training dataset.
    """
    random.seed(seed)
    output_p = Path(output_dir)
    output_p.mkdir(parents=True, exist_ok=True)
    
    # Load records with checkpoint
    records_data, processed_indices, existing_samples, last_processed_index = load_records_with_checkpoint(
        input_path, output_p, force_reload
    )
    
    if not records_data:
        print("❌ No new records to process.")
        if existing_samples:
            print(f"✅ Using {len(existing_samples)} previously generated samples")
            # Save existing samples to chunks
            if existing_samples:
                print(f"\n💾 Saving existing samples to chunks...")
                save_samples_to_chunks(existing_samples, output_p)
        else:
            print("❌ No records found. Exiting.")
            return
    
    # Apply max_records limit
    if max_records and len(records_data) > max_records:
        print(f"🔒 Limiting to {max_records} new records (from {len(records_data)})")
        records_data = records_data[:max_records]
    
    # Process records
    print(f"\n🔨 Processing {len(records_data)} new records...")
    all_samples = existing_samples.copy()
    successful_indices = set(processed_indices)
    failed_count = 0
    
    start_time = datetime.now()
    
    for batch_idx, record_data in enumerate(records_data):
        idx, samples, success = process_record_with_index(record_data)
        
        if success:
            all_samples.extend(samples)
            successful_indices.add(idx)
        else:
            failed_count += 1
        
        # Save checkpoint periodically
        total_processed = len(successful_indices)
        if (batch_idx + 1) % save_interval == 0:
            checkpoint_mgr = CheckpointManager(output_p)
            checkpoint_mgr.save_checkpoint(successful_indices, all_samples, idx, len(records_data))
            
            # Save samples to chunks incrementally
            if len(all_samples) % 50000 < 100:  # Save when we've added ~50k new samples
                print(f"  💾 Saving samples to chunks...")
                save_samples_to_chunks(all_samples, output_p)
            
            elapsed = (datetime.now() - start_time).total_seconds()
            rate = total_processed / elapsed if elapsed > 0 else 0
            print(f"  Processed {total_processed} records... ({len(all_samples)} samples, {rate:.1f} rec/sec)")
        
        # Print progress every 1000 records
        if (batch_idx + 1) % 1000 == 0:
            print(f"  📊 Progress: {batch_idx + 1}/{len(records_data)} new records, "
                  f"Total processed: {total_processed}, Failed: {failed_count}")
    
    # Final checkpoint
    checkpoint_mgr = CheckpointManager(output_p)
    checkpoint_mgr.save_checkpoint(successful_indices, all_samples, len(records_data), len(records_data))
    
    elapsed_total = (datetime.now() - start_time).total_seconds()
    print(f"\n✅ Processed {len(successful_indices) - len(processed_indices)} new records, "
          f"{failed_count} failed in {elapsed_total:.1f} seconds")
    print(f"📊 Total samples: {len(all_samples)}")
    
    if not all_samples:
        print("❌ No samples generated. Exiting.")
        return
    
    # Save final samples to chunks
    print(f"\n💾 Saving final samples to chunks...")
    save_samples_to_chunks(all_samples, output_p)
    
    # Now create train/val/test splits by streaming from chunks
    print(f"\n🔀 Creating train/val/test splits...")
    
    # First, collect all chunk files
    chunk_files = sorted(output_p.glob("samples_chunk_*.jsonl"))
    
    if not chunk_files:
        print("❌ No chunk files found")
        return
    
    # Count total samples across chunks
    total_samples = 0
    for chunk_file in chunk_files:
        with open(chunk_file, 'r', encoding='utf-8') as f:
            total_samples += sum(1 for _ in f)
    
    print(f"Total samples across all chunks: {total_samples}")
    
    # Calculate split boundaries
    train_end = int(total_samples * 0.80)
    val_end = int(total_samples * 0.90)
    
    # Process chunks sequentially and write to split files
    split_files = {
        "train": open(output_p / "train.jsonl", "w", encoding='utf-8'),
        "val": open(output_p / "val.jsonl", "w", encoding='utf-8'),
        "test": open(output_p / "test.jsonl", "w", encoding='utf-8')
    }
    
    current_pos = 0
    for chunk_file in chunk_files:
        with open(chunk_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                if current_pos < train_end:
                    split_files["train"].write(line)
                elif current_pos < val_end:
                    split_files["val"].write(line)
                else:
                    split_files["test"].write(line)
                
                current_pos += 1
        
        print(f"  Processed {chunk_file.name}")
    
    # Close all split files
    for f in split_files.values():
        f.close()
    
    # Print split statistics
    print(f"\n{'='*50}")
    print("DATASET STATISTICS")
    print(f"{'='*50}")
    for split_name in ["train", "val", "test"]:
        split_file = output_p / f"{split_name}.jsonl"
        if split_file.exists():
            with open(split_file, 'r', encoding='utf-8') as f:
                count = sum(1 for _ in f)
            print(f"  {split_name}: {count} samples")
    
    # Count tasks from the first chunk (sampling)
    task_counts = {}
    sample_count = 0
    for chunk_file in chunk_files[:3]:  # Sample first 3 chunks for stats
        with open(chunk_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip() and sample_count < 10000:  # Sample up to 10k samples
                    sample = json.loads(line)
                    task = sample.get('task', 'unknown')
                    task_counts[task] = task_counts.get(task, 0) + 1
                    sample_count += 1
    
    if task_counts:
        print("\nTask distribution (sampled):")
        for task, count in sorted(task_counts.items(), key=lambda x: -x[1]):
            percentage = (count / sample_count) * 100
            print(f"  {task}: {count} ({percentage:.1f}%)")
    
    # Save final summary
    summary = {
        "input_path": str(Path(input_path).absolute()),
        "total_records_processed": len(successful_indices),
        "failed_records": failed_count,
        "total_samples_generated": total_samples,
        "split_sizes": {
            "train": sum(1 for _ in open(output_p / "train.jsonl", 'r', encoding='utf-8')),
            "val": sum(1 for _ in open(output_p / "val.jsonl", 'r', encoding='utf-8')),
            "test": sum(1 for _ in open(output_p / "test.jsonl", 'r', encoding='utf-8'))
        },
        "seed": seed,
        "completed_at": datetime.now().isoformat(),
        "checkpoint_used": not force_reload,
        "resumed_from": len(processed_indices) if processed_indices else 0
    }
    
    summary_file = output_p / "dataset_summary.json"
    with open(summary_file, "w", encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"\n📝 Summary saved to {summary_file}")
    
    # Clean up checkpoint files after successful completion
    checkpoint_file = output_p / "checkpoint.pkl"
    if checkpoint_file.exists():
        checkpoint_file.unlink()
        print(f"🧹 Checkpoint file removed (processing complete)")
    
    # Optional: Remove chunk files to save space (uncomment if desired)
    # for chunk_file in chunk_files:
    #     chunk_file.unlink()
    # print(f"🧹 Chunk files removed")


if __name__ == "__main__":
    import sys
    
    # Default paths
    input_path = r"E:\\HuggingFace_Schematics"
    output_dir = r"output/dataset"
    max_records = None
    force_reload = False
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]
    
    # Check for flags
    for i, arg in enumerate(sys.argv):
        if arg == "--max-records" and i + 1 < len(sys.argv):
            try:
                max_records = int(sys.argv[i + 1])
            except ValueError:
                print(f"⚠️ Invalid max_records value: {sys.argv[i + 1]}")
        if arg == "--force-reload":
            force_reload = True
            print("⚠️ Force reload mode: ignoring existing checkpoint")
    
    main(input_path, output_dir, max_records=max_records, force_reload=force_reload, save_interval=100)