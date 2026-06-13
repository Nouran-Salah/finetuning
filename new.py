"""
build_dataset.py
Converts raw KiCad schematic JSON records into CircuitSpec instruction-tuning samples.
Supports incremental saving and resuming from checkpoints.
"""

import json
import re
import random
import pickle
from pathlib import Path
from typing import Any, Dict, List, Set, Optional, Tuple
from datetime import datetime

# ── type classification maps ──────────────────────────────────────────────────

NET_TYPE_MAP = {
    "power":  {"+3V3", "+3.3V", "+5V", "+12V", "+24V", "VCC", "VDD", "VBAT",
               "VBUS", "EXT_5V"},
    "ground": {"GND", "GND1", "GND2", "AGND", "DGND", "PGND"},
}

COMPONENT_TYPE_MAP = {
    ("Device", "R"):            "resistor",
    ("Device", "C"):            "capacitor",
    ("Device", "L"):            "inductor",
    ("Device", "LED"):          "LED",
    ("Device", "D"):            "diode",
    ("Device", "Q"):            "transistor",
    ("pspice", "INDUCTOR"):     "inductor",
    ("Connector", "Barrel_Jack"): "power connector",
    ("Connector", "Conn_01x04_Female"): "connector",
    ("Connector", "Conn_01x04_Male"):   "connector",
    ("Connector", "Conn_01x02_Male"):   "connector",
    ("Antenna",   "SR4G053"):   "GNSS antenna",
    ("MAX-8C",    "MAX-8C-0"):  "GPS module",
    ("TC1108",    "TC1108-3.3VDBTR"): "LDO regulator",
    ("LM358D",    "LM358D"):    "op-amp",
    ("ESP32-DEVKITC", "ESP32-DEVKITC"): "microcontroller",
    ("MAX485_MODULE_5V_LOGIC_TLL_TO_RS-485_CONVERTER",
     "MAX485_MODULE_5V_LOGIC_TLL_TO_RS-485_CONVERTER"): "RS485 converter",
}

# ── helpers ───────────────────────────────────────────────────────────────────

def fmt_components(components: list[str]) -> str:
    return ", ".join(components) if components else "none"


def get_net_count_safely(netlist: dict) -> int:
    if "net_count" in netlist:
        return netlist["net_count"]
    return len(netlist.get("nets", []))


def get_component_count_safely(netlist: dict) -> int:
    if "component_count" in netlist:
        return netlist["component_count"]
    comps = set()
    for net in netlist.get("nets", []):
        for conn in net.get("connections", []):
            ref = conn.get("ref", "")
            if ref and not ref.startswith("#"):
                comps.add(ref)
    return len(comps)


def fmt_netlist_short(netlist: dict) -> str:
    nets = netlist.get("nets", [])
    if not nets:
        return "  No nets found"
    lines = []
    for n in nets[:10]:
        net_name = n.get("net_name", "unnamed")
        connections = n.get("connections", [])
        conn_str = ", ".join(
            f"{c.get('ref','?')}({c.get('pin_name','?')})"
            for c in connections[:4]
        )
        if len(connections) > 4:
            conn_str += "…"
        lines.append(f"  {net_name}: {conn_str}")
    return "\n".join(lines) if lines else "  No nets found"


def safe_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)


def get_record_name_safely(record: dict) -> str:
    name = record.get("name", "Unnamed")
    return name.split("/")[-1] if "/" in name else name


def classify_net_type(net_name: str) -> str:
    for net_type, names in NET_TYPE_MAP.items():
        if net_name in names or net_name.startswith("+"):
            return net_type
    return "signal"


def infer_type(library: str, entry: str, value: str) -> str:
    result = COMPONENT_TYPE_MAP.get((library, entry))
    if result:
        return result
    # Fallback heuristics
    lib_lower = library.lower()
    if "connector" in lib_lower:
        return "connector"
    if "power" in lib_lower:
        return "power symbol"
    if "sensor" in lib_lower:
        return "sensor"
    return f"{library} {entry}".strip()


# ── lib_symbols extractor ─────────────────────────────────────────────────────

def extract_lib_symbols_meta(kicad_sch_text: str) -> dict:
    """
    Parse the lib_symbols block from raw .kicad_sch text.
    Returns dict keyed by 'Library:EntryName' with all properties + pin defs.
    """
    meta = {}

    lib_sym_match = re.search(r'\(lib_symbols\s*(.*)', kicad_sch_text, re.DOTALL)
    if not lib_sym_match:
        return meta

    lib_block = lib_sym_match.group(1)

    # ── paren-depth walk to split top-level symbol blocks ────────────────────
    depth = 1
    blocks = []
    current_start = None
    i = 0
    while i < len(lib_block) and depth > 0:
        ch = lib_block[i]
        if ch == "(":
            if depth == 1:
                current_start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 1 and current_start is not None:
                blocks.append(lib_block[current_start: i + 1])
                current_start = None
        i += 1

    for block in blocks:
        name_m = re.match(r'\(symbol\s+"([^"]+)"', block)
        if not name_m:
            continue
        sym_key = name_m.group(1)
        if ":" not in sym_key:          # skip sub-symbol blocks
            continue

        entry = {
            "footprint":      "",
            "datasheet":      "",
            "manufacturer":   "",       # MANUFACTURER property
            "mf":             "",       # MF property (often distributor/brand name)
            "mp":             "",       # MP property (manufacturer part number)
            "description":    "",
            "availability":   "",
            "partrev":        "",
            "snapeda_link":   "",
            "check_prices":   "",
            "package":        "",
            "price":          "",
            "standard":       "",
            "ki_description": "",
            "ki_keywords":    "",
            "ki_fp_filters":  "",
            "pins":           {},
        }

        # ── extract all (property "Key" "Value") pairs ────────────────────────
        for prop_m in re.finditer(r'\(property\s+"([^"]+)"\s+"([^"]*)"', block):
            key   = prop_m.group(1).strip()
            value = prop_m.group(2).strip()

            if key == "Footprint":
                entry["footprint"] = value
            elif key == "Datasheet":
                entry["datasheet"] = value
            elif key == "MANUFACTURER":
                entry["manufacturer"] = value
            elif key == "MF":
                entry["mf"] = value
            elif key == "MP":
                entry["mp"] = value
            elif key == "Description":
                entry["description"] = " ".join(value.split())   # collapse whitespace
            elif key == "Availability":
                entry["availability"] = value
            elif key == "PARTREV":
                entry["partrev"] = value
            elif key == "SnapEDA_Link":
                entry["snapeda_link"] = value
            elif key == "Check_prices":
                entry["check_prices"] = value
            elif key == "Package":
                entry["package"] = value
            elif key == "Price":
                entry["price"] = value
            elif key == "STANDARD":
                entry["standard"] = value
            elif key == "ki_description":
                entry["ki_description"] = value
            elif key == "ki_keywords":
                entry["ki_keywords"] = value
            elif key == "ki_fp_filters":
                entry["ki_fp_filters"] = value

        # ── extract pin definitions ───────────────────────────────────────────
        for pin_m in re.finditer(
            r'\(pin\s+(\S+)\s+\S+\s+\(at[^)]+\)\s+\(length[^)]+\)'
            r'\s+\(name\s+"([^"]*)"\s*(?:\([^)]*\))?\s*\)'
            r'\s+\(number\s+"([^"]*)"\s*(?:\([^)]*\))?\s*\)',
            block,
        ):
            entry["pins"][pin_m.group(3)] = {
                "name": pin_m.group(2),
                "type": pin_m.group(1),
            }

        meta[sym_key] = entry

    return meta


# ── CircuitSpec builders ──────────────────────────────────────────────────────

def compute_confidence(components: list[dict]) -> float:
    if not components:
        return 0.0
    scored = sum(
        1.0
        - (0.2 if not c.get("part_number")  else 0)
        - (0.1 if not c.get("footprint")     else 0)
        - (0.1 if not c.get("manufacturer")  else 0)
        for c in components
    )
    return round(scored / len(components), 2)


def build_checklist_from_components(components: list[dict], nets: list[dict]) -> list[dict]:
    items = []
    for c in components:
        # Missing or placeholder part number
        if not c.get("part_number") or c["part_number"] in ("R", "C", "L", "D", "Q"):
            items.append({
                "type":          "missing",
                "question":      f"What is the part number for {c['ref']} ({c['type']})?",
                "category":      "component",
                "current_value": c.get("value"),
                "confidence":    None,
                "priority":      1,
                "rationale":     "part_number is required for BOM generation",
            })
        # Missing footprint
        if not c.get("footprint"):
            items.append({
                "type":          "missing",
                "question":      f"What footprint should {c['ref']} ({c.get('value', '?')}) use?",
                "category":      "footprint",
                "current_value": None,
                "confidence":    None,
                "priority":      2,
                "rationale":     "Footprint is required for PCB layout",
            })
        # Unknown manufacturer
        if not c.get("manufacturer"):
            items.append({
                "type":          "low_confidence",
                "question":      f"Who manufactures {c['ref']} ({c.get('part_number', '?')})?",
                "category":      "manufacturer",
                "current_value": None,
                "confidence":    0.4,
                "priority":      3,
                "rationale":     "Manufacturer name needed for sourcing and BOM",
            })
        # Generic passive values
        if c["type"] in ("resistor", "capacitor", "inductor") \
                and c.get("value") in (None, "R", "C", "L"):
            items.append({
                "type":          "low_confidence",
                "question":      f"What is the actual value for {c['ref']} ({c['type']})?",
                "category":      "component_value",
                "current_value": c.get("value"),
                "confidence":    0.3,
                "priority":      2,
                "rationale":     "Placeholder value — real value required for simulation/BOM",
            })
    # Single-connection nets (likely dangling)
    for net in nets:
        if len(net.get("connected_pins", [])) < 2:
            items.append({
                "type":          "low_confidence",
                "question":      f"Net '{net['name']}' has only one connection — is this intentional?",
                "category":      "connectivity",
                "current_value": net["name"],
                "confidence":    0.4,
                "priority":      1,
                "rationale":     "Single-pin nets usually indicate a missing connection",
            })
    return sorted(items, key=lambda x: x["priority"])


def build_ground_truth(record: dict) -> dict:
    """
    Convert one raw KiCad dataset record into the full CircuitSpec ground-truth
    dict, pulling ALL properties (MP, MANUFACTURER, MF, SnapEDA_Link, etc.)
    from the raw lib_symbols block of the .kicad_sch text.
    """
    raw_netlist = record.get("netlist", {})
    raw_symbols = record.get("schematic_json", {}).get("schematicSymbols", [])
    schematic   = record.get("schematic", "")

    # Full property + pin metadata keyed by "Library:EntryName"
    lib_meta = extract_lib_symbols_meta(schematic)

    # (ref, pin_number) → net_name  — for wiring pins to nets
    pin_to_net: dict[tuple, str] = {}
    for net in raw_netlist.get("nets", []):
        for conn in net.get("connections", []):
            pin_to_net[(conn["ref"], conn["pin_number"])] = net["net_name"]

    components: list[dict] = []
    seen_refs: set[str] = set()

    for sym in raw_symbols:
        props = {p["key"]: p["value"] for p in sym.get("properties", [])}
        ref   = props.get("Reference", "")

        # Skip power symbols (#PWR, #FLG) and duplicates
        if not ref or ref.startswith("#"):
            continue
        if ref in seen_refs:
            continue
        seen_refs.add(ref)

        # Get library nickname and entry name safely
        library_nickname = sym.get("libraryNickname", "")
        entry_name = sym.get("entryName", "")
        
        lib_key = f"{library_nickname}:{entry_name}" if library_nickname and entry_name else entry_name
        meta    = lib_meta.get(lib_key, {})
        value   = props.get("Value", "")
        pos     = sym.get("position", {})

        # ── part_number: MP (manufacturer PN) > schematic Value > symbol name ─
        part_number = (
            meta.get("mp")
            or (value if value not in (entry_name, "") else "")
            or entry_name
        )

        # ── manufacturer: MANUFACTURER property, fall back to MF ─────────────
        manufacturer = meta.get("manufacturer") or meta.get("mf") or None

        # ── pins: merge lib pin definitions with resolved net names ───────────
        lib_pins  = meta.get("pins", {})
        pins_list = []
        for pin_num, pin_info in sorted(lib_pins.items(), key=lambda x: x[0].zfill(4)):
            pins_list.append({
                "pin_number": pin_num,
                "pin_name":   pin_info["name"],
                "pin_type":   pin_info["type"],
                "net":        pin_to_net.get((ref, pin_num), ""),
            })

        # ── metadata[]: all rich properties as "key: value" strings ──────────
        metadata: list[str] = []

        def _add(key: str, val: str, skip_vals=("", "~", "None")):
            if val and val not in skip_vals:
                metadata.append(f"{key}: {val}")

        _add("description",  meta.get("description", ""))
        _add("datasheet",    meta.get("datasheet", ""))
        _add("snapeda_link", meta.get("snapeda_link", ""))
        _add("check_prices", meta.get("check_prices", ""))
        _add("availability", meta.get("availability", ""))
        _add("partrev",      meta.get("partrev", ""))
        _add("package",      meta.get("package", ""))
        _add("price",        meta.get("price", ""))
        _add("standard",     meta.get("standard", ""))
        _add("ki_keywords",  meta.get("ki_keywords", ""))
        _add("ki_description", meta.get("ki_description", ""))
        _add("ki_fp_filters",  meta.get("ki_fp_filters", ""))
        metadata.append(
            f"position: x={pos.get('x', 0)}, y={pos.get('y', 0)}, angle={pos.get('angle', 0)}"
        )
        if library_nickname:
            metadata.append(f"library: {library_nickname}")
        if meta.get("mf"):
            metadata.append(f"mf: {meta['mf']}")

        components.append({
            "ref":            ref,
            "type":           infer_type(library_nickname, entry_name, value),
            "part_number":    part_number,
            "manufacturerPN": part_number,          # always synced with part_number
            "value":          value or None,
            "footprint":      (
                meta.get("footprint")
                or props.get("Footprint")
                or None
            ),
            "manufacturer":   manufacturer,
            "mf":             meta.get("mf") or None,
            # pins[]: simple list of non-tilde pin names (for Component.pins schema)
            "pins":           [p["pin_name"] for p in pins_list if p["pin_name"] != "~"],
            # pins_detail[]: full objects for net cross-referencing
            "pins_detail":    pins_list,
            "metadata":       metadata,
        })

    # ── nets ──────────────────────────────────────────────────────────────────
    nets: list[dict] = []
    for net in raw_netlist.get("nets", []):
        connections = [
            {
                "ref":        conn["ref"],
                "pin_number": conn["pin_number"],
                "pin_name":   conn.get("pin_name", "~"),
                "pin_type":   conn.get("pin_type", "passive"),
            }
            for conn in net.get("connections", [])
            if not conn["ref"].startswith("#")
        ]
        if not connections:
            continue
        nets.append({
            "name":           net["net_name"],
            "net_type":       classify_net_type(net["net_name"]),
            "connected_pins": [
                {"ref": c["ref"], "pin": c["pin_number"]}
                for c in connections
            ],
        })

    checklist = build_checklist_from_components(components, nets)

    return {
        "title":            record.get("name", "Unnamed"),
        "description":      record.get("description", ""),
        "components":       components,
        "nets":             nets,
        "confidence_score": compute_confidence(components),
        "needs_validation": bool(checklist),
        "checklist":        checklist,
    }


# ── system prompt ─────────────────────────────────────────────────────────────

SYSTEM = """\
You are an expert EDA assistant. Given a circuit description, output a single \
JSON object matching the CircuitSpec schema exactly.

Required top-level fields:
  title, description, confidence_score (0.0–1.0), needs_validation (bool),
  components[], nets[], checklist[]

components[] — each item must contain:
  ref, type, part_number, manufacturerPN (always equal to part_number),
  value, footprint, manufacturer, mf,
  pins[]        — list of pin name strings e.g. ["VCC","GND","TXD"]
  pins_detail[] — list of {pin_number, pin_name, pin_type, net}
  metadata[]    — "key: value" strings, e.g.:
                  ["description: ...", "datasheet: ...", "snapeda_link: ...",
                   "check_prices: ...", "availability: ...", "partrev: ...",
                   "package: ...", "price: ...", "standard: ...",
                   "ki_keywords: ...", "ki_description: ...",
                   "ki_fp_filters: ...", "position: x=.., y=.., angle=..",
                   "library: ...", "mf: ..."]

nets[] — each item:
  name, net_type (signal|power|ground),
  connected_pins[] — list of {ref, pin}

checklist[] — each item:
  type (missing|low_confidence|alternatives), question, category,
  current_value, confidence (0–1 or null), priority (1–3), rationale

Rules:
- part_number and manufacturerPN must always be identical
- Generate a checklist item for every missing part_number, missing footprint,
  unknown manufacturer, placeholder value (R/C/L), or dangling net
- Output raw JSON only. No markdown fences. No explanation.\
"""


# ── task builders ─────────────────────────────────────────────────────────────

QA_TEMPLATES = [
    (
        "How many nets does this design contain, and what are their names?",
        lambda r: (
            f"The design contains {get_net_count_safely(r.get('netlist', {}))} nets: "
            + ", ".join(
                n.get("net_name", "unnamed")
                for n in r.get("netlist", {}).get("nets", [])
            ) + "."
        ),
    ),
    (
        "What components are used in this design?",
        lambda r: (
            f"The design uses {len(r.get('components_used', []))} component types: "
            + fmt_components(r.get("components_used", [])) + "."
        ),
    ),
    (
        "What power rails are present in this schematic?",
        lambda r: "The power rails are: "
            + ", ".join(
                n.get("net_name", "")
                for n in r.get("netlist", {}).get("nets", [])
                if classify_net_type(n.get("net_name", "")) in ("power", "ground")
            ) + ".",
    ),
]


def build_design_qa(record: dict, gt_json: str) -> list[dict]:
    """Q&A pairs grounded in the ground-truth CircuitSpec."""
    samples = []
    netlist = record.get("netlist", {})
    components_used = record.get("components_used", [])

    for q_tmpl, answer_func in QA_TEMPLATES:
        try:
            answer = answer_func(record)
            if answer and answer.strip():
                samples.append({
                    "task": "design_qa",
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": (
                            f"Schematic: {record.get('name', 'Unnamed')} — "
                            f"{record.get('description', '')}\n\n"
                            f"Components: {fmt_components(components_used)}\n\n"
                            f"Netlist summary:\n{fmt_netlist_short(netlist)}\n\n"
                            f"Question: {q_tmpl}"
                        )},
                        {"role": "assistant", "content": answer},
                    ],
                })
        except Exception:
            continue

    return samples


def build_net_tracing(record: dict, gt: dict) -> list[dict]:
    """One sample per net: which components + pins connect to it."""
    samples = []
    for net in gt.get("nets", []):
        pins = net.get("connected_pins", [])
        if not pins:
            continue
        conn_str = "\n".join(
            f"  - {p['ref']} pin {p['pin']}"
            for p in pins
        )
        samples.append({
            "task": "net_tracing",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": (
                    f"Schematic: {record.get('name', 'Unnamed')}\n\n"
                    f"CircuitSpec (JSON):\n{json.dumps(gt, indent=2)[:2000]}\n\n"
                    f"Question: Which components and pins connect to the net '{net['name']}'?"
                )},
                {"role": "assistant", "content": (
                    f"The net '{net['name']}' ({net['net_type']}) has "
                    f"{len(pins)} connection(s):\n{conn_str}"
                )},
            ],
        })
    return samples


def build_component_detail(record: dict, gt: dict) -> list[dict]:
    """One sample per component: query ref → return full component object."""
    samples = []
    for comp in gt.get("components", [])[:4]:   # cap at 4 per record
        samples.append({
            "task": "component_detail",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": (
                    f"Schematic: {record.get('name', 'Unnamed')}\n\n"
                    f"Return the full component object for ref '{comp['ref']}', "
                    f"including all pins_detail entries with their resolved net names."
                )},
                {"role": "assistant", "content": json.dumps(comp, indent=2)},
            ],
        })
    return samples


def build_summarise(record: dict, gt: dict) -> list[dict]:
    """Schematic JSON → plain English summary."""
    try:
        comp_count = len(gt.get("components", []))
        net_count  = len(gt.get("nets", []))
        comp_names = [
            f"{c['ref']} ({c['part_number']})"
            for c in gt.get("components", [])[:6]
        ]
        summary = (
            f"This is a {record.get('category', 'generic')} design "
            f"({get_record_name_safely(record)}) containing {comp_count} "
            f"components across {net_count} nets. "
            f"Key parts: {', '.join(comp_names)}. "
            f"{record.get('description', '')}"
        )
        return [{
            "task": "summarise",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": (
                    "Summarise the following CircuitSpec in plain English "
                    "for an engineer who hasn't seen it.\n\n"
                    f"```json\n{json.dumps(gt, indent=2)[:2500]}\n```"
                )},
                {"role": "assistant", "content": summary},
            ],
        }]
    except Exception:
        return []


def build_generate(record: dict, gt_json: str) -> list[dict]:
    """Natural language description → full CircuitSpec JSON."""
    try:
        prompt = (
            f"Generate a complete CircuitSpec JSON for a "
            f"{record.get('category', 'generic')} board called "
            f"'{get_record_name_safely(record)}'.\n\n"
            f"Specification: {record.get('description', '')}\n\n"
            f"Required components: {fmt_components(record.get('components_used', []))}\n\n"
            "Include all component properties (part_number, manufacturerPN, "
            "manufacturer, mf, footprint, pins, pins_detail, metadata), "
            "all nets with connected_pins, and a checklist for any unknowns."
        )
        return [{
            "task": "generate",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user",   "content": prompt},
                {"role": "assistant", "content": gt_json},
            ],
        }]
    except Exception:
        return []


def build_partial_completion(record: dict, gt: dict, gt_json: str) -> list[dict]:
    """Partial CircuitSpec (refs + types only) → complete with all fields."""
    try:
        partial = {
            "title":       gt["title"],
            "description": gt["description"],
            "components": [
                {
                    "ref":   c["ref"],
                    "type":  c["type"],
                    "value": c.get("value"),
                }
                for c in gt.get("components", [])
            ],
            "nets":    [],
            "checklist": [],
        }
        return [{
            "task": "partial_completion",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": (
                    "Complete this partial CircuitSpec by adding all missing fields: "
                    "part_number, manufacturerPN, manufacturer, mf, footprint, "
                    "pins, pins_detail, metadata for each component; "
                    "fill in nets with connected_pins; "
                    "and generate the checklist.\n\n"
                    + json.dumps(partial, indent=2)
                )},
                {"role": "assistant", "content": gt_json},
            ],
        }]
    except Exception:
        return []


# ── validation ────────────────────────────────────────────────────────────────

def validate_ground_truth(gt: dict) -> tuple[bool, str]:
    """Basic structural validation of a ground-truth CircuitSpec dict."""
    try:
        assert "title" in gt,       "missing title"
        assert "components" in gt,  "missing components"
        assert "nets" in gt,        "missing nets"
        assert isinstance(gt["components"], list), "components not a list"
        assert isinstance(gt["nets"], list),       "nets not a list"

        comp_refs = {c["ref"] for c in gt["components"]}

        for c in gt["components"]:
            for field in ("ref", "type", "part_number", "manufacturerPN"):
                assert field in c, f"component missing '{field}'"
            assert c["part_number"] == c["manufacturerPN"], \
                f"{c['ref']}: part_number / manufacturerPN mismatch"
            assert isinstance(c.get("pins", []),        list), f"{c['ref']}: pins not list"
            assert isinstance(c.get("pins_detail", []), list), f"{c['ref']}: pins_detail not list"
            assert isinstance(c.get("metadata", []),    list), f"{c['ref']}: metadata not list"

        for net in gt["nets"]:
            assert "name" in net,            "net missing 'name'"
            assert "net_type" in net,        "net missing 'net_type'"
            assert net["net_type"] in ("signal", "power", "ground"), \
                f"invalid net_type '{net['net_type']}'"
            for pin_ref in net.get("connected_pins", []):
                assert pin_ref["ref"] in comp_refs, \
                    f"net '{net['name']}' references unknown ref '{pin_ref['ref']}'"

        return True, ""
    except AssertionError as e:
        return False, str(e)
    except Exception as e:
        return False, str(e)


# ── record processor ──────────────────────────────────────────────────────────

def process_record(record_data: tuple) -> tuple[int, list[dict], bool]:
    """
    Process a single (index, record) tuple.
    Returns (index, samples, success).
    """
    idx, record = record_data

    if "netlist" not in record:
        return idx, [], False

    try:
        # Build ground truth once per record
        gt     = build_ground_truth(record)
        ok, err = validate_ground_truth(gt)
        if not ok:
            print(f"  ⚠️  [{idx}] Validation failed: {err}")
            return idx, [], False

        gt_json = json.dumps(gt, indent=2, ensure_ascii=False)

        samples: list[dict] = []
        samples += build_generate(record, gt_json)
        samples += build_partial_completion(record, gt, gt_json)
        samples += build_summarise(record, gt)
        samples += build_net_tracing(record, gt)
        samples += build_component_detail(record, gt)
        samples += build_design_qa(record, gt_json)

        return idx, samples, True

    except Exception as e:
        print(f"  ❌ [{idx}] Exception: {e}")
        return idx, [], False


# ── checkpoint manager ────────────────────────────────────────────────────────

class CheckpointManager:
    def __init__(self, output_dir: Path):
        self.output_dir            = output_dir
        self.checkpoint_file       = output_dir / "checkpoint.pkl"
        self.processed_records_file= output_dir / "processed_records.json"
        self.samples_file          = output_dir / "generated_samples.jsonl"

    def save_checkpoint(self, processed_indices: Set[int], all_samples: List[dict],
                        current_index: int, total_records: int):
        data = {
            "processed_indices": processed_indices,
            "current_index":     current_index,
            "total_records":     total_records,
            "samples_count":     len(all_samples),
            "timestamp":         datetime.now().isoformat(),
        }
        with open(self.checkpoint_file, "wb") as f:
            pickle.dump(data, f)
        with open(self.processed_records_file, "w", encoding="utf-8") as f:
            json.dump({
                "processed_indices": list(processed_indices),
                "last_index":        current_index,
                "total_processed":   len(processed_indices),
                "samples_generated": len(all_samples),
                "timestamp":         datetime.now().isoformat(),
            }, f, indent=2)
        # Append only the latest batch of samples
        if all_samples:
            with open(self.samples_file, "a", encoding="utf-8") as f:
                for sample in all_samples[-save_interval:]:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    def load_checkpoint(self) -> tuple[Set[int], List[dict], int]:
        if not self.checkpoint_file.exists():
            return set(), [], 0
        try:
            with open(self.checkpoint_file, "rb") as f:
                ckpt = pickle.load(f)
            samples = []
            if self.samples_file.exists():
                with open(self.samples_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            samples.append(json.loads(line))
            processed = set(ckpt.get("processed_indices", []))
            last_idx  = ckpt.get("current_index", 0)
            print(f"📌 Checkpoint: {len(processed)} records processed, "
                  f"{len(samples)} samples loaded")
            return processed, samples, last_idx
        except Exception as e:
            print(f"⚠️  Could not load checkpoint: {e}")
            return set(), [], 0


# ── record loader ─────────────────────────────────────────────────────────────

def load_records(input_path: str, output_dir: Path,
                 force_reload: bool = False
                 ) -> tuple[list[tuple], Set[int], list[dict], int]:
    """
    Load records and checkpoint.
    Returns (records, processed_indices, existing_samples, last_index).
    """
    ckpt_mgr = CheckpointManager(output_dir)
    processed_indices, existing_samples, last_index = set(), [], 0

    if not force_reload:
        processed_indices, existing_samples, last_index = ckpt_mgr.load_checkpoint()

    records: list[tuple] = []
    input_p = Path(input_path)

    if input_p.is_dir():
        print(f"📁 Scanning directory: {input_path}")
        # Look for JSON files in all subdirectories
        json_files = list(input_p.rglob("*.json"))
        print(f"   Found {len(json_files)} JSON files")

        for idx, json_file in enumerate(json_files):
            if idx in processed_indices and not force_reload:
                continue
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                # Handle different JSON structures
                if isinstance(data, dict):
                    # Check if it's a schematic record
                    if "netlist" in data or "schematic_json" in data:
                        # Add category from parent folder name
                        category = json_file.parent.name
                        if category and "category" not in data:
                            data["category"] = category
                        records.append((idx, data))
                elif isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and ("netlist" in item or "schematic_json" in item):
                            category = json_file.parent.name
                            if category and "category" not in item:
                                item["category"] = category
                            records.append((idx, item))
            except Exception as e:
                print(f"   ⚠️  Error loading {json_file.name}: {e}")
                
            if (idx + 1) % 500 == 0:
                print(f"   Scanned {idx + 1}/{len(json_files)} files "
                      f"({len(records)} valid so far)")

        print(f"✅ {len(records)} new records to process")

    else:
        print(f"📄 Loading: {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            first_char = f.read(1)
            f.seek(0)
            if first_char == "[":
                data = json.load(f)
                records = [
                    (i, item)
                    for i, item in enumerate(data)
                    if isinstance(item, dict)
                    and i not in processed_indices
                ]
            else:
                records = [
                    (i, json.loads(line))
                    for i, line in enumerate(f)
                    if line.strip()
                    and i not in processed_indices
                ]

    return records, processed_indices, existing_samples, last_index


# ── main ──────────────────────────────────────────────────────────────────────

# Need to make save_interval accessible in the checkpoint method
save_interval = 100

def main(
    input_path:    str,
    output_dir:    str,
    seed:          int  = 42,
    max_records:   int  = None,
    force_reload:  bool = False,
    save_interval_val: int = 100,
) -> None:
    """
    Load KiCad schematic records and generate a CircuitSpec instruction-tuning
    dataset split into train / val / test JSONL files.

    Args:
        input_path:    Path to a JSON/JSONL file or folder of JSON files.
        output_dir:    Directory where splits and checkpoints are written.
        seed:          Random seed for reproducibility.
        max_records:   Cap on number of new records to process (useful for testing).
        force_reload:  Ignore any existing checkpoint and reprocess everything.
        save_interval_val: Checkpoint every N successfully processed records.
    """
    global save_interval
    save_interval = save_interval_val
    
    random.seed(seed)
    output_p = Path(output_dir)
    output_p.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("KiCad → CircuitSpec Dataset Builder")
    print(f"{'='*60}")
    print(f"  Input  : {input_path}")
    print(f"  Output : {output_dir}")
    print(f"  Seed   : {seed}")
    if max_records:
        print(f"  Max records: {max_records}")
    if force_reload:
        print("  ⚠️  Force reload — ignoring checkpoint")
    print()

    # ── load ──────────────────────────────────────────────────────────────────
    records_data, processed_indices, existing_samples, _ = load_records(
        input_path, output_p, force_reload
    )

    if not records_data and not existing_samples:
        print("❌ No records found. Exiting.")
        return

    if max_records and len(records_data) > max_records:
        print(f"🔒 Capping at {max_records} new records")
        records_data = records_data[:max_records]

    # ── process ───────────────────────────────────────────────────────────────
    print(f"🔨 Processing {len(records_data)} new records …")

    all_samples       = list(existing_samples)
    successful_indices= set(processed_indices)
    failed_count      = 0
    ckpt_mgr          = CheckpointManager(output_p)
    start_time        = datetime.now()

    for batch_idx, record_data in enumerate(records_data):
        idx, samples, success = process_record(record_data)

        if success:
            all_samples.extend(samples)
            successful_indices.add(idx)
        else:
            failed_count += 1

        # ── checkpoint every save_interval successful records ─────────────────
        newly_processed = len(successful_indices) - len(processed_indices)
        if newly_processed > 0 and newly_processed % save_interval == 0:
            ckpt_mgr.save_checkpoint(
                successful_indices, all_samples, idx, len(records_data)
            )
            elapsed = (datetime.now() - start_time).total_seconds()
            rate    = newly_processed / elapsed if elapsed > 0 else 0
            print(f"  💾 Checkpoint at {newly_processed} new records | "
                  f"{len(all_samples)} total samples | {rate:.1f} rec/s")

        # ── progress every 100 records ──────────────────────────────────────
        if (batch_idx + 1) % 100 == 0:
            print(f"  📊 {batch_idx + 1}/{len(records_data)} processed | "
                  f"{len(all_samples)} samples | {failed_count} failed")

    # ── final checkpoint ──────────────────────────────────────────────────────
    ckpt_mgr.save_checkpoint(
        successful_indices, all_samples, len(records_data), len(records_data)
    )

    elapsed_total = (datetime.now() - start_time).total_seconds()
    new_count     = len(successful_indices) - len(processed_indices)
    print(f"\n✅ Done: {new_count} new records processed, "
          f"{failed_count} failed, {elapsed_total:.1f}s total")
    print(f"   Total samples: {len(all_samples)}")

    if not all_samples:
        print("❌ No samples generated. Exiting.")
        return

    # ── shuffle & split 80 / 10 / 10 ─────────────────────────────────────────
    random.shuffle(all_samples)
    n         = len(all_samples)
    train_end = int(n * 0.80)
    val_end   = int(n * 0.90)

    splits = {
        "train": all_samples[:train_end],
        "val":   all_samples[train_end:val_end],
        "test":  all_samples[val_end:],
    }

    # ── write splits ──────────────────────────────────────────────────────────
    print(f"\n💾 Writing splits to {output_dir}/")
    for split_name, data in splits.items():
        out_file = output_p / f"{split_name}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for sample in data:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"   {split_name:5s}: {len(data):>6,} samples → {out_file.name}")

    # ── backup: all samples as a single JSON ──────────────────────────────────
    backup_file = output_p / "all_samples.json"
    with open(backup_file, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, ensure_ascii=False)
    print(f"   backup: {n:,} samples → {backup_file.name}")

    # ── task distribution stats ───────────────────────────────────────────────
    task_counts: dict[str, int] = {}
    for s in all_samples:
        task = s.get("task", "unknown")
        task_counts[task] = task_counts.get(task, 0) + 1

    print(f"\n{'='*60}")
    print("TASK DISTRIBUTION")
    print(f"{'='*60}")
    for task, count in sorted(task_counts.items(), key=lambda x: -x[1]):
        bar = "█" * int(count / n * 40) if n > 0 else ""
        print(f"  {task:<22} {count:>6,}  ({count/n*100:4.1f}%)  {bar}")

    # ── summary JSON ──────────────────────────────────────────────────────────
    summary = {
        "input_path":              str(Path(input_path).absolute()),
        "total_records_processed": len(successful_indices),
        "new_records_this_run":    new_count,
        "failed_records":          failed_count,
        "total_samples":           n,
        "task_distribution":       task_counts,
        "split_sizes":             {k: len(v) for k, v in splits.items()},
        "seed":                    seed,
        "completed_at":            datetime.now().isoformat(),
        "elapsed_seconds":         round(elapsed_total, 2),
        "resumed_from_checkpoint": not force_reload and bool(processed_indices),
        "checkpoint_records_at_start": len(processed_indices),
    }
    summary_file = output_p / "dataset_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n📝 Summary → {summary_file.name}")

    # ── clean up checkpoint after successful completion ────────────────────────
    if ckpt_mgr.checkpoint_file.exists():
        ckpt_mgr.checkpoint_file.unlink()
        print("🧹 Checkpoint removed (run complete)")

    print(f"\n{'='*60}")
    print(f"  Dataset ready in: {output_dir}")
    print(f"{'='*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    input_path    = r"E:\HuggingFace_Schematics"
    output_dir    = r"output/dataset"
    max_records   = None  # Changed from 10 to None to process ALL files
    force_reload  = False
    save_interval_val = 100

    if len(sys.argv) > 1:
        input_path = sys.argv[1]
    if len(sys.argv) > 2:
        output_dir = sys.argv[2]

    for i, arg in enumerate(sys.argv):
        if arg == "--max-records" and i + 1 < len(sys.argv):
            try:
                max_records = int(sys.argv[i + 1])
            except ValueError:
                print(f"⚠️  Invalid --max-records value: {sys.argv[i + 1]}")
        if arg == "--force-reload":
            force_reload = True
        if arg == "--save-interval" and i + 1 < len(sys.argv):
            try:
                save_interval_val = int(sys.argv[i + 1])
            except ValueError:
                pass

    main(
        input_path    = input_path,
        output_dir    = output_dir,
        max_records   = max_records,
        force_reload  = force_reload,
        save_interval_val = save_interval_val,
    )