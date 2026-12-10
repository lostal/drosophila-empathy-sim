#!/usr/bin/env python3
"""Extract the grooming/escape subcircuit from the Shiu et al. (2024) 630 model.

This is the second ``fly-circuit/v1`` export next to the feeding circuit
(``neural/extract_circuit.py``).  It reuses the same loader, LIF constants and
binary layout, and adds a second readout pair:

    SAD093  -> aDN1 (right, left) + aDN2 (right)   grooming
    LC4+LPLC2 -> GF (DNp01 right, left)            escape

Extraction rule
---------------
    F2   = neurons reachable from the 269 seeds in <= 2 forward hops
    B2   = neurons that reach one of the 5 readouts in <= 2 backward hops
    core = F2 intersect B2

Measured on 2023_03_23_connectivity_630_final.parquet: F1 9,711 / F2 96,479,
B1 1,293 / B2 58,194, core 54,424 neurons and 6.28 M induced synapses.

That is far above the 6,000-neuron / 500,000-synapse budget, so the core is
pruned by two-hop path flow, a weight x degree criterion:

    in_flow(v)  = sum |w(u -> v)| over u in F1 (seed 2-hop ball)
    out_flow(v) = sum |w(v -> r)| over r in B1 (readout 2-hop ball)
    score(v)    = sqrt(in_flow * out_flow)

Neurons on an actual seed -> readout path of <= 2 hops (the mandatory path
core, F1 intersect B1, plus the seeds and readouts) are always kept; the rest
are ranked by score, ties broken by flywire id, and the top ones fill the
target.  This guarantees the paths and keeps the strongest two-hop throughput.

Selection on this machine: mandatory 618, +882 ranked = 1,500 neurons and
142,192 synapses.  The 1,500-neuron circuit reproduces the full-network
stimulation test: SAD093 100 Hz -> aDN1_R/aDN2_R 37/37 Hz (full network
36/37); LC4+LPLC2 100 Hz -> GF 240/191 Hz (full network 236/193).

Populations (order fixed by GroomEscapeCircuit.cs)
--------------------------------------------------
    0 sad093, 1 adn1, 2 adn2, 3 lc4_lplc2, 4 gf, 5 other

Neurons are sorted by (population, flywire id) and synapses by (pre, post), so
the file is byte-reproducible.

Usage
-----
    py -3 neural/extract_groom_escape.py \
        --data-dir C:\\...\\Drosophila_brain_model \
        --out-dir Empathy_Sim/Assets/Experiment/Resources/Neural \
        --stimulation-json neural/data/dn_stimulation.json
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_circuit as ec  # noqa: E402
import validate_groom_escape as vg  # noqa: E402

DEFAULT_MODEL_DIR = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\shiu\Drosophila_brain_model"
)
DEFAULT_STIMULATION_JSON = Path(__file__).resolve().parent / "data" / "dn_stimulation.json"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "Empathy_Sim" / "Assets" / \
    "Experiment" / "Resources" / "Neural"
DEFAULT_VALIDATION_JSON = Path(__file__).resolve().parent / "data" / "groom_escape_validation.json"

CIRCUIT_NAME = "circuit_groom_escape_v1"
MANIFEST_NAME = "circuit_groom_escape_v1_manifest.json"

SAD093 = 720575940630907434
ADN1 = (720575940616185531, 720575940624319124)
ADN2 = (720575940629806974,)
GF = (720575940632499757, 720575940622838154)
VIS_CONDITION = "escape_lc4lplc2_100"

TARGET_NEURONS = 1500
MAX_NEURONS = 6000
MAX_SYNAPSES = 500_000
SEED = 20261210

HEADER = struct.Struct("<4sIIIII")


# --------------------------------------------------------------------------
# seeds
# --------------------------------------------------------------------------
def load_vis_ids(path: Path) -> list[int]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    try:
        entry = next(c for c in doc["conditions"] if c["id"] == VIS_CONDITION)
    except StopIteration:
        raise SystemExit(f"{path} has no condition {VIS_CONDITION!r}")
    roots = [int(x) for x in entry["drive"]["root_ids"]]
    if entry["drive"]["n_neurons"] != len(roots):
        raise SystemExit("lc4_lplc2 drive count does not match its root id list")
    return roots


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------
def select(ids: np.ndarray, pre: np.ndarray, post: np.ndarray,
           weight: np.ndarray, seed_idx: np.ndarray, target_idx: np.ndarray,
           target_neurons: int) -> tuple[np.ndarray, dict]:
    n = ids.size
    fwd_order, fwd_off = ec.build_adjacency(pre, n)
    bwd_order, bwd_off = ec.build_adjacency(post, n)

    f1 = np.union1d(seed_idx, ec.neighbours(seed_idx, fwd_order, fwd_off, post))
    f2 = np.union1d(f1, ec.neighbours(f1, fwd_order, fwd_off, post))
    b1 = np.union1d(target_idx, ec.neighbours(target_idx, bwd_order, bwd_off, pre))
    b2 = np.union1d(b1, ec.neighbours(b1, bwd_order, bwd_off, pre))
    core_all = np.intersect1d(f2, b2)

    # Every neuron on a seed -> readout path of <= 2 hops is mandatory.
    mandatory = np.union1d(np.union1d(seed_idx, target_idx), np.intersect1d(f1, b1))
    if not np.isin(mandatory, core_all).all():
        raise SystemExit("mandatory path core is not inside F2 & B2; stop.")

    # Two-hop path flow over the induced core, |w| so inhibition counts too.
    core_mask = np.zeros(n, dtype=bool)
    core_mask[core_all] = True
    abs_w = np.abs(weight).astype(np.float64)
    in_flow = np.zeros(n, dtype=np.float64)
    out_flow = np.zeros(n, dtype=np.float64)
    m = np.isin(pre, f1) & core_mask[post]
    np.add.at(in_flow, post[m], abs_w[m])
    m = core_mask[pre] & np.isin(post, b1)
    np.add.at(out_flow, pre[m], abs_w[m])
    score = np.sqrt(in_flow * out_flow)

    mand_set = set(int(x) for x in mandatory)
    tail = np.array([int(x) for x in core_all if int(x) not in mand_set], dtype=np.int64)
    if tail.size:
        order = np.lexsort((ids[tail], -score[tail]))
        tail = tail[order]

    budget = min(target_neurons, MAX_NEURONS)
    keep = max(0, budget - mandatory.size)
    chosen = np.union1d(mandatory, tail[:keep])
    if chosen.size > MAX_NEURONS:
        raise SystemExit(f"selection {chosen.size:,} exceeds {MAX_NEURONS:,}; stop.")

    stats = {
        "forward1": int(f1.size),
        "forward2": int(f2.size),
        "backward1": int(b1.size),
        "backward2": int(b2.size),
        "candidates": int(core_all.size),
        "mandatory_path_core": int(mandatory.size),
        "ranked_tail": int(tail.size),
        "selected": int(chosen.size),
        "target_neurons": int(budget),
        "score": "sqrt(in_flow_from_seed_ball * out_flow_to_readout_ball)",
    }
    return chosen, stats


def assign_populations(ids: np.ndarray, chosen: np.ndarray,
                       seed_groups: dict) -> np.ndarray:
    id2i = {int(v): i for i, v in enumerate(ids)}
    position = np.full(ids.size, -1, dtype=np.int64)
    position[chosen] = np.arange(chosen.size)
    population = np.full(chosen.size, vg.POP_OTHER, dtype=np.uint16)
    cores = {
        vg.POP_SAD093: seed_groups["sad093"],
        vg.POP_ADN1: seed_groups["adn1"],
        vg.POP_ADN2: seed_groups["adn2"],
        vg.POP_LC4: seed_groups["lc4_lplc2"],
        vg.POP_GF: seed_groups["gf"],
    }
    expected_counts = {vg.POP_SAD093: 1, vg.POP_ADN1: 2, vg.POP_ADN2: 1,
                       vg.POP_LC4: 268, vg.POP_GF: 2}
    for index, roots in cores.items():
        positions = np.array([position[id2i[int(r)]] for r in roots], dtype=np.int64)
        if not np.all(positions >= 0):
            raise SystemExit(f"seed population {vg.POPULATION_NAMES[index]} was pruned; stop.")
        if not np.all(population[positions] == vg.POP_OTHER):
            raise SystemExit(f"seed population {vg.POPULATION_NAMES[index]} overlaps another")
        population[positions] = index
    for index, count in expected_counts.items():
        actual = int((population == index).sum())
        if actual != count:
            raise SystemExit(
                f"population {vg.POPULATION_NAMES[index]} has {actual} neurons, expected {count}")
    return population


# --------------------------------------------------------------------------
# binary + manifest
# --------------------------------------------------------------------------
def write_circuit(path: Path, flywire_ids: np.ndarray, population: np.ndarray,
                  pre: np.ndarray, post: np.ndarray, weight: np.ndarray) -> int:
    header = HEADER.pack(ec.MAGIC, ec.FORMAT_VERSION, flywire_ids.size, pre.size,
                         len(vg.POPULATION_NAMES), 0)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(flywire_ids, dtype="<u8").tobytes())
        fh.write(np.ascontiguousarray(population, dtype="<u2").tobytes())
        fh.write(np.ascontiguousarray(pre, dtype="<u4").tobytes())
        fh.write(np.ascontiguousarray(post, dtype="<u4").tobytes())
        fh.write(np.ascontiguousarray(weight, dtype="<f4").tobytes())
    return path.stat().st_size


def manifest_summary(doc: dict) -> dict:
    by_id = {entry["id"]: entry for entry in doc["conditions"]}

    def max_rate(cid: str, prefix: str) -> float:
        return max(row["rate_hz"] for row in by_id[cid]["neurons"]
                   if row["name"].startswith(prefix))

    def readout_spikes(cid: str) -> int:
        return sum(row["spikes"] for row in by_id[cid]["neurons"])

    return {
        "duration_s": vg.DURATION_S,
        "dt_ms": vg.DT_MS,
        "drive_hz": 100.0,
        "seed": vg.SEED,
        "rest_readout_spikes": readout_spikes("rest"),
        "adn1_max_hz": round(max_rate("sad093_100", "aDN1"), 3),
        "adn2_max_hz": round(max_rate("sad093_100", "aDN2"), 3),
        "gf_mean_hz": by_id["lc4_lplc2_100"]["populations"]["gf"]["mean_hz"],
        "sham_n268_readout_spikes": readout_spikes("sham_n268_100"),
        "sham_n1_readout_spikes": readout_spikes("sham_n1_100"),
        "verdict": doc["verdict"]["overall"],
    }


def write_manifest(path: Path, stats: dict, circuit: dict, doc: dict | None) -> None:
    counts = np.bincount(circuit["population"], minlength=len(vg.POPULATION_NAMES))
    roles = {
        "sad093": "SAD093 antennal grooming sensory neuron",
        "adn1": "aDN1 right + left, grooming descending neurons",
        "adn2": "aDN2 right, grooming descending neuron",
        "lc4_lplc2": "LC4 + LPLC2 visual looming neurons, escape drive",
        "gf": "giant fibre DNp01 right + left, escape readout",
        "other": "remaining two-hop core",
    }
    manifest = {
        "schema": ec.SCHEMA,
        "source": ec.SOURCE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extraction": {
            "seeds": ["sad093", "adn1", "adn2", "lc4_lplc2", "gf"],
            "rule": "forward2_intersect_backward2",
            "hops": 2,
            "pruning": {
                "method": "two_hop_path_flow",
                "score": stats["score"],
                "candidates": stats["candidates"],
                "mandatory_path_core": stats["mandatory_path_core"],
                "selected": stats["selected"],
                "target_neurons": stats["target_neurons"],
                "max_neurons": MAX_NEURONS,
                "max_synapses": MAX_SYNAPSES,
            },
            "forward1": stats["forward1"],
            "forward2": stats["forward2"],
            "backward1": stats["backward1"],
            "backward2": stats["backward2"],
        },
        "neuron_count": int(circuit["flywire_ids"].size),
        "synapse_count": int(circuit["pre"].size),
        "populations": [
            {"index": i, "name": name, "count": int(counts[i]), "role": roles[name]}
            for i, name in enumerate(vg.POPULATION_NAMES)
        ],
        "seed": int(vg.SEED),
        "drive": {"population": "sad093", "rateHz": 100.0},
        "readouts": {
            "grooming": {"population": "adn1+adn2", "normalizeHz": 60.0},
            "escape": {"population": "gf", "normalizeHz": 150.0},
        },
        "validation": manifest_summary(doc) if doc is not None else {
            "duration_s": vg.DURATION_S, "dt_ms": vg.DT_MS, "drive_hz": 100.0,
            "seed": vg.SEED, "verdict": "NOT-VALIDATED",
        },
        "note": (
            "Second fly-circuit/v1 export. Feeding (sugar_grn -> MN9) stays in "
            "circuit_v1; this file carries SAD093 -> aDN1/aDN2 and LC4+LPLC2 -> GF. "
            "Every neuron is inside the 2-hop neighbourhood of a readout by "
            "construction, so the count-matched 268-neuron sham is not a null "
            "condition in this reduced circuit; the no-drive and cross-pathway "
            "controls are. Reproduce the validation block with "
            "neural/validate_groom_escape.py."
        ),
    }
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def extract(data_dir: Path, stimulation_json: Path, out_dir: Path,
            target_neurons: int = TARGET_NEURONS, validate: bool = True) -> dict:
    t0 = time.time()
    ids = ec.load_neuron_ids(data_dir)
    n = ids.size
    pre, post, exc, con = ec.load_edges(data_dir)
    weight_all = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    print(f"edges: {pre.size:,}   neurons: {n:,}   load {time.time() - t0:.1f}s")

    id2i = {int(v): i for i, v in enumerate(ids)}
    vis_roots = load_vis_ids(stimulation_json)
    groups = {
        "sad093": (SAD093,),
        "adn1": ADN1,
        "adn2": ADN2,
        "lc4_lplc2": tuple(vis_roots),
        "gf": GF,
    }
    missing = [root for roots in groups.values() for root in roots if int(root) not in id2i]
    if missing:
        raise SystemExit(f"ids missing from the 630 model: {missing}; stop.")

    seed_groups = {name: np.array([id2i[int(r)] for r in roots], dtype=np.int64)
                   for name, roots in groups.items()}
    seed_idx = np.union1d(seed_groups["sad093"],
                          np.union1d(seed_groups["lc4_lplc2"], np.empty(0, np.int64)))
    target_idx = np.array([id2i[int(r)] for r in ADN1 + ADN2 + GF], dtype=np.int64)
    print(f"seeds: SAD093 1 + LC4/LPLC2 {len(vis_roots)} = {seed_idx.size}; "
          f"readouts {target_idx.size}")

    chosen, stats = select(ids, pre, post, weight_all, seed_idx, target_idx, target_neurons)
    print(f"core: F2 {stats['forward2']:,} / B2 {stats['backward2']:,} -> "
          f"{stats['candidates']:,}; mandatory {stats['mandatory_path_core']:,}; "
          f"selected {stats['selected']:,}")

    chosen_mask = np.zeros(n, dtype=bool)
    chosen_mask[chosen] = True
    keep = chosen_mask[pre] & chosen_mask[post]
    selected_pre = pre[keep]
    selected_post = post[keep]
    selected_w = weight_all[keep]
    nonzero = selected_w != 0
    if not nonzero.all():
        selected_pre = selected_pre[nonzero]
        selected_post = selected_post[nonzero]
        selected_w = selected_w[nonzero]
    print(f"synapses: {selected_w.size:,} (dropped {int((~nonzero).sum()):,} zero-weight)")
    if selected_w.size > MAX_SYNAPSES:
        raise SystemExit(f"{selected_w.size:,} synapses exceed {MAX_SYNAPSES:,}; stop.")

    population = assign_populations(ids, chosen, groups)

    # local ids, then group populations and ids, then sort synapses
    local = np.full(n, -1, dtype=np.int64)
    local[chosen] = np.arange(chosen.size)
    core_pre = local[selected_pre]
    core_post = local[selected_post]

    order = np.lexsort((ids[chosen], population))
    remap = np.empty(chosen.size, dtype=np.int64)
    remap[order] = np.arange(chosen.size)
    chosen = chosen[order]
    population = population[order]
    core_pre = remap[core_pre]
    core_post = remap[core_post]
    syn = np.lexsort((core_post, core_pre))
    core_pre = core_pre[syn].astype(np.uint32)
    core_post = core_post[syn].astype(np.uint32)
    selected_w = selected_w[syn].astype(np.float32)

    counts = np.bincount(population, minlength=len(vg.POPULATION_NAMES))
    print("populations: " + ", ".join(
        f"{name}={int(c)}" for name, c in zip(vg.POPULATION_NAMES, counts)))

    out_dir.mkdir(parents=True, exist_ok=True)
    binary_path = out_dir / f"{CIRCUIT_NAME}.bytes"
    size = write_circuit(binary_path, ids[chosen], population, core_pre, core_post, selected_w)
    expected = HEADER.size + 8 * chosen.size + 2 * chosen.size + 12 * core_pre.size
    if size != expected:
        raise SystemExit(f"binary size {size:,} != expected {expected:,}")
    print(f"wrote {binary_path} ({size:,} bytes)")

    circuit = {
        "flywire_ids": ids[chosen],
        "population": population,
        "pre": core_pre,
        "post": core_post,
        "weight": selected_w,
    }
    return {
        "circuit": circuit,
        "stats": stats,
        "binary_path": binary_path,
        "size": size,
        "groups": groups,
        "validate": validate,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--stimulation-json", default=str(DEFAULT_STIMULATION_JSON))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--target-neurons", type=int, default=TARGET_NEURONS)
    parser.add_argument("--validation-json", default=str(DEFAULT_VALIDATION_JSON))
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    result = extract(Path(args.data_dir), Path(args.stimulation_json),
                     Path(args.out_dir), args.target_neurons, not args.no_validate)

    doc = None
    if not args.no_validate:
        doc = vg.run(result["binary_path"], None, vg.SEED)
        vg.print_report(doc)

    manifest_path = Path(args.out_dir) / MANIFEST_NAME
    write_manifest(manifest_path, result["stats"], result["circuit"], doc)
    print(f"wrote {manifest_path}")

    if doc is not None:
        doc["manifest"] = str(manifest_path)
        out = Path(args.validation_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}")

    if doc is not None and doc["verdict"]["pathways"] != "PASS":
        print("WARNING: pathway validation failed; the export is on disk.")
        return 1
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
