#!/usr/bin/env python3
"""Extract the taste (sugar/bitter/water/salt) -> MN9 subcircuit.

This is a candidate successor to ``circuit_v1.bytes`` (sugar only,
``neural/extract_circuit.py``).  It reuses the same loader, LIF constants
and ``fly-circuit/v1`` binary layout, but the four Shiu labellar GRN
populations are seeds, so the bitter/salt rejection of feeding can be
neuronal instead of scripted:

    sugar_grn  (21)  --\
    bitter_grn (21)  ---+-->  ... SEZ ...  -->  MN9
    water_grn  (18)  --/      (sez pop.)
    salt_grn   (18)  (Ir94e)

Extraction rule
---------------
    F2   = neurons reachable from the 78 taste GRNs in <= 2 forward hops
    B2   = neurons that reach MN9 in <= 2 backward hops
    core = F2 intersect B2, plus every seed forced back in

Measured on 2023_03_23_connectivity_630_final.parquet: F1 723 / F2 16,396,
B1 230 / B2 8,204, measured core 4,527 neurons and 470,023 induced
synapses.  17 of the 78 seeds lie outside the measured core (1 sugar,
4 water, 12 salt; all 21 bitter are inside); forcing them back -- as
``extract_circuit.py`` does for the one out-of-core sugar GRN, so the
drive protocol can address every official GRN -- gives 4,544 neurons
and 471,054 synapses, inside the 8,000 / 700,000 budget.  No pruning is
needed on this data; the two-hop path-flow pruning branch (same score
as ``extract_groom_escape.py``) only runs if ``--target-neurons`` forces
the core below the measured size.

Populations (index order is part of the export contract)
---------------------------------------------------------
    0 sugar_grn, 1 bitter_grn, 2 water_grn, 3 salt_grn,
    4 mn9, 5 sez, 6 other

Neurons are sorted by (population, flywire id) and synapses by
(pre, post), so the file is byte-reproducible.

Weight convention: ``weight_mV = Connectivity * Excitatory * w_syn``
with ``w_syn = 0.275 mV``, exactly as in ``extract_circuit.py``.

This script is Python-only: it writes the binary + manifest under
``Empathy_Sim/Assets/Experiment/Resources/Neural/`` and runs
``neural/validate_taste_circuit.py`` on the file it just wrote.  It
does not touch Unity, C# or any other circuit.

Usage
-----
    py -3 neural/extract_taste_circuit.py
    py -3 neural/extract_taste_circuit.py --no-validate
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
import extract_circuit as ec  # noqa: E402  (loader, constants, adjacency)
import stimulate_taste_test as st  # noqa: E402  (official Shiu GRN lists)

DEFAULT_MODEL_DIR = st.DEFAULT_MODEL_DIR
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "Empathy_Sim" / "Assets" / \
    "Experiment" / "Resources" / "Neural"
DEFAULT_VALIDATION_JSON = Path(__file__).resolve().parent / "data" / \
    "taste_circuit_validation.json"

CIRCUIT_NAME = "circuit_taste_v1"
MANIFEST_NAME = "circuit_taste_v1_manifest.json"

MAX_NEURONS = 8_000
MAX_SYNAPSES = 700_000
SEED = st.SEED  # 20261210, the fixed seed shared with the taste test

HEADER = struct.Struct("<4sIIIII")

# Population index order: part of the binary + manifest contract.
POPULATION_NAMES = ("sugar_grn", "bitter_grn", "water_grn", "salt_grn",
                    "mn9", "sez", "other")
POP_SUGAR_GRN, POP_BITTER_GRN, POP_WATER_GRN, POP_SALT_GRN, \
    POP_MN9, POP_SEZ, POP_OTHER = range(7)

# Seed populations, in population-index order.  Lists are the official
# Shiu et al. labellar lists from figures.ipynb (see stimulate_taste_test).
SEED_GROUPS = {
    "sugar_grn": tuple(ec.SUGAR_GRNS),      # 21
    "bitter_grn": tuple(st.BITTER_SHIU),    # 21
    "water_grn": tuple(st.WATER_SHIU),      # 18
    "salt_grn": tuple(st.IR94E_SHIU),       # 18 (Ir94e)
}
MN9_ID = ec.MN9_ID

POP_ROLES = {
    "sugar_grn": "labellar sugar GRNs (Shiu list, 21), Poisson driven",
    "bitter_grn": "labellar bitter GRNs (Shiu list, 21), Poisson driven",
    "water_grn": "labellar water GRNs (Shiu list, 18), Poisson driven",
    "salt_grn": "labellar Ir94e (salt) GRNs (Shiu list, 18), Poisson driven",
    "mn9": "proboscis motor neuron MN9, feeding readout",
    "sez": "neurons present in sez_neurons.pickle (SEZ cell types)",
    "other": "remaining F2 intersect B2 core",
}


# --------------------------------------------------------------------------
# selection: F2 intersect B2 (+ forced seeds), flow pruning only if forced
# --------------------------------------------------------------------------
def _ball(seeds: np.ndarray, order: np.ndarray, offsets: np.ndarray,
          targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(1-hop ball, 2-hop ball) around ``seeds`` along ``targets``."""
    one = np.union1d(seeds, ec.neighbours(seeds, order, offsets, targets))
    two = np.union1d(one, ec.neighbours(one, order, offsets, targets))
    return one, two


def select_core(ids: np.ndarray, pre: np.ndarray, post: np.ndarray,
                weight: np.ndarray, seed_idx: np.ndarray, mn9_idx: int,
                target_neurons: int) -> tuple[np.ndarray, dict]:
    n = ids.size
    fwd_order, fwd_off = ec.build_adjacency(pre, n)
    bwd_order, bwd_off = ec.build_adjacency(post, n)
    f1, f2 = _ball(seed_idx, fwd_order, fwd_off, post)
    b1, b2 = _ball(np.array([mn9_idx], dtype=np.int64), bwd_order, bwd_off, pre)

    measured = np.intersect1d(f2, b2)
    added = np.setdiff1d(seed_idx, measured)
    core = np.union1d(measured, seed_idx)  # every seed stays addressable

    # Neurons on an actual seed -> MN9 path of <= 2 hops (always kept if pruning).
    mandatory = np.union1d(np.union1d(seed_idx, np.array([mn9_idx], dtype=np.int64)),
                           np.intersect1d(f1, b1))
    stats = {
        "forward1": int(f1.size),
        "forward2": int(f2.size),
        "backward1": int(b1.size),
        "backward2": int(b2.size),
        "measured_core": int(measured.size),
        "added_seed_root_ids": [int(ids[i]) for i in added],
        "core_with_seeds": int(core.size),
        "mandatory_path_core": int(mandatory.size),
        "pruning_applied": False,
        "pruning_method": "none: measured core is under both caps",
        "pruning_score": "sqrt(in_flow_from_seed_ball * out_flow_to_mn9_ball)",
        "target_neurons": int(target_neurons),
    }
    if core.size <= target_neurons:
        return core, stats

    # Flow pruning (not exercised on this data): keep the mandatory path
    # core, then rank the tail by two-hop path flow, ties broken by id.
    if target_neurons < mandatory.size:
        raise SystemExit(
            f"target {target_neurons:,} < mandatory path core {mandatory.size:,}; stop.")
    stats["pruning_applied"] = True
    stats["pruning_method"] = "two_hop_path_flow"
    core_mask = np.zeros(n, dtype=bool)
    core_mask[core] = True
    abs_w = np.abs(weight).astype(np.float64)
    in_flow = np.zeros(n, dtype=np.float64)
    out_flow = np.zeros(n, dtype=np.float64)
    m = np.isin(pre, f1) & core_mask[post]
    np.add.at(in_flow, post[m], abs_w[m])
    m = core_mask[pre] & np.isin(post, b1)
    np.add.at(out_flow, pre[m], abs_w[m])
    score = np.sqrt(in_flow * out_flow)

    mand_set = set(int(x) for x in mandatory)
    tail = np.array([int(x) for x in core if int(x) not in mand_set], dtype=np.int64)
    order = np.lexsort((ids[tail], -score[tail]))
    tail = tail[order]
    chosen = np.union1d(mandatory, tail[:target_neurons - mandatory.size])
    stats["selected"] = int(chosen.size)
    return chosen, stats


def assign_populations(ids: np.ndarray, chosen: np.ndarray,
                       seed_groups_idx: dict, mn9_idx: int, sez_idx: np.ndarray) -> np.ndarray:
    """Population per chosen neuron; taste seeds and MN9 override sez."""
    population = np.full(chosen.size, POP_OTHER, dtype=np.uint16)
    position = np.full(ids.size, -1, dtype=np.int64)
    position[chosen] = np.arange(chosen.size)

    # sez first, so seed/MN9 membership wins over a sez listing (as in
    # extract_circuit.py); a sez neuron not chosen is simply absent.
    in_chosen = sez_idx[position[sez_idx] >= 0] if sez_idx.size else sez_idx
    if in_chosen.size:
        population[position[in_chosen]] = POP_SEZ

    group_pop = {"sugar_grn": POP_SUGAR_GRN, "bitter_grn": POP_BITTER_GRN,
                 "water_grn": POP_WATER_GRN, "salt_grn": POP_SALT_GRN}
    for name, indices in seed_groups_idx.items():
        pos = position[indices]
        if not np.all(pos >= 0):
            raise SystemExit(f"seed population {name} was pruned; stop.")
        population[pos] = group_pop[name]
    population[position[mn9_idx]] = POP_MN9

    expected = {"sugar_grn": 21, "bitter_grn": 21, "water_grn": 18,
                "salt_grn": 18, "mn9": 1}
    pops = {"sugar_grn": POP_SUGAR_GRN, "bitter_grn": POP_BITTER_GRN,
            "water_grn": POP_WATER_GRN, "salt_grn": POP_SALT_GRN, "mn9": POP_MN9}
    for name, pop in pops.items():
        actual = int((population == pop).sum())
        if actual != expected[name]:
            raise SystemExit(f"population {name} has {actual} neurons, expected {expected[name]}")
    return population


# --------------------------------------------------------------------------
# binary + manifest (same fly-circuit/v1 layout as extract_circuit.py)
# --------------------------------------------------------------------------
def write_circuit(path: Path, flywire_ids: np.ndarray, population: np.ndarray,
                  pre: np.ndarray, post: np.ndarray, weight: np.ndarray) -> int:
    header = HEADER.pack(ec.MAGIC, ec.FORMAT_VERSION, flywire_ids.size, pre.size,
                         len(POPULATION_NAMES), 0)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(flywire_ids, dtype="<u8").tobytes())
        fh.write(np.ascontiguousarray(population, dtype="<u2").tobytes())
        fh.write(np.ascontiguousarray(pre, dtype="<u4").tobytes())
        fh.write(np.ascontiguousarray(post, dtype="<u4").tobytes())
        fh.write(np.ascontiguousarray(weight, dtype="<f4").tobytes())
    return path.stat().st_size


def validation_summary(doc: dict | None) -> dict:
    if doc is None:
        return {"duration_s": 1.0, "dt_ms": 0.1, "seed": SEED,
                "verdict": "NOT-VALIDATED"}
    conditions = {}
    for entry in doc["conditions"]:
        conditions[entry["id"]] = {
            "drive_n": entry["drive"]["n_neurons"],
            "drive_hz": entry["drive"]["rate_hz"],
            "mn9_spikes": entry["mn9"]["spikes"],
            "mn9_hz": entry["mn9"]["rate_hz"],
            "mn9_latency_ms": entry["mn9"]["latency_ms"],
        }
    return {
        "duration_s": doc["parameters"]["duration_s"],
        "dt_ms": doc["parameters"]["dt_ms"],
        "seed": doc["parameters"]["seed"],
        "conditions": conditions,
        "checks": {c["name"]: c["code"] for c in doc["checks"]},
        "verdict": doc["verdict"]["overall"],
        "reason": doc["verdict"]["reason"],
    }


def write_manifest(path: Path, stats: dict, circuit: dict, doc: dict | None) -> None:
    counts = np.bincount(circuit["population"], minlength=len(POPULATION_NAMES))
    manifest = {
        "schema": ec.SCHEMA,
        "source": ec.SOURCE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extraction": {
            "seeds": ["sugar_grn", "bitter_grn", "water_grn", "salt_grn", "mn9"],
            "rule": "forward2_intersect_backward2",
            "hops": 2,
            "forward1": stats["forward1"],
            "forward2": stats["forward2"],
            "backward1": stats["backward1"],
            "backward2": stats["backward2"],
            "measured_core": stats["measured_core"],
            "added_seeds": {
                "count": len(stats["added_seed_root_ids"]),
                "root_ids": stats["added_seed_root_ids"],
                "note": "every official GRN is forced into the circuit even "
                        "when it lies outside F2 intersect B2, so all 78 "
                        "receive the Poisson drive (as for the single "
                        "out-of-core sugar GRN in circuit_v1)",
            },
            "core_with_seeds": stats["core_with_seeds"],
            "pruning": {
                "applied": bool(stats["pruning_applied"]),
                "method": stats["pruning_method"],
                "score": stats["pruning_score"],
                "mandatory_path_core": stats["mandatory_path_core"],
                "target_neurons": stats["target_neurons"],
                "max_neurons": MAX_NEURONS,
                "max_synapses": MAX_SYNAPSES,
            },
        },
        "neuron_count": int(circuit["flywire_ids"].size),
        "synapse_count": int(circuit["pre"].size),
        "populations": [
            {"index": i, "name": name, "count": int(counts[i]), "role": POP_ROLES[name]}
            for i, name in enumerate(POPULATION_NAMES)
        ],
        "seed": int(SEED),
        "validation": validation_summary(doc),
        "note": (
            "Sugar/bitter/water/salt (Ir94e) -> MN9 candidate successor to "
            "circuit_v1 (sugar only), same fly-circuit/v1 format with 7 "
            "populations. circuit_v1 is untouched by this export. Reproduce "
            "the validation block with neural/validate_taste_circuit.py "
            "(1 s, dt 0.1 ms, fixed seed). Nothing is wired into Unity by "
            "this script."
        ),
    }
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------
def extract(data_dir: Path, out_dir: Path, target_neurons: int = MAX_NEURONS) -> dict:
    if target_neurons > MAX_NEURONS:
        raise SystemExit(f"target {target_neurons:,} exceeds the {MAX_NEURONS:,} cap; stop.")
    t0 = time.time()
    ids = ec.load_neuron_ids(data_dir)
    n = ids.size
    pre, post, exc, con = ec.load_edges(data_dir)
    weight_all = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    print(f"edges: {pre.size:,}   neurons: {n:,}   load {time.time() - t0:.1f}s")

    id2i = {int(v): i for i, v in enumerate(ids)}
    seen: set[int] = set()
    seed_groups_idx: dict[str, np.ndarray] = {}
    for name, roots in SEED_GROUPS.items():
        missing = [int(r) for r in roots if int(r) not in id2i]
        if missing:
            raise SystemExit(f"{name}: ids missing from the 630 list: {missing}; stop.")
        overlap = seen & {int(r) for r in roots}
        if overlap:
            raise SystemExit(f"{name}: overlaps an earlier GRN list: {sorted(overlap)}")
        seen.update(int(r) for r in roots)
        seed_groups_idx[name] = np.array([id2i[int(r)] for r in roots], dtype=np.int64)
    if MN9_ID not in id2i:
        raise SystemExit(f"MN9 ({MN9_ID}) missing from the 630 list; stop.")
    mn9_idx = id2i[MN9_ID]
    if MN9_ID in seen:
        raise SystemExit("MN9 is also listed as a GRN seed; stop.")
    seed_idx = np.union1d(np.empty(0, dtype=np.int64),
                          np.concatenate(list(seed_groups_idx.values())))
    print(f"seeds: " + ", ".join(f"{k}={v.size}" for k, v in seed_groups_idx.items())
          + f"  (union {seed_idx.size})   MN9 index {mn9_idx}")

    chosen, stats = select_core(ids, pre, post, weight_all, seed_idx, mn9_idx,
                                min(target_neurons, MAX_NEURONS))
    print(f"core: F2 {stats['forward2']:,} / B2 {stats['backward2']:,} -> "
          f"measured {stats['measured_core']:,}, +{len(stats['added_seed_root_ids'])} "
          f"forced seeds -> {stats['core_with_seeds']:,}"
          + (f", pruned to {stats.get('selected', chosen.size):,}" if stats["pruning_applied"] else ""))

    chosen_mask = np.zeros(n, dtype=bool)
    chosen_mask[chosen] = True
    keep = chosen_mask[pre] & chosen_mask[post]
    sel_pre, sel_post, sel_w = pre[keep], post[keep], weight_all[keep]
    nonzero = sel_w != 0
    if not nonzero.all():
        sel_pre, sel_post, sel_w = sel_pre[nonzero], sel_post[nonzero], sel_w[nonzero]
    print(f"synapses: {sel_w.size:,} (dropped {int((~nonzero).sum()):,} zero-weight)")
    if chosen.size > MAX_NEURONS:
        raise SystemExit(f"{chosen.size:,} neurons exceed {MAX_NEURONS:,}; stop.")
    if sel_w.size > MAX_SYNAPSES:
        raise SystemExit(
            f"{sel_w.size:,} synapses exceed {MAX_SYNAPSES:,}; "
            "rerun with a lower --target-neurons (flow pruning); stop.")

    sez_ids = ec.load_sez_ids(data_dir)
    sez_idx = np.array([id2i[x] for x in sez_ids if x in id2i], dtype=np.int64)
    population = assign_populations(ids, chosen, seed_groups_idx, mn9_idx, sez_idx)

    # local ids, then group by (population, flywire id), sort synapses by (pre, post)
    local = np.full(n, -1, dtype=np.int64)
    local[chosen] = np.arange(chosen.size)
    core_pre, core_post = local[sel_pre], local[sel_post]
    order = np.lexsort((ids[chosen], population))
    remap = np.empty(chosen.size, dtype=np.int64)
    remap[order] = np.arange(chosen.size)
    chosen = chosen[order]
    population = population[order]
    core_pre, core_post = remap[core_pre], remap[core_post]
    syn = np.lexsort((core_post, core_pre))
    core_pre = core_pre[syn].astype(np.uint32)
    core_post = core_post[syn].astype(np.uint32)
    sel_w = sel_w[syn].astype(np.float32)

    counts = np.bincount(population, minlength=len(POPULATION_NAMES))
    print("populations: " + ", ".join(
        f"{name}={int(c)}" for name, c in zip(POPULATION_NAMES, counts)))

    out_dir.mkdir(parents=True, exist_ok=True)
    binary_path = out_dir / f"{CIRCUIT_NAME}.bytes"
    size = write_circuit(binary_path, ids[chosen], population, core_pre, core_post, sel_w)
    expected = HEADER.size + 8 * chosen.size + 2 * chosen.size + 12 * core_pre.size
    if size != expected:
        raise SystemExit(f"binary size {size} != expected {expected}")
    print(f"wrote {binary_path} ({size:,} bytes)")

    circuit = {
        "flywire_ids": ids[chosen],
        "population": population,
        "pre": core_pre,
        "post": core_post,
        "weight": sel_w,
    }
    return {"circuit": circuit, "stats": stats, "binary_path": binary_path, "size": size}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--target-neurons", type=int, default=MAX_NEURONS,
                        help="neuron cap for the (unused on this data) flow pruning")
    parser.add_argument("--validation-json", default=str(DEFAULT_VALIDATION_JSON))
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    result = extract(Path(args.data_dir), Path(args.out_dir), args.target_neurons)

    doc = None
    if not args.no_validate:
        import validate_taste_circuit as vt  # lazy: it imports this module
        doc = vt.run(result["binary_path"], None, vt.SEED)
        vt.print_report(doc)

    manifest_path = Path(args.out_dir) / MANIFEST_NAME
    write_manifest(manifest_path, result["stats"], result["circuit"], doc)
    print(f"wrote {manifest_path}")

    if doc is not None:
        doc["manifest"] = str(manifest_path)
        out = Path(args.validation_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}")

    if doc is not None and doc["verdict"]["overall"] != "GO":
        print("WARNING: taste validation is NO-GO; the export is on disk.")
        return 1
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
