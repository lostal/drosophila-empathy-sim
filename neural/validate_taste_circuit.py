#!/usr/bin/env python3
"""Validate the taste subcircuit (circuit_taste_v1) against the full model.

The binary is the authority: this script reads it back, checks the
``fly-circuit/v1`` container, and re-runs the model.py LIF from
``neural/extract_circuit.py`` (``ec.simulate``) at dt = 0.1 ms, 1 trial
x 1 s per condition, fixed seed 20261210.  Driven neurons receive the
model.py Poisson drive (w_syn * 250 = 68.75 mV into v, no refractory
period), exactly as in ``stimulate_taste_test.py`` on the full
127,400-neuron network.

Full-model targets (``neural/data/dn_taste_stimulation.json``, seed
20261210, same engine/seed): sugar 100 Hz -> MN9 78 Hz; sugar+bitter
100+100 -> 0; sugar+salt(Ir94e) 100+100 -> 13; water 200 -> 40;
bitter/salt alone and size-matched shams -> 0.

Conditions and verdict checks (thresholds fixed before the run)
----------------------------------------------------------------
    rest              no drive                       -> MN9 == 0
    sugar_100         sugar_grn 21 @ 100 Hz          -> 50..100 Hz
    sugar_bitter_100  sugar+bitter @ 100 Hz          -> <= 5 Hz, ratio <= 0.15
    sugar_salt_100    sugar+salt_grn @ 100 Hz        -> 5..30 Hz, ratio < 0.5
    water_200         water_grn 18 @ 200 Hz          -> 20..70 Hz
    sham21_100        21 ``other`` neurons @ 100 Hz  -> 0
    sham18_100        18 ``other`` neurons @ 100 Hz  -> 0
    sham18_200        18 ``other`` neurons @ 200 Hz  -> 0
    bitter_100, salt_100, sugar_plus_sham21_100      -> reported, no check

GO iff every check passes; otherwise NO-GO.  Shams are drawn (fixed
seed, nested: the 18-sham is a subset of the 21-sham) from population
``other`` excluding every neuron with a direct edge to MN9, mirroring
the full-model sham of ``stimulate_taste_test.py``.  Note that in this
reduced circuit every ``other`` neuron still sits within 2 hops of
MN9 by construction, so a silent sham is an empirical result, not a
structural guarantee.

Usage
-----
    py -3 neural/validate_taste_circuit.py \
        --circuit Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_taste_v1.bytes \
        --manifest Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_taste_v1_manifest.json \
        --out neural/data/taste_circuit_validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_circuit as ec  # noqa: E402
import extract_taste_circuit as et  # noqa: E402  (population contract, seed lists)
import validate_circuit as vc  # noqa: E402  (same container / BFS helpers)

POPULATION_NAMES = et.POPULATION_NAMES
POP_SUGAR_GRN, POP_BITTER_GRN, POP_WATER_GRN, POP_SALT_GRN, \
    POP_MN9, POP_SEZ, POP_OTHER = range(7)
MN9_ID = et.MN9_ID
SEED = et.SEED  # 20261210

DURATION_S = 1.0
DT_MS = 0.1
BIN_MS = 100.0

# Verdict thresholds, fixed before the run (see docstring).
SUGAR_MIN_HZ, SUGAR_MAX_HZ = 50.0, 100.0
BITTER_COMBO_MAX_HZ, BITTER_COMBO_MAX_RATIO = 5.0, 0.15
SALT_COMBO_MIN_HZ, SALT_COMBO_MAX_HZ, SALT_COMBO_MAX_RATIO = 5.0, 30.0, 0.5
WATER_MIN_HZ, WATER_MAX_HZ = 20.0, 70.0

FULL_MODEL_MN9_HZ = {
    "sugar_100": 78, "sugar_bitter_100": 0, "sugar_salt_100": 13,
    "water_200": 40, "water_100": 0, "bitter_100": 0, "salt_100": 0,
    "sham21_100": 0, "sham18_100": 0, "sham18_200": 0,
    "sugar_plus_sham21_100": 85,
}

EXPECTED_POPULATIONS = {
    "sugar_grn": (POP_SUGAR_GRN, tuple(ec.SUGAR_GRNS)),
    "bitter_grn": (POP_BITTER_GRN, tuple(et.SEED_GROUPS["bitter_grn"])),
    "water_grn": (POP_WATER_GRN, tuple(et.SEED_GROUPS["water_grn"])),
    "salt_grn": (POP_SALT_GRN, tuple(et.SEED_GROUPS["salt_grn"])),
    "mn9": (POP_MN9, (MN9_ID,)),
}


# --------------------------------------------------------------------------
# binary
# --------------------------------------------------------------------------
def read_binary(path: Path) -> dict:
    """Read and structurally check a fly-circuit/v1 file."""
    data = vc.read_circuit(path)
    if data["magic"] != ec.MAGIC:
        raise SystemExit(f"{path}: bad magic {data['magic']!r}")
    if data["version"] != ec.FORMAT_VERSION:
        raise SystemExit(f"{path}: unsupported version {data['version']}")
    if data["reserved"] != 0:
        raise SystemExit(f"{path}: reserved header word is {data['reserved']}, expected 0")
    if data["trailing_bytes"] != 0:
        raise SystemExit(f"{path}: {data['trailing_bytes']} trailing bytes")
    if data["population_count"] != len(POPULATION_NAMES):
        raise SystemExit(
            f"{path}: {data['population_count']} populations, expected {len(POPULATION_NAMES)}")
    n = data["neuron_count"]
    s = data["synapse_count"]
    expected = vc.HEADER.size + 8 * n + 2 * n + 12 * s
    if data["size"] != expected:
        raise SystemExit(f"{path}: size {data['size']:,} != {expected:,}")
    if s and (int(data["pre"].max()) >= n or int(data["post"].max()) >= n):
        raise SystemExit(f"{path}: synapse index outside 0..{n - 1}")
    if int(data["population"].max()) >= len(POPULATION_NAMES):
        raise SystemExit(f"{path}: population index outside 0..{len(POPULATION_NAMES) - 1}")
    data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["path"] = str(path)
    return data


def require_populations(circuit: dict) -> None:
    """Every seed population and MN9 must hold exactly its official ids."""
    ids = circuit["flywire_ids"]
    population = circuit["population"]
    for name, (index, roots) in EXPECTED_POPULATIONS.items():
        held = set(int(x) for x in ids[population == index])
        expected = {int(r) for r in roots}
        if held != expected:
            raise SystemExit(
                f"population {name}: {len(held)} neurons, expected {len(expected)}; "
                f"missing {sorted(expected - held)}, extra {sorted(held - expected)}")
    for name in ("sez", "other"):
        index = POPULATION_NAMES.index(name)
        if not np.any(population == index):
            raise SystemExit(f"population {name} is empty; stop.")


def mn9_local_index(circuit: dict) -> int:
    ids = circuit["flywire_ids"]
    hits = np.flatnonzero(ids == MN9_ID)
    if hits.size != 1:
        raise SystemExit(f"MN9 ({MN9_ID}) appears {hits.size} times in the circuit; stop.")
    return int(hits[0])


# --------------------------------------------------------------------------
# simulation (reuses extract_circuit.simulate; MN9 is the tracked readout)
# --------------------------------------------------------------------------
def simulate(circuit: dict, drive_idx: np.ndarray, drive_hz: float,
             seed: int = SEED) -> dict:
    return ec.simulate(
        circuit["pre"], circuit["post"], circuit["weight"],
        np.sort(np.asarray(drive_idx, dtype=np.int64)),
        mn9_local_index(circuit), circuit["neuron_count"],
        duration_s=DURATION_S, dt_ms=DT_MS, drive_hz=float(drive_hz), seed=seed,
    )


def population_indices(circuit: dict) -> dict:
    population = circuit["population"]
    return {name: np.flatnonzero(population == index)
            for index, name in enumerate(POPULATION_NAMES)}


def choose_shams(circuit: dict, seed: int = SEED) -> dict:
    """Nested 18/21-neuron shams from ``other``, no direct MN9 edge."""
    population = circuit["population"]
    pre, post = circuit["pre"], circuit["post"]
    mn9 = mn9_local_index(circuit)
    other = np.flatnonzero(population == POP_OTHER)
    has_direct = np.zeros(circuit["neuron_count"], dtype=bool)
    has_direct[pre[post == mn9]] = True
    pool = other[~has_direct[other]]
    if pool.size < 21:
        raise SystemExit(f"only {pool.size} direct-edge-free ``other`` neurons; stop.")
    permuted = np.random.default_rng(seed).permutation(pool)
    shams = {}
    for size in (18, 21):
        indices = np.sort(permuted[:size])
        shams[size] = {
            "indices": indices,
            "n_neurons": int(size),
            "root_ids": [int(x) for x in circuit["flywire_ids"][indices]],
            "direct_edge_neurons": int(has_direct[indices].sum()),
            "other_total": int(other.size),
            "other_direct_edge_neurons": int(has_direct[other].sum()),
            "pool_size": int(pool.size),
            "note": (f"{size} random neurons from population other (nested: the "
                     f"18-sham is a subset of the 21-sham), excluding all "
                     f"{int(has_direct[other].sum())} other neurons with a direct "
                     f"edge to MN9; drawn with seed {seed}"),
        }
    return shams


def population_summary(circuit: dict, counts: np.ndarray, name: str) -> dict:
    index = POPULATION_NAMES.index(name)
    members = np.flatnonzero(circuit["population"] == index)
    rates = counts[members].astype(np.float64) / DURATION_S
    return {
        "n_neurons": int(members.size),
        "spikes": int(counts[members].sum()),
        "mean_hz": round(float(rates.mean()) if rates.size else 0.0, 3),
        "max_hz": round(float(rates.max()) if rates.size else 0.0, 3),
        "active_neurons": int((counts[members] > 0).sum()),
    }


def condition(circuit: dict, cid: str, label: str, drive_names: list[str],
              drive_idx: np.ndarray, drive_hz: float, seed: int = SEED) -> dict:
    t0 = time.time()
    drive_idx = np.sort(np.asarray(drive_idx, dtype=np.int64))
    result = simulate(circuit, drive_idx, drive_hz, seed)
    counts = result["spike_counts"]
    mn9 = mn9_local_index(circuit)
    times = result["mn9_times"]
    bins = ec.binned_rate(times, DURATION_S, BIN_MS) if times.size else np.zeros(1)
    driven = set(int(x) for x in drive_idx)
    entry = {
        "id": cid,
        "label": label,
        "drive": {
            "populations": list(drive_names),
            "n_neurons": int(drive_idx.size),
            "rate_hz": float(drive_hz),
            "root_ids": [int(x) for x in circuit["flywire_ids"][drive_idx][:16]],
            "root_ids_truncated": bool(drive_idx.size > 16),
        },
        "mn9": {
            "root_id": MN9_ID,
            "driven_directly": bool(mn9 in driven),
            "spikes": int(counts[mn9]),
            "rate_hz": round(float(counts[mn9]) / DURATION_S, 3),
            "first_spike_s": round(float(times[0]), 4) if times.size else None,
            "latency_ms": round(float(times[0]) * 1000.0, 2) if times.size else None,
            "peak_bin_hz": float(bins.max()) if times.size else 0.0,
        },
        "populations": {
            name: population_summary(circuit, counts, name)
            for name in POPULATION_NAMES
        },
        "network": {
            "active_neurons": int((counts > 0).sum()),
            "total_spikes": int(counts.sum()),
        },
        "wall_s": round(time.time() - t0, 1),
    }
    return entry


# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
def pathway_paths(circuit: dict) -> dict:
    ids = circuit["flywire_ids"]
    pre, post, n = circuit["pre"], circuit["post"], circuit["neuron_count"]
    mn9 = mn9_local_index(circuit)
    out = {}
    for name in ("sugar_grn", "bitter_grn", "water_grn", "salt_grn"):
        sources = np.flatnonzero(circuit["population"] == POPULATION_NAMES.index(name))
        path = vc.find_path(pre, post, n, sources, mn9)
        entry = {"source": name, "target": "mn9", "found": path is not None}
        if path is not None:
            entry["hops"] = len(path) - 1
            entry["root_ids"] = [int(ids[i]) for i in path]
        out[f"{name}->mn9"] = entry
    return out


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def _check(name: str, observed, expected: str, scope: str, ok: bool) -> dict:
    return {"name": name, "observed": observed, "expected": expected,
            "scope": scope, "code": "PASS" if ok else "FAIL"}


def run(circuit_path: Path, manifest_path: Path | None = None,
        seed: int = SEED) -> dict:
    circuit = read_binary(Path(circuit_path))
    require_populations(circuit)
    pop = population_indices(circuit)
    shams = choose_shams(circuit, seed)

    def union(*names: str) -> np.ndarray:
        if not names:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate([pop[name] for name in names]))

    specs = [
        ("rest", "no drive (noise floor)", [], 0.0),
        ("sugar_100", "sugar GRNs 21 @ 100 Hz", ["sugar_grn"], 100.0),
        ("sugar_bitter_100", "sugar + bitter GRNs @ 100 Hz each",
         ["sugar_grn", "bitter_grn"], 100.0),
        ("sugar_salt_100", "sugar + salt (Ir94e) GRNs @ 100 Hz each",
         ["sugar_grn", "salt_grn"], 100.0),
        ("water_200", "water GRNs 18 @ 200 Hz", ["water_grn"], 200.0),
        ("bitter_100", "bitter GRNs 21 @ 100 Hz (alone, diagnostic)",
         ["bitter_grn"], 100.0),
        ("salt_100", "salt (Ir94e) GRNs 18 @ 100 Hz (alone, diagnostic)",
         ["salt_grn"], 100.0),
    ]
    conditions = [
        condition(circuit, cid, label, names, union(*names), hz, seed)
        for cid, label, names, hz in specs
    ]
    conditions += [
        condition(circuit, "sham21_100", shams[21]["note"], ["sham21"],
                  shams[21]["indices"], 100.0, seed),
        condition(circuit, "sham18_100", shams[18]["note"], ["sham18"],
                  shams[18]["indices"], 100.0, seed),
        condition(circuit, "sham18_200", shams[18]["note"] + " at 200 Hz",
                  ["sham18"], shams[18]["indices"], 200.0, seed),
        condition(circuit, "sugar_plus_sham21_100",
                  "sugar 100 Hz + 21-neuron sham @ 100 Hz (combo control, diagnostic)",
                  ["sugar_grn", "sham21"],
                  np.unique(np.concatenate([pop["sugar_grn"], shams[21]["indices"]])),
                  100.0, seed),
    ]
    by_id = {entry["id"]: entry for entry in conditions}

    def hz(cid: str) -> float:
        return float(by_id[cid]["mn9"]["rate_hz"])

    sugar_hz = hz("sugar_100")
    bitter_combo_hz, salt_combo_hz = hz("sugar_bitter_100"), hz("sugar_salt_100")
    bitter_ratio = bitter_combo_hz / sugar_hz if sugar_hz > 0 else None
    salt_ratio = salt_combo_hz / sugar_hz if sugar_hz > 0 else None

    checks = [
        _check("rest_mn9_hz", hz("rest"), "== 0", "MN9, no drive",
               hz("rest") == 0.0),
        _check("sugar_100_mn9_hz", sugar_hz,
               f"{SUGAR_MIN_HZ:.0f}..{SUGAR_MAX_HZ:.0f}", "MN9, sugar 21 @ 100 Hz",
               SUGAR_MIN_HZ <= sugar_hz <= SUGAR_MAX_HZ),
        _check("sugar_bitter_100_mn9_hz", bitter_combo_hz,
               f"<= {BITTER_COMBO_MAX_HZ:.0f}", "MN9, sugar+bitter @ 100 Hz",
               bitter_combo_hz <= BITTER_COMBO_MAX_HZ),
        _check("sugar_bitter_100_ratio", bitter_ratio,
               f"<= {BITTER_COMBO_MAX_RATIO}", "vs sugar_100",
               bitter_ratio is not None and bitter_ratio <= BITTER_COMBO_MAX_RATIO),
        _check("sugar_salt_100_mn9_hz", salt_combo_hz,
               f"{SALT_COMBO_MIN_HZ:.0f}..{SALT_COMBO_MAX_HZ:.0f}",
               "MN9, sugar+salt @ 100 Hz",
               SALT_COMBO_MIN_HZ <= salt_combo_hz <= SALT_COMBO_MAX_HZ),
        _check("sugar_salt_100_ratio", salt_ratio,
               f"< {SALT_COMBO_MAX_RATIO}", "vs sugar_100 (suppressed)",
               salt_ratio is not None and salt_ratio < SALT_COMBO_MAX_RATIO),
        _check("water_200_mn9_hz", hz("water_200"),
               f"{WATER_MIN_HZ:.0f}..{WATER_MAX_HZ:.0f}", "MN9, water 18 @ 200 Hz",
               WATER_MIN_HZ <= hz("water_200") <= WATER_MAX_HZ),
        _check("sham21_100_mn9_hz", hz("sham21_100"), "== 0",
               "MN9, 21 other neurons @ 100 Hz", hz("sham21_100") == 0.0),
        _check("sham18_100_mn9_hz", hz("sham18_100"), "== 0",
               "MN9, 18 other neurons @ 100 Hz", hz("sham18_100") == 0.0),
        _check("sham18_200_mn9_hz", hz("sham18_200"), "== 0",
               "MN9, 18 other neurons @ 200 Hz", hz("sham18_200") == 0.0),
    ]
    failed = [c["name"] for c in checks if c["code"] != "PASS"]
    overall = "GO" if not failed else "NO-GO"
    if overall == "GO":
        reason = (
            f"rest silent; sugar 100 Hz -> MN9 {sugar_hz:.0f} Hz; "
            f"sugar+bitter -> {bitter_combo_hz:.0f} Hz (ratio {bitter_ratio:.2f}); "
            f"sugar+salt -> {salt_combo_hz:.0f} Hz (ratio {salt_ratio:.2f}); "
            f"water 200 Hz -> {hz('water_200'):.0f} Hz; all shams silent.")
    else:
        reason = "failed check(s): " + ", ".join(failed) + "; see checks."

    weights = circuit["weight"]
    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "circuit": {
            "path": circuit["path"],
            "sha256": circuit["sha256"],
            "bytes": int(circuit["size"]),
            "format": ec.SCHEMA,
            "version": int(circuit["version"]),
            "neuron_count": int(circuit["neuron_count"]),
            "synapse_count": int(circuit["synapse_count"]),
            "population_count": int(circuit["population_count"]),
            "excitatory": int((weights > 0).sum()),
            "inhibitory": int((weights < 0).sum()),
            "weight_abs_sum_mv": round(float(np.abs(weights).sum()), 3),
            "populations": [
                {"index": i, "name": name,
                 "count": int((circuit["population"] == i).sum())}
                for i, name in enumerate(POPULATION_NAMES)
            ],
        },
        "manifest": str(manifest_path) if manifest_path else None,
        "parameters": {
            "duration_s": DURATION_S,
            "dt_ms": DT_MS,
            "seed": seed,
            "bin_ms": BIN_MS,
            "v_rest_mv": ec.V_REST_MV,
            "v_threshold_mv": ec.V_THRESH_MV,
            "tau_membrane_ms": ec.T_MEMBRANE_MS,
            "tau_synapse_ms": ec.TAU_MS,
            "t_refractory_ms": ec.T_REFRACTORY_MS,
            "synaptic_delay_ms": ec.T_DELAY_MS,
            "w_syn_mv": ec.W_SYN_MV,
            "poisson_weight_mv": ec.W_SYN_MV * ec.F_POI,
            "thresholds": {
                "sugar_100_hz": [SUGAR_MIN_HZ, SUGAR_MAX_HZ],
                "sugar_bitter_100_max_hz": BITTER_COMBO_MAX_HZ,
                "sugar_bitter_100_max_ratio": BITTER_COMBO_MAX_RATIO,
                "sugar_salt_100_hz": [SALT_COMBO_MIN_HZ, SALT_COMBO_MAX_HZ],
                "sugar_salt_100_max_ratio": SALT_COMBO_MAX_RATIO,
                "water_200_hz": [WATER_MIN_HZ, WATER_MAX_HZ],
            },
            "full_model_reference_mn9_hz": FULL_MODEL_MN9_HZ,
        },
        "paths": pathway_paths(circuit),
        "shams": {
            f"sham{size}": {
                "n_neurons": shams[size]["n_neurons"],
                "root_ids": shams[size]["root_ids"],
                "direct_edge_neurons": shams[size]["direct_edge_neurons"],
                "other_total": shams[size]["other_total"],
                "other_direct_edge_neurons": shams[size]["other_direct_edge_neurons"],
                "pool_size": shams[size]["pool_size"],
                "note": shams[size]["note"],
            }
            for size in (18, 21)
        },
        "conditions": conditions,
        "checks": checks,
        "verdict": {"overall": overall, "reason": reason},
        "notes": [
            "1 trial x 1 s per condition, fixed seed; no trial-to-trial error bar.",
            "Combo conditions drive both populations at the same rate (single-rate "
            "engine ec.simulate), as in stimulate_taste_test.py.",
            "Thresholds were fixed in this file before the run, anchored to the "
            "full-model numbers in parameters.full_model_reference_mn9_hz.",
            "Every ``other`` neuron is within 2 hops of MN9 by construction (F2 "
            "intersect B2 core); the sham excludes direct MN9 neighbours but a "
            "2-hop path can still exist, so sham silence is empirical.",
            f"The binary is {circuit['neuron_count']:,} neurons / "
            f"{circuit['synapse_count']:,} synapses, inside the 8,000 / 700,000 budget.",
        ],
    }
    return doc


def print_report(doc: dict) -> None:
    circuit = doc["circuit"]
    print(f"\ncircuit: {circuit['path']}")
    print(f"  {circuit['neuron_count']:,} neurons, {circuit['synapse_count']:,} synapses, "
          f"{circuit['excitatory']:,} excitatory / {circuit['inhibitory']:,} inhibitory")
    print("  populations: " + ", ".join(
        f"{p['name']}={p['count']}" for p in circuit["populations"]))
    print("\npaths")
    for key, path in doc["paths"].items():
        if path["found"]:
            print(f"  {key:24s} {path['hops']} hop(s)  {' -> '.join(map(str, path['root_ids'][:5]))}")
        else:
            print(f"  {key:24s} NOT FOUND")
    print("\ncondition                drive pop(s)               n   Hz   MN9 spikes   Hz   latency   full-model")
    print("-" * 104)
    for entry in doc["conditions"]:
        row = entry["mn9"]
        latency = f"{row['latency_ms']:.1f}" if row["latency_ms"] is not None else "-"
        ref = FULL_MODEL_MN9_HZ.get(entry["id"], "-")
        pops = "+".join(entry["drive"]["populations"])[:26]
        print(f"{entry['id'][:24]:24s} {pops:26s} {entry['drive']['n_neurons']:4d} "
              f"{entry['drive']['rate_hz']:4.0f} {row['spikes']:9d} {row['rate_hz']:6.0f} "
              f"{latency:>8s} {ref}")
    print("\nchecks")
    for check in doc["checks"]:
        print(f"  [{check['code']:4s}] {check['name']:28s} "
              f"{check['expected']:>12s}  observed {check['observed']}  ({check['scope']})")
    print(f"\nverdict: {doc['verdict']['overall']}")
    print(f"  {doc['verdict']['reason']}")
    for note in doc.get("notes", []):
        print(f"  note: {note}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent
                                             / "data" / "taste_circuit_validation.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    doc = run(Path(args.circuit),
              Path(args.manifest) if args.manifest else None, args.seed)
    print_report(doc)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0 if doc["verdict"]["overall"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
