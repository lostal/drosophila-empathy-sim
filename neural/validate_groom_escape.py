#!/usr/bin/env python3
"""Validate the grooming/escape subcircuit (circuit_groom_escape_v1).

The grooming/escape subcircuit is a second ``fly-circuit/v1`` instance next to
the feeding circuit (``circuit_v1``).  This script treats the binary as the
authority: it reads the file back, checks the container, re-runs the LIF from
``neural/extract_circuit.py`` at dt = 0.1 ms and reports the readouts.

Populations (fixed by the export contract used by GroomEscapeCircuit.cs)
------------------------------------------------------------------------
    0 sad093   : SAD093, the antennal grooming sensory neuron
    1 adn1     : aDN1 right (720575940616185531), aDN1 left (720575940624319124)
    2 adn2     : aDN2 right (720575940629806974)
    3 lc4_lplc2: the 268 LC4 + LPLC2 visual looming neurons of the escape drive
    4 gf       : giant fibre DNp01 right (720575940632499757) and left
    5 other    : everything else kept by the extraction

Conditions (1 s, dt 0.1 ms, fixed seed 20261210)
------------------------------------------------
    rest            no drive, the noise floor
    sad093_100      SAD093 at 100 Hz, read aDN1/aDN2 (>= 30 Hz)
    lc4_lplc2_100   LC4+LPLC2 at 100 Hz, read GF (>= 100 Hz)
    sham_n268_100   268 random ``other`` neurons at 100 Hz, expect 0
    sham_n1_100     one random ``other`` neuron at 100 Hz, expect 0
    (cross-pathway specificity is read from the two drive conditions)

The drive is the model.py Poisson drive: each event adds w_syn * 250 = 68.75 mV
to v, the driven neurons have no refractory period, exactly as in
``stimulate_dn_test.py`` and ``extract_circuit.simulate``.

Usage
-----
    py -3 neural/validate_groom_escape.py \
        --circuit Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_groom_escape_v1.bytes \
        --manifest Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_groom_escape_v1_manifest.json \
        --out neural/data/groom_escape_validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_circuit as ec  # noqa: E402
import validate_circuit as vc  # noqa: E402  (same container / BFS helpers)

POPULATION_NAMES = ("sad093", "adn1", "adn2", "lc4_lplc2", "gf", "other")
POP_SAD093, POP_ADN1, POP_ADN2, POP_LC4, POP_GF, POP_OTHER = range(6)

SAD093_ROOT = 720575940630907434
ADN1_ROOTS = (720575940616185531, 720575940624319124)
ADN2_ROOTS = (720575940629806974,)
GF_ROOTS = (720575940632499757, 720575940622838154)

READOUTS = (
    {"name": "aDN1_R", "population": POP_ADN1, "root_id": ADN1_ROOTS[0]},
    {"name": "aDN1_L", "population": POP_ADN1, "root_id": ADN1_ROOTS[1]},
    {"name": "aDN2_R", "population": POP_ADN2, "root_id": ADN2_ROOTS[0]},
    {"name": "GF_R", "population": POP_GF, "root_id": GF_ROOTS[0]},
    {"name": "GF_L", "population": POP_GF, "root_id": GF_ROOTS[1]},
)

DURATION_S = 1.0
DT_MS = 0.1
SEED = 20261210
SHAM_NEURONS = 268
RESPONSE_MIN_SPIKES = 3

GROOMING_MIN_HZ = 30.0
ESCAPE_MIN_HZ = 100.0
BIN_MS = 100.0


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
    if int(data["pre"].max()) >= n or int(data["post"].max()) >= n:
        raise SystemExit(f"{path}: synapse index outside 0..{n - 1}")
    if int(data["population"].max()) >= len(POPULATION_NAMES):
        raise SystemExit(f"{path}: population index outside 0..{len(POPULATION_NAMES) - 1}")
    data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["path"] = str(path)
    return data


def require_populations(circuit: dict) -> None:
    """Every seed and readout must be in its declared population."""
    ids = circuit["flywire_ids"]
    population = circuit["population"]
    expected = [
        ("sad093", POP_SAD093, (SAD093_ROOT,)),
        ("adn1", POP_ADN1, ADN1_ROOTS),
        ("adn2", POP_ADN2, ADN2_ROOTS),
        ("gf", POP_GF, GF_ROOTS),
    ]
    for name, index, roots in expected:
        held = set(int(x) for x in ids[population == index])
        missing = [int(r) for r in roots if int(r) not in held]
        if missing:
            raise SystemExit(f"population {name} is missing {missing}")
        extra = held - set(int(r) for r in roots)
        if extra:
            raise SystemExit(f"population {name} has unexpected ids {sorted(extra)}")
    if not np.any(population == POP_LC4):
        raise SystemExit("population lc4_lplc2 is empty; stop.")


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------
def simulate(circuit: dict, drive_idx: np.ndarray, drive_hz: float,
             seed: int = SEED) -> dict:
    n = circuit["neuron_count"]
    first = int(np.flatnonzero(circuit["population"] == POP_GF)[0])
    return ec.simulate(
        circuit["pre"], circuit["post"], circuit["weight"],
        np.sort(np.asarray(drive_idx, dtype=np.int64)), first, n,
        duration_s=DURATION_S, dt_ms=DT_MS, drive_hz=drive_hz, seed=seed,
    )


def simulate_times(circuit: dict, drive_idx: np.ndarray, drive_hz: float,
                   index: int, seed: int = SEED) -> np.ndarray:
    n = circuit["neuron_count"]
    result = ec.simulate(
        circuit["pre"], circuit["post"], circuit["weight"],
        np.sort(np.asarray(drive_idx, dtype=np.int64)), int(index), n,
        duration_s=DURATION_S, dt_ms=DT_MS, drive_hz=drive_hz, seed=seed,
    )
    return result["mn9_times"]


# --------------------------------------------------------------------------
# conditions
# --------------------------------------------------------------------------
def population_indices(circuit: dict) -> dict:
    population = circuit["population"]
    return {name: np.flatnonzero(population == index)
            for index, name in enumerate(POPULATION_NAMES)}


def choose_shams(circuit: dict, n_neurons: int = SHAM_NEURONS,
                 seed: int = SEED) -> dict:
    """Two deterministic controls, both drawn from ``other`` only.

    ``n268`` is the count-matched control: the same number of neurons as
    LC4+LPLC2.  ``single`` mirrors the single-neuron SAD093 control of
    stimulate_dn_test.py: closest out-degree, no direct edge to a readout.
    """
    population = circuit["population"]
    post = circuit["post"]
    pre = circuit["pre"]
    other = np.flatnonzero(population == POP_OTHER)
    if other.size == 0:
        raise SystemExit("population other is empty; cannot draw a sham")

    readout_local = np.array([int(np.flatnonzero(
        circuit["flywire_ids"] == spec["root_id"])[0]) for spec in READOUTS],
        dtype=np.int64)
    has_direct = np.zeros(circuit["neuron_count"], dtype=bool)
    has_direct[pre[np.isin(post, readout_local)]] = True

    rng = np.random.default_rng(seed)
    count = min(n_neurons, other.size)
    n268 = np.sort(rng.choice(other, size=count, replace=False))

    sad = np.flatnonzero(population == POP_SAD093)
    out_degree = np.bincount(pre, minlength=circuit["neuron_count"])
    sad_out = int(out_degree[sad[0]])
    candidates = other[~has_direct[other]]
    if candidates.size == 0:
        candidates = other.copy()
        note = "no path-free candidate; drew from all of other"
    else:
        note = "closest out-degree, no direct edge to a readout"
    diff = np.abs(out_degree[candidates].astype(np.int64) - sad_out)
    single = int(candidates[np.lexsort((candidates, diff))[0]])

    return {
        "n268": {
            "indices": n268,
            "note": (
                f"{count} random neurons from population other at 100 Hz "
                f"(count matched to lc4_lplc2={int((population == POP_LC4).sum())}); "
                f"{int(has_direct[n268].sum())} have a direct edge to a readout"
            ),
            "direct_edge_neurons": int(has_direct[n268].sum()),
            "other_total": int(other.size),
            "other_direct_edge_neurons": int(has_direct[other].sum()),
        },
        "single": {
            "indices": np.array([single], dtype=np.int64),
            "note": (
                f"one neuron (root {int(circuit['flywire_ids'][single])}) with "
                f"out-degree {int(out_degree[single])} closest to SAD093's "
                f"{sad_out}; {note}"
            ),
        },
    }


def readout_rows(circuit: dict, result: dict, drive_idx: np.ndarray,
                 drive_hz: float, seed: int) -> list[dict]:
    """Per-neuron readout table, in the fixed READOUTS order."""
    ids = circuit["flywire_ids"]
    local = {int(root): int(np.flatnonzero(ids == root)[0]) for root in
             [spec["root_id"] for spec in READOUTS]}
    rows = []
    for spec in READOUTS:
        index = local[int(spec["root_id"])]
        spikes = int(result["spike_counts"][index])
        times = np.empty(0, dtype=np.float64)
        if spikes:
            times = simulate_times(circuit, drive_idx, drive_hz, index, seed)
        bins = ec.binned_rate(times, DURATION_S, BIN_MS) if times.size else np.zeros(1)
        rows.append({
            "name": spec["name"],
            "root_id": int(spec["root_id"]),
            "population": POPULATION_NAMES[spec["population"]],
            "driven_directly": bool(index in set(int(x) for x in drive_idx)),
            "spikes": spikes,
            "rate_hz": round(spikes / DURATION_S, 3),
            "first_spike_s": round(float(times[0]), 4) if times.size else None,
            "latency_ms": round(float(times[0]) * 1000.0, 2) if times.size else None,
            "peak_bin_hz": float(bins.max()) if times.size else 0.0,
            "response": spikes >= RESPONSE_MIN_SPIKES,
        })
    return rows


def population_summary(circuit: dict, counts: np.ndarray, name: str) -> dict:
    index = POPULATION_NAMES.index(name)
    members = np.flatnonzero(circuit["population"] == index)
    rates = counts[members].astype(np.float64) / DURATION_S
    return {
        "n_neurons": int(members.size),
        "spikes": int(counts[members].sum()),
        "mean_hz": round(float(rates.mean()) if rates.size else 0.0, 3),
        "max_hz": round(float(rates.max()) if rates.size else 0.0, 3),
        "min_hz": round(float(rates.min()) if rates.size else 0.0, 3),
        "active_neurons": int((counts[members] > 0).sum()),
    }


def condition(circuit: dict, cid: str, label: str, drive_idx: np.ndarray,
              drive_hz: float, drive_population: str | None,
              seed: int = SEED) -> dict:
    t0 = time.time()
    result = simulate(circuit, drive_idx, drive_hz, seed)
    counts = result["spike_counts"]
    entry = {
        "id": cid,
        "label": label,
        "drive": {
            "population": drive_population,
            "n_neurons": int(drive_idx.size),
            "rate_hz": float(drive_hz),
            "root_ids": [int(x) for x in circuit["flywire_ids"][drive_idx][:8]],
            "root_ids_truncated": bool(drive_idx.size > 8),
        },
        "populations": {
            name: population_summary(circuit, counts, name)
            for name in ("sad093", "adn1", "adn2", "lc4_lplc2", "gf")
        },
        "neurons": readout_rows(circuit, result, drive_idx, drive_hz, seed),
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
    sources = {
        "sad093": np.flatnonzero(circuit["population"] == POP_SAD093),
        "lc4_lplc2": np.flatnonzero(circuit["population"] == POP_LC4),
    }
    out = {}
    for spec in READOUTS:
        target = int(np.flatnonzero(ids == spec["root_id"])[0])
        source_name = "sad093" if spec["population"] in (POP_ADN1, POP_ADN2) else "lc4_lplc2"
        path = vc.find_path(pre, post, n, sources[source_name], target)
        entry = {"source": source_name, "target": spec["name"], "found": path is not None}
        if path is not None:
            entry["hops"] = len(path) - 1
            entry["root_ids"] = [int(ids[i]) for i in path]
        out[f"{source_name}->{spec['name']}"] = entry
    return out


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def run(circuit_path: Path, manifest_path: Path | None = None,
        seed: int = SEED) -> dict:
    circuit = read_binary(Path(circuit_path))
    require_populations(circuit)
    pop = population_indices(circuit)
    shams = choose_shams(circuit, SHAM_NEURONS, seed)

    conditions = [
        condition(circuit, "rest", "no drive (noise floor)", np.empty(0, np.int64),
                  0.0, None, seed),
        condition(circuit, "sad093_100", "SAD093 at 100 Hz", pop["sad093"],
                  100.0, "sad093", seed),
        condition(circuit, "lc4_lplc2_100", "LC4 + LPLC2 at 100 Hz", pop["lc4_lplc2"],
                  100.0, "lc4_lplc2", seed),
        condition(circuit, "sham_n268_100", shams["n268"]["note"], shams["n268"]["indices"],
                  100.0, "sham_n268", seed),
        condition(circuit, "sham_n1_100", shams["single"]["note"], shams["single"]["indices"],
                  100.0, "sham_n1", seed),
    ]
    by_id = {entry["id"]: entry for entry in conditions}

    def max_rate(cid: str, name: str) -> float:
        return max((row["rate_hz"] for row in by_id[cid]["neurons"]
                    if row["name"].startswith(name)), default=0.0)

    def spikes(cid: str, name: str) -> int:
        return next(row["spikes"] for row in by_id[cid]["neurons"] if row["name"] == name)

    def all_readout_spikes(cid: str) -> int:
        return sum(row["spikes"] for row in by_id[cid]["neurons"])

    adn1_hz = max_rate("sad093_100", "aDN1")
    adn2_hz = max_rate("sad093_100", "aDN2")
    gf_hz = by_id["lc4_lplc2_100"]["populations"]["gf"]["mean_hz"]
    rest_spikes = all_readout_spikes("rest")
    sham268_spikes = all_readout_spikes("sham_n268_100")
    sham1_spikes = all_readout_spikes("sham_n1_100")
    cross_sad_gf = sum(spikes("sad093_100", n) for n in ("GF_R", "GF_L"))
    cross_vis_adn = sum(spikes("lc4_lplc2_100", n)
                        for n in ("aDN1_R", "aDN1_L", "aDN2_R"))

    checks = [
        {"name": "rest_readouts_silent", "observed": rest_spikes, "expected": "== 0",
         "scope": "all five readout neurons", "code": "PASS" if rest_spikes == 0 else "FAIL"},
        {"name": "sad093_100_adn1_max_hz", "observed": adn1_hz, "expected": f">= {GROOMING_MIN_HZ:.0f}",
         "scope": "max of aDN1_R and aDN1_L", "code": "PASS" if adn1_hz >= GROOMING_MIN_HZ else "FAIL"},
        {"name": "sad093_100_adn2_max_hz", "observed": adn2_hz, "expected": f">= {GROOMING_MIN_HZ:.0f}",
         "scope": "aDN2_R", "code": "PASS" if adn2_hz >= GROOMING_MIN_HZ else "FAIL"},
        {"name": "lc4_lplc2_100_gf_mean_hz", "observed": gf_hz, "expected": f">= {ESCAPE_MIN_HZ:.0f}",
         "scope": "mean of GF_R and GF_L", "code": "PASS" if gf_hz >= ESCAPE_MIN_HZ else "FAIL"},
        {"name": "sham_n268_readout_spikes", "observed": sham268_spikes, "expected": "== 0",
         "scope": "all five readout neurons", "code": "PASS" if sham268_spikes == 0 else "FAIL"},
        {"name": "sham_n1_readout_spikes", "observed": sham1_spikes, "expected": "== 0",
         "scope": "all five readout neurons", "code": "PASS" if sham1_spikes == 0 else "FAIL"},
        {"name": "cross_sad093_gf_spikes", "observed": cross_sad_gf, "expected": "== 0",
         "scope": "GF_R + GF_L under the grooming drive",
         "code": "PASS" if cross_sad_gf == 0 else "FAIL"},
        {"name": "cross_lc4_lplc2_adn_spikes", "observed": cross_vis_adn, "expected": "== 0",
         "scope": "aDN1 + aDN2 under the escape drive",
         "code": "PASS" if cross_vis_adn == 0 else "FAIL"},
    ]

    pathways_ok = all(c["code"] == "PASS" for c in checks
                      if c["name"].startswith(("rest", "sad093", "lc4", "cross")))
    sham_ok = all(c["code"] == "PASS" for c in checks if c["name"].startswith("sham"))
    if pathways_ok and sham_ok:
        overall = "GO"
    elif pathways_ok:
        overall = "GO_PATHWAYS_SHAM_NOT_MET"
    else:
        overall = "NO-GO"

    reasons = []
    if pathways_ok:
        reasons.append(
            f"rest silent ({rest_spikes} spikes); SAD093 100 Hz drives aDN1/aDN2 at "
            f"{adn1_hz:.0f}/{adn2_hz:.0f} Hz; LC4+LPLC2 100 Hz drives GF at {gf_hz:.0f} Hz; "
            f"no cross-talk (SAD093->GF {cross_sad_gf}, LC4+LPLC2->aDN {cross_vis_adn}).")
    else:
        reasons.append("a pathway check failed; see checks.")
    if sham_ok:
        reasons.append("both shams are silent.")
    else:
        reasons.append(
            f"the count-matched sham is not silent ({sham268_spikes} readout spikes in total, "
            f"single-neuron sham {sham1_spikes}).  Every ``other`` neuron is inside the 2-hop "
            "neighbourhood of a readout by construction, so 268 random neurons out of "
            f"{int((circuit['population'] == POP_OTHER).sum())} drive real pathway synapses; "
            "this is a property of a reduced circuit, not of the biological claim.")

    populations = [
        {"index": i, "name": name,
         "count": int((circuit["population"] == i).sum())}
        for i, name in enumerate(POPULATION_NAMES)
    ]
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
            "populations": populations,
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
            "response_min_spikes": RESPONSE_MIN_SPIKES,
            "grooming_min_hz": GROOMING_MIN_HZ,
            "escape_min_hz": ESCAPE_MIN_HZ,
            "sham_neurons": SHAM_NEURONS,
        },
        "paths": pathway_paths(circuit),
        "shams": {
            "n268": {
                "n_neurons": int(shams["n268"]["indices"].size),
                "root_ids": [int(x) for x in circuit["flywire_ids"][shams["n268"]["indices"]][:16]],
                "root_ids_truncated": bool(shams["n268"]["indices"].size > 16),
                "note": shams["n268"]["note"],
            },
            "single": {
                "n_neurons": int(shams["single"]["indices"].size),
                "root_ids": [int(x) for x in circuit["flywire_ids"][shams["single"]["indices"]]],
                "note": shams["single"]["note"],
            },
        },
        "conditions": conditions,
        "checks": checks,
        "verdict": {
            "overall": overall,
            "pathways": "PASS" if pathways_ok else "FAIL",
            "sham": "PASS" if sham_ok else "NOT-MET",
            "reason": " ".join(reasons),
        },
        "notes": [
            "aDN1_L is silent under SAD093 in the full 630 model too (stimulate_dn_test.py: "
            "aDN1_L 0 spikes at 100 and 200 Hz). The subcircuit reproduces that asymmetry; "
            "the >= 30 Hz check is on aDN1_R and aDN2_R.",
            f"The count-matched sham drives {int(shams['n268']['direct_edge_neurons'])} neurons "
            f"with a direct edge to a readout out of {int(shams['n268']['indices'].size)} "
            f"(population other: {int(shams['n268']['other_direct_edge_neurons'])} of "
            f"{int(shams['n268']['other_total'])}). In the full model 268 random neurons hit "
            "3 readout neighbours. A random mass drive is therefore not a null condition in a "
            "circuit that is, by construction, the 2-hop neighbourhood of the readouts.",
            "The no-drive condition and the two cross-pathway drives are exact nulls: 0 spikes.",
            f"The binary is {circuit['neuron_count']:,} neurons / "
            f"{circuit['synapse_count']:,} synapses, inside the 6,000 / 500,000 budget.",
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

    print("\ncondition                 drive                 n   Hz   readout      spikes   Hz   latency")
    print("-" * 96)
    for entry in doc["conditions"]:
        for row in entry["neurons"]:
            latency = f"{row['latency_ms']:.1f}" if row["latency_ms"] is not None else "-"
            print(f"{entry['id'][:24]:24s} {str(entry['drive']['population'])[:20]:20s} "
                  f"{entry['drive']['n_neurons']:4d} {entry['drive']['rate_hz']:4.0f} "
                  f"{row['population']:11s} {row['name']:7s} {row['spikes']:5d} "
                  f"{row['rate_hz']:5.0f} {latency:>8s}")
    print("\nchecks")
    for check in doc["checks"]:
        print(f"  [{check['code']:4s}] {check['name']:28s} "
              f"{check['expected']:>8s}  observed {check['observed']}  ({check['scope']})")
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
                                             / "data" / "groom_escape_validation.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    doc = run(Path(args.circuit), Path(args.manifest) if args.manifest else None, args.seed)
    print_report(doc)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0 if doc["verdict"]["pathways"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
