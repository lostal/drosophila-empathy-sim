#!/usr/bin/env python3
"""Extract the sugar -> MN9 subcircuit from the Shiu et al. (2024) FlyWire 630 model.

The full-brain model of Shiu et al. (2024, Nature 634, 210-219) is a leaky
integrate-and-fire network built on the FlyWire 630 connectome.  This script
carves out the part of that network that carries sugar taste information to the
proboscis motor neuron MN9, and writes it as a small portable binary so that a
simulator (Unity) can run it in real time.

Extraction rule (fixed by the study design)
-------------------------------------------
  F2   = neurons reachable from the 21 sugar GRNs in at most 2 forward hops
  B2   = neurons that reach MN9 in at most 2 backward hops
  core = F2 intersect B2

Measured on 2023_03_23_connectivity_630_final.parquet: 3,535 neurons and
350,005 induced synapses.  One of the 21 sugar GRNs (720575940637568838) does
not reach MN9 within two hops, so it is not in F2 intersect B2.  The drive
protocol requires all 21 seeds to receive the Poisson input, so the extraction
adds that single seed back (+1 neuron, +77 synapses: 3,536 / 350,082).  This is
the only expansion of the measured core.

Weight convention
-----------------
The parquet stores ``Connectivity`` (number of synapses between the pair) and
``Excitatory`` as -1/1 (not 0/1).  The model weight is

    weight_mV = Connectivity * Excitatory * w_syn,   w_syn = 0.275 mV

which is exactly ``Excitatory x Connectivity * w_syn`` in model.py, so the sign
already encodes excitation (+) / inhibition (-).  Zero weights would be dropped;
the core happens to contain none.

Populations
-----------
    0 sugar_grn : the 21 sugar GRNs (Poisson driven)
    1 mn9       : the proboscis motor neuron
    2 sez       : neurons present in sez_neurons.pickle (SEZ cell types)
    3 other     : everything else

Neurons are stored sorted by (population, flywire id) and synapses by
(pre, post) so the file is byte-for-byte reproducible.

Simulation used for validation
------------------------------
The written circuit is re-simulated for 10 s with the LIF parameters of
model.py (v_0 = v_rst = -52 mV, v_th = -45 mV, t_mbr = 20 ms, tau = 5 ms,
t_rfc = 2.2 ms, t_dly = 1.8 ms, w_syn = 0.275 mV).  The 21 seeds receive an
independent Poisson process at 150 Hz with weight w_syn * 250 = 68.75 mV
injected into v, and have no refractory period, exactly as model.py's ``poi()``
does.  Every other neuron is driven only by the circuit.

Integration is exponential Euler at dt = 0.05 ms (dt = 0.1 ms changes the MN9
rate by about 1 %).  Poisson events are drawn per step; the synaptic delay is a
ring buffer of t_dly / dt steps.  A refractory neuron keeps v and g frozen and
cannot cross threshold, as in Brian 2 (only the 21 seeds receive external
events and they have no refractory period).

Usage
-----
    python neural/extract_circuit.py \
        --data-dir <Drosophila_brain_model> \
        --out-dir Empathy_Sim/Assets/Experiment/Resources/Neural \
        --reference-csv neural/data/mn9_rate.csv
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "fly-circuit/v1"
SOURCE = "shiu-2024-flywire-630"
MAGIC = b"FLYC"
FORMAT_VERSION = 1

CONNECTIVITY_FILE = "2023_03_23_connectivity_630_final.parquet"
COMPLETENESS_FILE = "2023_03_23_completeness_630_final.csv"
SEZ_FILE = "sez_neurons.pickle"

# 21 sugar gustatory receptor neurons (GRNs) of the Shiu et al. example.
SUGAR_GRNS = (
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
)
MN9_ID = 720575940660219265

POPULATION_NAMES = ("sugar_grn", "mn9", "sez", "other")
POP_SUGAR_GRN, POP_MN9, POP_SEZ, POP_OTHER = range(4)

# Model constants, copied from model.py (default_params).
W_SYN_MV = 0.275
F_POI = 250.0
R_POI_HZ = 150.0
V_REST_MV = -52.0
V_RESET_MV = -52.0
V_THRESH_MV = -45.0
T_MEMBRANE_MS = 20.0
TAU_MS = 5.0
T_REFRACTORY_MS = 2.2
T_DELAY_MS = 1.8

DEFAULT_DT_MS = 0.05
DEFAULT_DURATION_S = 10.0
DEFAULT_TRIALS = 3
BIN_MS = 100.0


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_neuron_ids(data_dir: Path) -> np.ndarray:
    """FlyWire ids in completeness-file order; that order is the parquet index."""
    ids = pd.read_csv(data_dir / COMPLETENESS_FILE, index_col=0).index.to_numpy(dtype=np.int64)
    return ids


def load_edges(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pre, post, excitatory, connectivity) as compact numpy arrays."""
    df = pd.read_parquet(
        data_dir / CONNECTIVITY_FILE,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
    )
    pre = df["Presynaptic_Index"].to_numpy(dtype=np.int32)
    post = df["Postsynaptic_Index"].to_numpy(dtype=np.int32)
    exc = df["Excitatory"].to_numpy(dtype=np.int8)
    con = df["Connectivity"].to_numpy(dtype=np.float32)
    return pre, post, exc, con


# --------------------------------------------------------------------------
# graph reachability
# --------------------------------------------------------------------------
def build_adjacency(index: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Group edge ids by ``index`` (CSR): (row order, offsets)."""
    order = np.argsort(index, kind="stable")
    counts = np.bincount(index, minlength=n)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    return order, offsets


def neighbours(nodes: np.ndarray, order: np.ndarray, offsets: np.ndarray,
               targets: np.ndarray) -> np.ndarray:
    """Unique targets of every edge leaving ``nodes``."""
    if nodes.size == 0:
        return np.empty(0, dtype=np.int64)
    starts = offsets[nodes]
    stops = offsets[nodes + 1]
    chunks = [targets[order[a:b]] for a, b in zip(starts, stops) if b > a]
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(chunks))


def build_core(pre: np.ndarray, post: np.ndarray, n: int,
               seed_index: np.ndarray, mn9_index: int) -> tuple[np.ndarray, dict]:
    """forward-2 intersect backward-2 around the sugar seeds and MN9."""
    fwd_order, fwd_off = build_adjacency(pre, n)
    bwd_order, bwd_off = build_adjacency(post, n)

    f1 = np.union1d(seed_index, neighbours(seed_index, fwd_order, fwd_off, post))
    f2 = np.union1d(f1, neighbours(f1, fwd_order, fwd_off, post))

    one = np.array([mn9_index], dtype=np.int64)
    b1 = np.union1d(one, neighbours(one, bwd_order, bwd_off, pre))
    b2 = np.union1d(b1, neighbours(b1, bwd_order, bwd_off, pre))

    core = np.intersect1d(f2, b2)
    added = np.setdiff1d(seed_index, core)
    stats = {
        "forward1": int(f1.size),
        "forward2": int(f2.size),
        "backward1": int(b1.size),
        "backward2": int(b2.size),
        "measured_core": int(core.size),
        "added_seeds": [int(x) for x in added],
    }
    # Keep every seed so that all 21 receive the Poisson drive (documented).
    core = np.union1d(core, seed_index)
    stats["core"] = int(core.size)
    return core, stats


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------
def extract(data_dir: Path) -> dict:
    t0 = time.time()
    ids = load_neuron_ids(data_dir)
    n = ids.size
    pre, post, exc, con = load_edges(data_dir)
    print(f"edges: {pre.size:,}   neurons: {n:,}   load {time.time() - t0:.1f}s")

    id_to_index = {int(v): i for i, v in enumerate(ids)}
    missing = [s for s in SUGAR_GRNS if s not in id_to_index]
    if missing:
        raise SystemExit(f"sugar GRNs missing from the 630 list: {missing}")
    if MN9_ID not in id_to_index:
        raise SystemExit(f"MN9 ({MN9_ID}) missing from the 630 list")

    seed_index = np.array([id_to_index[s] for s in SUGAR_GRNS], dtype=np.int64)
    mn9_index = id_to_index[MN9_ID]

    core, stats = build_core(pre, post, n, seed_index, mn9_index)
    print(f"core: {stats['measured_core']:,} measured (F2 {stats['forward2']:,} / "
          f"B2 {stats['backward2']:,}) + {len(stats['added_seeds'])} seed -> {stats['core']:,}")

    core_mask = np.zeros(n, dtype=bool)
    core_mask[core] = True
    keep = core_mask[pre] & core_mask[post]
    core_pre_global = pre[keep]
    core_post_global = post[keep]
    weight = (con[keep] * exc[keep]).astype(np.float32) * np.float32(W_SYN_MV)
    nonzero = weight != 0
    if not nonzero.all():
        core_pre_global = core_pre_global[nonzero]
        core_post_global = core_post_global[nonzero]
        weight = weight[nonzero]
    print(f"synapses: {weight.size:,} (dropped {int((~nonzero).sum()):,} zero-weight)")

    # populations
    sez_ids = load_sez_ids(data_dir)
    sez_local = np.array([id_to_index[x] for x in sez_ids if x in id_to_index], dtype=np.int64)
    population = np.full(core.size, POP_OTHER, dtype=np.uint16)
    population[np.isin(core, sez_local)] = POP_SEZ
    population[np.isin(core, seed_index)] = POP_SUGAR_GRN
    population[core == mn9_index] = POP_MN9
    if population[core == mn9_index][0] != POP_MN9:
        raise SystemExit("MN9 population assignment failed")

    sel = np.argsort(core)
    core = core[sel]
    population = population[sel]
    local = np.full(n, -1, dtype=np.int64)
    local[core] = np.arange(core.size)
    core_pre = local[core_pre_global]
    core_post = local[core_post_global]

    # group populations, then ids; sort synapses by (pre, post)
    order = np.lexsort((ids[core], population))
    remap = np.empty(core.size, dtype=np.int64)
    remap[order] = np.arange(core.size)
    core = core[order]
    population = population[order]
    core_pre = remap[core_pre]
    core_post = remap[core_post]
    syn = np.lexsort((core_post, core_pre))
    core_pre = core_pre[syn].astype(np.uint32)
    core_post = core_post[syn].astype(np.uint32)
    weight = weight[syn].astype(np.float32)

    counts = np.bincount(population, minlength=len(POPULATION_NAMES))
    print("populations: " + ", ".join(f"{name}={int(c)}" for name, c in zip(POPULATION_NAMES, counts)))

    return {
        "ids": ids,
        "flywire_ids": ids[core],
        "population": population,
        "pre": core_pre,
        "post": core_post,
        "weight": weight,
        "seed_local": np.flatnonzero(population == POP_SUGAR_GRN),
        "mn9_local": int(np.flatnonzero(population == POP_MN9)[0]),
        "stats": stats,
        "counts": counts,
    }


def load_sez_ids(data_dir: Path) -> list[int]:
    import pickle

    with open(data_dir / SEZ_FILE, "rb") as fh:
        table = pickle.load(fh)
    ids: set[int] = set()
    for values in table.values():
        ids.update(int(x) for x in values)
    return sorted(ids)


# --------------------------------------------------------------------------
# binary + manifest
# --------------------------------------------------------------------------
HEADER = struct.Struct("<4sIIIII")


def write_circuit(path: Path, flywire_ids: np.ndarray, population: np.ndarray,
                  pre: np.ndarray, post: np.ndarray, weight: np.ndarray) -> int:
    header = HEADER.pack(MAGIC, FORMAT_VERSION, flywire_ids.size, pre.size,
                         len(POPULATION_NAMES), 0)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(np.ascontiguousarray(flywire_ids, dtype="<u8").tobytes())
        fh.write(np.ascontiguousarray(population, dtype="<u2").tobytes())
        fh.write(np.ascontiguousarray(pre, dtype="<u4").tobytes())
        fh.write(np.ascontiguousarray(post, dtype="<u4").tobytes())
        fh.write(np.ascontiguousarray(weight, dtype="<f4").tobytes())
    return path.stat().st_size


def write_manifest(path: Path, circuit: dict, validation: dict) -> None:
    counts = circuit["counts"]
    manifest = {
        "schema": SCHEMA,
        "source": SOURCE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "extraction": {
            "seeds": ["sugar_grn", "mn9"],
            "rule": "forward2_intersect_backward2",
            "hops": 2,
        },
        "neuron_count": int(circuit["flywire_ids"].size),
        "synapse_count": int(circuit["pre"].size),
        "populations": [
            {"index": i, "name": name, "count": int(counts[i])}
            for i, name in enumerate(POPULATION_NAMES)
        ],
        "validation": {
            "mn9_mean_rate_hz": round(float(validation["mn9_mean_rate_hz"]), 3),
            "mn9_rate_corr": round(float(validation["mn9_rate_corr"]), 4),
            "duration_s": float(validation["duration_s"]),
            "drive_hz": float(validation["drive_hz"]),
        },
    }
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------
def simulate(pre: np.ndarray, post: np.ndarray, weight: np.ndarray,
             seed_local: np.ndarray, mn9_local: int, n: int,
             duration_s: float = DEFAULT_DURATION_S,
             dt_ms: float = DEFAULT_DT_MS,
             drive_hz: float = R_POI_HZ,
             seed: int = 0) -> dict:
    """Run the subcircuit with the model.py LIF parameters.

    Returns total spike counts per neuron and the MN9 spike times in seconds.
    """
    steps = int(round(duration_s * 1000.0 / dt_ms))
    delay_steps = max(1, int(round(T_DELAY_MS / dt_ms)))
    refractory_steps = max(1, int(round(T_REFRACTORY_MS / dt_ms)))

    order = np.argsort(pre, kind="stable")
    post_sorted = post[order].astype(np.int64)
    weight_sorted = weight[order].astype(np.float32)
    offsets = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=n))))

    v = np.full(n, V_REST_MV, dtype=np.float32)
    g = np.zeros(n, dtype=np.float32)
    refractory = np.zeros(n, dtype=np.int16)
    # model.py gives Poisson targets no refractory period (poi(): neu[i].rfc = 0)
    refractory_length = np.full(n, refractory_steps, dtype=np.int16)
    refractory_length[seed_local] = 0
    delay_buffer = np.zeros((delay_steps + 1, n), dtype=np.float32)

    decay_g = np.float32(np.exp(-dt_ms / TAU_MS))
    decay_v = np.float32(np.exp(-dt_ms / T_MEMBRANE_MS))
    p_drive = drive_hz * dt_ms / 1000.0
    input_weight = np.float32(W_SYN_MV * F_POI)

    rng = np.random.default_rng(seed)
    spike_counts = np.zeros(n, dtype=np.int64)
    mn9_times: list[float] = []

    for step in range(steps):
        slot = step % (delay_steps + 1)
        g += delay_buffer[slot]
        delay_buffer[slot] = 0.0

        active = refractory <= 0
        g[active] *= decay_g
        v[active] = V_REST_MV + g[active] + (v[active] - V_REST_MV - g[active]) * decay_v

        events = rng.poisson(p_drive, size=seed_local.size)
        if events.any():
            v[seed_local] += events.astype(np.float32) * input_weight

        fired = (v > V_THRESH_MV) & (refractory <= 0)
        if fired.any():
            idx = np.flatnonzero(fired)
            starts = offsets[idx]
            lengths = offsets[idx + 1] - starts
            total = int(lengths.sum())
            if total:
                repeated = np.repeat(starts, lengths)
                offsets_in_block = np.arange(total) - np.repeat(np.cumsum(lengths) - lengths, lengths)
                position = repeated + offsets_in_block
                increments = np.bincount(post_sorted[position], weights=weight_sorted[position],
                                         minlength=n).astype(np.float32)
                delay_buffer[(step + delay_steps) % (delay_steps + 1)] += increments
            v[idx] = V_RESET_MV
            g[idx] = 0.0
            refractory[idx] = refractory_length[idx]
            np.add.at(spike_counts, idx, 1)
            if fired[mn9_local]:
                mn9_times.append(step * dt_ms / 1000.0)

        refractory -= (refractory > 0)

    return {"spike_counts": spike_counts, "mn9_times": np.asarray(mn9_times, dtype=np.float64)}


def binned_rate(times: np.ndarray, duration_s: float, bin_ms: float = BIN_MS) -> np.ndarray:
    n_bins = int(round(duration_s * 1000.0 / bin_ms))
    counts, _ = np.histogram(times, bins=n_bins, range=(0.0, duration_s))
    return counts * (1000.0 / bin_ms)


def load_reference_rate(path: Path, duration_s: float = DEFAULT_DURATION_S,
                        bin_ms: float = BIN_MS) -> np.ndarray:
    """Resample the 50 ms reference trace onto ``bin_ms`` windows."""
    df = pd.read_csv(path)
    times = df["time_s"].to_numpy(dtype=np.float64)
    rate = df["rate_hz"].to_numpy(dtype=np.float64)
    n_bins = int(round(duration_s * 1000.0 / bin_ms))
    index = np.minimum((times * 1000.0 // bin_ms).astype(np.int64), n_bins - 1)
    sums = np.bincount(index, weights=rate, minlength=n_bins)
    counts = np.bincount(index, minlength=n_bins)
    return sums / np.maximum(counts, 1)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size != b.size or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def validate_run(circuit: dict, reference: np.ndarray, trials: int,
                 duration_s: float, dt_ms: float, drive_hz: float) -> dict:
    """Simulate the circuit and compare MN9 with the full-brain reference."""
    n = circuit["flywire_ids"].size
    histograms = []
    per_trial = []
    for trial in range(trials):
        result = simulate(circuit["pre"], circuit["post"], circuit["weight"],
                          circuit["seed_local"], circuit["mn9_local"], n,
                          duration_s=duration_s, dt_ms=dt_ms, drive_hz=drive_hz,
                          seed=trial + 1)
        hist = binned_rate(result["mn9_times"], duration_s)
        histograms.append(hist)
        per_trial.append({
            "trial": trial + 1,
            "spikes": int(result["mn9_times"].size),
            "mean_hz": float(result["mn9_times"].size / duration_s),
            "max_bin_hz": float(hist.max()),
            "corr": pearson(hist, reference),
            "active_neurons": int((result["spike_counts"] > 0).sum()),
        })
    mean_hist = np.mean(histograms, axis=0)
    return {
        "mn9_mean_rate_hz": float(mean_hist.mean()),
        "mn9_rate_corr": pearson(mean_hist, reference),
        "mn9_max_bin_hz": float(mean_hist.max()),
        "mn9_spikes_mean": float(np.mean([t["spikes"] for t in per_trial])),
        "duration_s": duration_s,
        "drive_hz": drive_hz,
        "dt_ms": dt_ms,
        "trials": per_trial,
    }


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True,
                        help="folder with the Shiu et al. 630 connectome files")
    parser.add_argument("--out-dir", required=True,
                        help="folder for circuit_v1.bytes and circuit_manifest.json")
    parser.add_argument("--reference-csv", required=True,
                        help="full-brain MN9 rate trace (neural/data/mn9_rate.csv)")
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    parser.add_argument("--dt-ms", type=float, default=DEFAULT_DT_MS)
    parser.add_argument("--drive-hz", type=float, default=R_POI_HZ)
    parser.add_argument("--no-validate", action="store_true",
                        help="write files without the 10 s simulation")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    circuit = extract(data_dir)
    n = circuit["flywire_ids"].size
    s = circuit["pre"].size
    binary_path = out_dir / "circuit_v1.bytes"
    size = write_circuit(binary_path, circuit["flywire_ids"], circuit["population"],
                         circuit["pre"], circuit["post"], circuit["weight"])
    expected = HEADER.size + 8 * n + 2 * n + 4 * s + 4 * s + 4 * s
    if size != expected:
        raise SystemExit(f"binary size {size} != expected {expected}")
    print(f"wrote {binary_path} ({size:,} bytes)")

    if args.no_validate:
        validation = {"mn9_mean_rate_hz": 0.0, "mn9_rate_corr": 0.0,
                      "duration_s": args.duration, "drive_hz": args.drive_hz}
    else:
        reference = load_reference_rate(Path(args.reference_csv), args.duration)
        print(f"reference: mean {reference.mean():.1f} Hz, max {reference.max():.0f} Hz, "
              f"{reference.size} bins of {BIN_MS:.0f} ms")
        t0 = time.time()
        validation = validate_run(circuit, reference, args.trials, args.duration,
                                  args.dt_ms, args.drive_hz)
        print(f"simulated {args.trials} x {args.duration:.0f}s at dt={args.dt_ms} ms "
              f"in {time.time() - t0:.1f}s")
        for trial in validation["trials"]:
            print(f"  trial {trial['trial']}: MN9 {trial['mean_hz']:.1f} Hz, "
                  f"{trial['spikes']} spikes, max bin {trial['max_bin_hz']:.0f} Hz, "
                  f"r={trial['corr']:+.3f}, active {trial['active_neurons']}")
        ratio = validation["mn9_mean_rate_hz"] / reference.mean()
        print(f"MN9: mean {validation['mn9_mean_rate_hz']:.1f} Hz ({ratio:.2f}x reference), "
              f"max bin {validation['mn9_max_bin_hz']:.0f} Hz, "
              f"r={validation['mn9_rate_corr']:+.3f}")
        if ratio < 0.2:
            print("WARNING: MN9 is nearly silent")
        if ratio > 3.0:
            print("WARNING: MN9 is more than 3x the reference")

    manifest_path = out_dir / "circuit_manifest.json"
    write_manifest(manifest_path, circuit, validation)
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
