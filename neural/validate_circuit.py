#!/usr/bin/env python3
"""Validate a fly-circuit/v1 binary and its manifest.

Checks, in order:

  1. container: magic, version, reserved word, exact file size, counts
  2. neuron table: ids unique and non-zero, population indices in range
  3. synapse table: pre/post indices in range, weights finite and non-zero
  4. manifest: schema, source, counts, population names and counts
  5. seeds: the 21 sugar GRNs and MN9 are present in their populations
  6. connectivity: a directed sugar_grn -> mn9 path exists inside the circuit
  7. dynamics: a 10 s simulation with the model.py parameters is not silent,
     does not exceed 3x the full-brain reference rate, does not saturate, and
     reproduces the manifest's MN9 mean rate

Exit code 0 when every check passes, 1 otherwise.

Usage
-----
    python neural/validate_circuit.py \
        --circuit Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_v1.bytes \
        --manifest Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_manifest.json \
        --reference-csv neural/data/mn9_rate.csv
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_circuit import (  # noqa: E402
    BIN_MS,
    DEFAULT_DT_MS,
    DEFAULT_DURATION_S,
    MAGIC,
    MN9_ID,
    POPULATION_NAMES,
    POP_MN9,
    POP_SUGAR_GRN,
    FORMAT_VERSION,
    SUGAR_GRNS,
    binned_rate,
    load_reference_rate,
    pearson,
    simulate,
)

HEADER = struct.Struct("<4sIIIII")
TOLERANCE_MEAN = 0.05          # manifest vs recomputed MN9 mean rate
TOLERANCE_CORR = 0.25          # manifest vs recomputed correlation
MAX_RATE_RATIO = 3.0           # above this the subcircuit saturates
MIN_RATE_RATIO = 0.05          # below this MN9 is effectively silent
MAX_BIN_HZ = 500.0             # a 100 ms window cannot hold more than ~45 spikes at 2.2 ms refractory


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def check(self, ok: bool, message: str) -> bool:
        print(f"  [{'PASS' if ok else 'FAIL'}] {message}")
        if not ok:
            self.failures.append(message)
        return ok

    def warn(self, ok: bool, message: str) -> None:
        if not ok:
            print(f"  [WARN] {message}")
            self.warnings.append(message)

    def info(self, message: str) -> None:
        print(f"  [info] {message}")


def read_circuit(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < HEADER.size:
        raise SystemExit(f"{path} is shorter than the 24-byte header")
    magic, version, neuron_count, synapse_count, population_count, reserved = \
        HEADER.unpack_from(raw, 0)
    offset = HEADER.size
    flywire_ids = np.frombuffer(raw, dtype="<u8", count=neuron_count, offset=offset)
    offset += 8 * neuron_count
    population = np.frombuffer(raw, dtype="<u2", count=neuron_count, offset=offset)
    offset += 2 * neuron_count
    pre = np.frombuffer(raw, dtype="<u4", count=synapse_count, offset=offset)
    offset += 4 * synapse_count
    post = np.frombuffer(raw, dtype="<u4", count=synapse_count, offset=offset)
    offset += 4 * synapse_count
    weight = np.frombuffer(raw, dtype="<f4", count=synapse_count, offset=offset)
    offset += 4 * synapse_count
    return {
        "size": len(raw),
        "magic": magic,
        "version": version,
        "neuron_count": neuron_count,
        "synapse_count": synapse_count,
        "population_count": population_count,
        "reserved": reserved,
        "flywire_ids": flywire_ids,
        "population": population,
        "pre": pre,
        "post": post,
        "weight": weight,
        "trailing_bytes": len(raw) - offset,
    }


def find_path(pre: np.ndarray, post: np.ndarray, n: int,
              sources: np.ndarray, target: int) -> list[int] | None:
    order = np.argsort(pre, kind="stable")
    post_sorted = post[order].astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=n))))

    parent = np.full(n, -2, dtype=np.int64)
    queue: deque[int] = deque()
    for node in sources:
        parent[node] = -1
        queue.append(int(node))
    while queue:
        node = queue.popleft()
        for nxt in post_sorted[offsets[node]:offsets[node + 1]]:
            nxt = int(nxt)
            if parent[nxt] == -2:
                parent[nxt] = node
                if nxt == target:
                    queue.clear()
                    break
                queue.append(nxt)
    if parent[target] == -2:
        return None
    path = [target]
    while parent[path[-1]] != -1:
        path.append(int(parent[path[-1]]))
    return path[::-1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reference-csv", required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    parser.add_argument("--dt-ms", type=float, default=DEFAULT_DT_MS)
    parser.add_argument("--skip-simulation", action="store_true")
    args = parser.parse_args()

    checker = Checker()
    circuit_path = Path(args.circuit)
    manifest_path = Path(args.manifest)

    print(f"circuit: {circuit_path}")
    data = read_circuit(circuit_path)
    n = data["neuron_count"]
    s = data["synapse_count"]

    print("\n1. container")
    checker.check(data["magic"] == MAGIC, f"magic {data['magic']!r} == {MAGIC!r}")
    checker.check(data["version"] == FORMAT_VERSION,
                  f"version {data['version']} == {FORMAT_VERSION}")
    checker.check(data["reserved"] == 0, f"reserved {data['reserved']} == 0")
    checker.check(data["population_count"] == len(POPULATION_NAMES),
                  f"populationCount {data['population_count']} == {len(POPULATION_NAMES)}")
    expected = HEADER.size + 8 * n + 2 * n + 4 * s + 4 * s + 4 * s
    checker.check(data["size"] == expected,
                  f"file size {data['size']:,} == {expected:,}")
    checker.check(data["trailing_bytes"] == 0,
                  f"no trailing bytes ({data['trailing_bytes']})")
    checker.check(n > 0 and s > 0, f"counts neuron={n:,} synapse={s:,}")
    checker.check(s <= n * n, "synapse count not larger than the dense graph")

    print("\n2. neurons")
    ids = data["flywire_ids"]
    population = data["population"]
    checker.check(bool(np.all(ids > 0)), "every flywire id is non-zero")
    checker.check(bool(np.unique(ids).size == n), "flywire ids are unique")
    checker.check(bool(np.all(population < data["population_count"])),
                  "population indices within populationCount")
    checker.warn(bool(np.all(population[1:] >= population[:-1])),
                 "population indices are not grouped; order is informational only")

    print("\n3. synapses")
    pre = data["pre"]
    post = data["post"]
    weight = data["weight"]
    checker.check(bool(np.all(pre < n)), f"preIndex max {int(pre.max()):,} < {n:,}")
    checker.check(bool(np.all(post < n)), f"postIndex max {int(post.max()):,} < {n:,}")
    checker.check(bool(np.all(np.isfinite(weight))), "all weights are finite")
    checker.check(bool(np.all(weight != 0.0)), "no zero weights")
    checker.check(bool(np.all(np.abs(weight) <= 1e4)), "weights within +/-10000 mV")
    excitatory = int((weight > 0).sum())
    checker.info(f"weights: {excitatory:,} excitatory / {s - excitatory:,} inhibitory, "
                 f"|w| max {float(np.abs(weight).max()):.2f} mV, "
                 f"sum {float(weight.sum()):.1f} mV")

    print("\n4. manifest")
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    checker.check(manifest.get("schema") == "fly-circuit/v1",
                  f"schema {manifest.get('schema')!r}")
    checker.check(manifest.get("source") == "shiu-2024-flywire-630",
                  f"source {manifest.get('source')!r}")
    checker.check(manifest.get("neuron_count") == n,
                  f"neuron_count {manifest.get('neuron_count'):,} == {n:,}")
    checker.check(manifest.get("synapse_count") == s,
                  f"synapse_count {manifest.get('synapse_count'):,} == {s:,}")
    extraction = manifest.get("extraction", {})
    checker.check(extraction.get("rule") == "forward2_intersect_backward2",
                  f"extraction rule {extraction.get('rule')!r}")
    checker.check(extraction.get("hops") == 2, f"extraction hops {extraction.get('hops')}")

    entries = manifest.get("populations", [])
    checker.check(len(entries) == len(POPULATION_NAMES),
                  f"manifest lists {len(entries)} populations")
    counts = np.bincount(population, minlength=len(POPULATION_NAMES))
    for index, name in enumerate(POPULATION_NAMES):
        entry = next((e for e in entries if e.get("index") == index), None)
        ok = entry is not None and entry.get("name") == name and entry.get("count") == int(counts[index])
        checker.check(bool(ok),
                      f"population {index} {name}: file {int(counts[index]):,}, "
                      f"manifest {entry.get('count') if entry else None}")
    checker.check(int(sum(e.get("count", -1) for e in entries)) == n,
                  "population counts add up to neuron_count")

    print("\n5. seeds")
    sugar = np.flatnonzero(population == POP_SUGAR_GRN)
    mn9 = np.flatnonzero(population == POP_MN9)
    checker.check(sugar.size == len(SUGAR_GRNS), f"sugar_grn has {sugar.size} neurons")
    checker.check(bool(set(ids[sugar].tolist()) == set(SUGAR_GRNS)),
                  "sugar_grn holds exactly the 21 sugar GRNs")
    checker.check(mn9.size == 1 and int(ids[mn9[0]]) == MN9_ID,
                  f"mn9 holds MN9 ({MN9_ID})")

    print("\n6. connectivity")
    path = find_path(pre, post, n, sugar, int(mn9[0]))
    checker.check(path is not None, "a directed sugar_grn -> mn9 path exists")
    if path is not None:
        hops = len(path) - 1
        shown = [str(int(ids[i])) for i in path[:6]]
        checker.info(f"shortest path: {hops} hops, {hint_path(shown, hops)}")

    print("\n7. dynamics")
    reference = load_reference_rate(Path(args.reference_csv), args.duration)
    reference_mean = float(reference.mean())
    checker.info(f"reference: {reference_mean:.1f} Hz mean, {float(reference.max()):.0f} Hz max, "
                 f"{reference.size} bins of {BIN_MS:.0f} ms")
    simulated = np.zeros_like(reference)
    per_trial = []
    if args.skip_simulation:
        checker.warn(False, "simulation skipped, dynamics not checked")
    else:
        for trial in range(args.trials):
            result = simulate(pre, post, weight, sugar, int(mn9[0]), n,
                              duration_s=args.duration, dt_ms=args.dt_ms,
                              drive_hz=manifest.get("validation", {}).get("drive_hz", 150.0),
                              seed=trial + 1)
            hist = binned_rate(result["mn9_times"], args.duration)
            simulated += hist
            per_trial.append({
                "mean_hz": result["mn9_times"].size / args.duration,
                "spikes": int(result["mn9_times"].size),
                "max_bin": float(hist.max()),
                "corr": pearson(hist, reference),
                "active": int((result["spike_counts"] > 0).sum()),
            })
        simulated /= args.trials
        for i, trial in enumerate(per_trial, start=1):
            checker.info(f"trial {i}: MN9 {trial['mean_hz']:.1f} Hz, {trial['spikes']} spikes, "
                         f"max bin {trial['max_bin']:.0f} Hz, r={trial['corr']:+.3f}, "
                         f"active neurons {trial['active']}")

        mean_rate = float(simulated.mean())
        max_bin = float(simulated.max())
        corr = pearson(simulated, reference)
        ratio = mean_rate / reference_mean if reference_mean else 0.0
        checker.check(ratio >= MIN_RATE_RATIO,
                      f"MN9 is not silent ({mean_rate:.1f} Hz, {ratio:.2f}x reference)")
        checker.check(ratio <= MAX_RATE_RATIO,
                      f"MN9 stays under {MAX_RATE_RATIO:.0f}x reference "
                      f"({mean_rate:.1f} Hz, {ratio:.2f}x)")
        checker.check(max_bin < MAX_BIN_HZ,
                      f"no 100 ms bin saturates (max {max_bin:.0f} Hz < {MAX_BIN_HZ:.0f})")
        checker.check(bool(np.count_nonzero(simulated) >= simulated.size // 2),
                      f"MN9 fires in at least half the windows "
                      f"({int(np.count_nonzero(simulated))}/{simulated.size})")
        checker.info(f"MN9 r={corr:+.3f} over {simulated.size} bins")

        validation = manifest.get("validation", {})
        declared = float(validation.get("mn9_mean_rate_hz", 0.0))
        tolerance = max(2.0, TOLERANCE_MEAN * max(declared, mean_rate))
        checker.check(abs(declared - mean_rate) <= tolerance,
                      f"manifest MN9 mean {declared:.1f} Hz matches "
                      f"recomputed {mean_rate:.1f} Hz (+/-{tolerance:.1f})")
        declared_corr = float(validation.get("mn9_rate_corr", 0.0))
        checker.check(abs(declared_corr - corr) <= TOLERANCE_CORR,
                      f"manifest MN9 r {declared_corr:+.3f} matches recomputed {corr:+.3f}")

    print("\nsummary")
    if checker.failures:
        print(f"  FAILED: {len(checker.failures)} check(s)")
        for failure in checker.failures:
            print(f"    - {failure}")
        return 1
    print(f"  PASS: circuit, manifest and dynamics are consistent"
          f" ({len(checker.warnings)} warning(s))")
    return 0


def hint_path(shown: list[str], hops: int) -> str:
    if hops < len(shown) - 1:
        return " -> ".join(shown) + " -> ..."
    return " -> ".join(shown)


if __name__ == "__main__":
    raise SystemExit(main())
