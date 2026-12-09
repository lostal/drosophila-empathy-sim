#!/usr/bin/env python3
"""Write the MN9 firing-rate trace of the exported subcircuit.

This is the trace used for the biological framing image: it comes from the same
`circuit_v1.bytes` asset that runs in the study, not from the whole-brain
simulation, so the image and the stimulus describe the same model.

Usage
-----
    python neural/make_subcircuit_rate.py \
        --circuit Empathy_Sim/Assets/Experiment/Resources/Neural/circuit_v1.bytes \
        --out neural/data/mn9_subcircuit_rate.csv
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_circuit import (  # noqa: E402
    BIN_MS,
    MN9_ID,
    R_POI_HZ,
    SUGAR_GRNS,
    binned_rate,
    simulate,
)


def load_circuit(path: Path):
    raw = path.read_bytes()
    magic, version, n, m, populations, reserved = struct.unpack_from("<4sIIIII", raw, 0)
    if magic != b"FLYC" or version != 1:
        raise SystemExit(f"not a fly-circuit/v1 file: {path}")

    offset = 24
    ids = np.frombuffer(raw, dtype="<u8", count=n, offset=offset)
    offset += 8 * n
    offset += 2 * n  # population index
    pre = np.frombuffer(raw, dtype="<u4", count=m, offset=offset)
    offset += 4 * m
    post = np.frombuffer(raw, dtype="<u4", count=m, offset=offset)
    offset += 4 * m
    weight = np.frombuffer(raw, dtype="<f4", count=m, offset=offset)
    return ids, pre, post, weight, n


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--circuit", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--drive-hz", type=float, default=R_POI_HZ)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    ids, pre, post, weight, n = load_circuit(Path(args.circuit))
    id_to_index = {int(v): i for i, v in enumerate(ids)}
    seeds = np.array([id_to_index[s] for s in SUGAR_GRNS], dtype=np.int64)
    mn9 = id_to_index[MN9_ID]

    result = simulate(
        pre, post, weight, seeds, mn9, n,
        duration_s=args.duration, dt_ms=0.1, drive_hz=args.drive_hz, seed=args.seed,
    )
    rate = binned_rate(result["mn9_times"], args.duration, BIN_MS)
    times = (np.arange(rate.size) + 0.5) * (BIN_MS / 1000.0)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        handle.write("time_s,rate_hz\n")
        for t, r in zip(times, rate):
            handle.write(f"{t:.4f},{r:.1f}\n")

    print(f"wrote: {out}")
    print(
        f"MN9 {rate.mean():.1f} Hz mean, {rate.max():.0f} Hz max "
        f"({len(result['mn9_times'])} spikes, {args.duration:.0f} s, "
        f"drive {args.drive_hz:.0f} Hz, seed {args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
