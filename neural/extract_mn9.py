#!/usr/bin/env python3
"""Extract the MN9 proboscis motor neuron trace from the Shiu et al. example data.

The example parquet contains spike times for 30 trials of a 1 s sugar
stimulation. MN9 is the proboscis motor neuron used in the paper's example.
The script writes an averaged firing-rate trace and the raw per-trial spikes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MN9_ID = 720575940660219265


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--bin-ms", type=float, default=50.0)
    args = parser.parse_args()

    parquet = Path(args.parquet)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet, columns=["t", "trial", "flywire_id"])
    mn9 = df[df["flywire_id"] == MN9_ID].copy()
    if mn9.empty:
        raise SystemExit(f"MN9 ({MN9_ID}) not found in {parquet}")

    duration = float(df["t"].max())
    trials = sorted(mn9["trial"].unique())
    bin_s = args.bin_ms / 1000.0
    n_bins = int(np.ceil(duration / bin_s))

    counts = np.zeros(n_bins)
    for t in mn9["t"].to_numpy(dtype=float):
        idx = min(int(t / bin_s), n_bins - 1)
        counts[idx] += 1

    rate = counts / len(trials) / bin_s
    times = np.arange(n_bins) * bin_s + bin_s / 2.0

    rate_df = pd.DataFrame({
        "time_s": times,
        "rate_hz": rate,
        "spikes_mean": counts / len(trials),
    })
    rate_path = out_dir / "mn9_rate.csv"
    rate_df.to_csv(rate_path, index=False)

    spikes_path = out_dir / "mn9_trials.csv"
    mn9[["trial", "t"]].rename(columns={"t": "spike_time_s"}).to_csv(spikes_path, index=False)

    print(f"source: {parquet}")
    print(f"trials: {len(trials)}; duration: {duration:.3f} s; MN9 spikes: {len(mn9)}")
    print(f"rate: min {rate.min():.1f} Hz, mean {rate.mean():.1f} Hz, max {rate.max():.1f} Hz")
    print(f"wrote: {rate_path}")
    print(f"wrote: {spikes_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
