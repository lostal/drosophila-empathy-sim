#!/usr/bin/env python3
"""Turn the averaged MN9 rate into a Unity behaviour timeline.

The timeline is a 16 s loop: a short authored walk to the food, a 12 s
time-stretched MN9 segment, and a short authored walk-away. The neural model
determines the feeding/grooming envelope; the body animation remains authored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MN9_ID = 720575940660219265


def frame(t: float, x: float, z: float, yaw: float, state: str, rate: float, feeding: float) -> dict:
    return {
        "t": round(float(t), 4),
        "x": round(float(x), 4),
        "y": 0.03,
        "z": round(float(z), 4),
        "yaw": round(float(yaw), 2),
        "state": state,
        "mn9_rate_hz": round(float(rate), 2),
        "feeding": round(float(np.clip(feeding, 0.0, 1.0)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--neural-start", type=float, default=2.0)
    parser.add_argument("--neural-end", type=float, default=14.0)
    args = parser.parse_args()

    rate_csv = Path(args.rate_csv)
    df = pd.read_csv(rate_csv)
    rate = df["rate_hz"].to_numpy(dtype=float)
    if len(rate) < 2:
        raise SystemExit("rate trace is too short")

    # Robust normalisation: 5th-95th percentile, so one outlier bin does not
    # flatten the whole feeding envelope.
    lo, hi = np.percentile(rate, 5), np.percentile(rate, 95)
    if hi <= lo:
        hi = lo + 1.0
    feeding = np.clip((rate - lo) / (hi - lo), 0.0, 1.0)

    frames: list[dict] = [
        frame(0.0, 0.28, -0.38, -35.0, "walk", 0.0, 0.0),
        frame(1.0, 0.20, -0.26, -20.0, "walk", 0.0, 0.0),
    ]

    n = len(rate)
    span = args.neural_end - args.neural_start
    for i in range(n):
        t = args.neural_start + span * i / n
        f = float(feeding[i])
        r = float(rate[i])
        state = "feed" if f >= 0.55 else ("groom" if f >= 0.25 else "walk")
        x = 0.12 + 0.012 * np.sin(i * 0.7)
        z = -0.12 + 0.010 * np.cos(i * 0.9)
        yaw = -8.0 + 10.0 * np.sin(i * 0.5)
        frames.append(frame(t, x, z, yaw, state, r, f))

    frames.extend([
        frame(14.5, 0.12, -0.12, 10.0, "groom", 0.0, 0.0),
        frame(15.5, 0.08, -0.18, -5.0, "walk", 0.0, 0.0),
        frame(16.0, 0.04, -0.22, -15.0, "walk", 0.0, 0.0),
    ])

    payload = {
        "schema": "fly-behavior-timeline/v1",
        "source": "shiu-2024-sugarR-100Hz-MN9",
        "paper": "Shiu et al. (2024), Nature 634, 210-219",
        "model_version": "630",
        "dataset": "sugarR_100Hz (public example output)",
        "trial": "average of 30 trials",
        "time_unit": "s",
        "duration": args.duration,
        "time_stretch": round((args.neural_end - args.neural_start) / 1.0, 3),
        "neural_segment": [args.neural_start, args.neural_end],
        "feeding_threshold": 0.55,
        "groom_threshold": 0.25,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_file": rate_csv.name,
        "source_sha256": hashlib.sha256(rate_csv.read_bytes()).hexdigest(),
        "frames": frames,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote: {out_json}")
    print(f"frames: {len(frames)}; duration: {args.duration} s; time stretch: {payload['time_stretch']}x")
    print(f"feeding bins: {int(np.sum(feeding >= 0.55))}/{len(feeding)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
