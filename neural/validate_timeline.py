#!/usr/bin/env python3
"""Validate a fly behaviour timeline before it goes into Unity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VALID_STATES = {"walk", "groom", "feed"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    args = parser.parse_args()

    path = Path(args.json)
    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []

    if data.get("schema") != "fly-behavior-timeline/v1":
        errors.append("schema is not fly-behavior-timeline/v1")
    if not data.get("source"):
        errors.append("missing source")

    frames = data.get("frames") or []
    if len(frames) < 10:
        errors.append(f"too few frames: {len(frames)}")

    times = [float(f.get("t", -1)) for f in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        errors.append("times are not strictly increasing")

    duration = float(data.get("duration", 0))
    if times and abs(times[0]) > 1e-6:
        errors.append("first frame is not at t=0")
    if times and abs(times[-1] - duration) > 1e-3:
        errors.append(f"last frame {times[-1]} does not match duration {duration}")

    feed_count = 0
    non_feed_count = 0
    rates: list[float] = []
    feedings: list[float] = []
    for i, f in enumerate(frames):
        state = f.get("state")
        if state not in VALID_STATES:
            errors.append(f"frame {i}: invalid state {state!r}")
        feeding = float(f.get("feeding", -1))
        rate = float(f.get("mn9_rate_hz", -1))
        if not 0.0 <= feeding <= 1.0:
            errors.append(f"frame {i}: feeding out of range")
        if rate < 0:
            errors.append(f"frame {i}: negative MN9 rate")
        feed_count += state == "feed"
        non_feed_count += state != "feed"
        rates.append(rate)
        feedings.append(feeding)

    if feed_count == 0:
        errors.append("no 'feed' frames")
    if non_feed_count == 0:
        errors.append("no non-feeding frames")

    corr = float(np.corrcoef(rates, feedings)[0, 1]) if len(rates) > 2 else 0.0
    if corr < 0.5:
        errors.append(f"MN9 rate / feeding correlation too low: {corr:.2f}")

    print(f"file: {path}")
    print(f"source: {data.get('source')}")
    print(f"frames: {len(frames)}; duration: {duration} s; feed frames: {feed_count}")
    print(f"MN9 rate range: {min(rates):.1f}-{max(rates):.1f} Hz; r(rate, feeding) = {corr:.2f}")

    if errors:
        print("\nFAIL:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("\nOK: timeline is valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
