#!/usr/bin/env python3
"""Summarize pilot session logs.

Usage:
    python scripts/summarize_sessions.py [SESSIONS_DIR]

Reads SessionLogger CSV files and prints a Markdown table plus the event
sequence for each session. Questionnaire responses live in the external
survey export; link them by participant ID and condition.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path


def load(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Empathy_Sim/Builds/Pilot/Sessions")
    files = sorted(root.glob("*.csv"))
    if not files:
        print(f"No session CSV files in {root}")
        return 1

    rows = []
    for path in files:
        events = load(path)
        if not events:
            continue
        participant = events[0].get("participant_id", "?")
        condition = events[0].get("condition", "?")
        counts = Counter(event.get("event", "") for event in events)
        start = events[0].get("timestamp_iso", "")
        elapsed = [int(event["elapsed_ms"]) for event in events if event.get("elapsed_ms", "").isdigit()]
        duration = (max(elapsed) / 1000.0) if elapsed else 0.0
        interaction = 0.0
        for event in events:
            if event.get("event") == "interaction_end":
                detail = event.get("detail", "")
                if "duration_s=" in detail:
                    try:
                        interaction = float(detail.split("duration_s=")[1].replace(",", "."))
                    except ValueError:
                        pass
        rows.append({
            "file": path.name,
            "participant": participant,
            "study_mode": events[0].get("study_mode", "?"),
            "condition": condition,
            "behavior_source": events[0].get("behavior_source", "?"),
            "circuit_id": events[0].get("circuit_id", events[0].get("timeline_id", "?")),
            "start": start,
            "duration_s": duration,
            "interaction_s": interaction,
            "crawl": counts.get("crawl", 0),
            "rescue": counts.get("rescue", 0),
            "swat": counts.get("swat_contact", 0),
            "questionnaire": "yes" if counts.get("questionnaire_done", 0) else "no",
            "closed": "yes" if counts.get("session_end", 0) else "no",
        })

    print("| File | Participant | Mode | Condition | Behaviour | Circuit | Start (UTC) | Total s | Interaction s | Crawl | Rescue | Swat | Questionnaire | Closed |")
    print("|---|---|---|---|---|---|---|---:|---:|---:|---:|---|---|")
    for row in rows:
        print(
            f"| {row['file']} | {row['participant']} | {row['study_mode']} | {row['condition']} | "
            f"{row['behavior_source']} | {row['circuit_id']} | {row['start']} | "
            f"{row['duration_s']:.0f} | {row['interaction_s']:.1f} | {row['crawl']} | "
            f"{row['rescue']} | {row['swat']} | {row['questionnaire']} | {row['closed']} |"
        )

    print("\nEvent sequences:")
    for path in files:
        events = load(path)
        names = [event.get("event", "") for event in events]
        print(f"- {path.name}: " + " -> ".join(names))

    return 0


if __name__ == "__main__":
    sys.exit(main())
