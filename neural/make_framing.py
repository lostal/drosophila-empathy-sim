#!/usr/bin/env python3
"""Generate the two framing images used in the experiment.

Biological: a real MN9 spike raster or 10 s firing-rate trace from the
Shiu et al. output. Artificial: a stylised hand-authored animation-curve
editor. Both images use the same size, palette and typography so that only
the content differs between conditions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BACKGROUND = "#0b1118"
TEXT = "#e6edf7"
MUTED = "#8fa3b8"
CYAN = "#5ad1e6"
AMBER = "#f2b35c"
PINK = "#e07bb5"
GRID = "#1c2a38"


def style(fig, ax):
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
    ax.title.set_color(TEXT)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def raster(trials_csv: Path, out_png: Path, n_trials: int) -> None:
    df = pd.read_csv(trials_csv)
    chosen = sorted(df["trial"].unique())[:n_trials]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    style(fig, ax)

    for row, trial in enumerate(chosen):
        times = df[df["trial"] == trial]["spike_time_s"].to_numpy()
        ax.vlines(times, row + 0.15, row + 0.85, color=CYAN, linewidth=0.9, alpha=0.9)

    max_time = max(1.0, float(df["spike_time_s"].max()))
    ax.set_xlim(0.0, max_time)
    ax.set_ylim(-0.3, len(chosen) - 1 + 1.1)
    ax.set_yticks(range(len(chosen)))
    ax.set_yticklabels([f"trial {t + 1}" for t in chosen])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("trial")
    fig.text(0.01, 0.965, "MN9 motor neuron activity", fontsize=13, fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(
        0.01, 0.905, "Shiu et al. (2024) · sugar stimulation · connectome-based LIF model",
        fontsize=8.5, color=MUTED, ha="left", va="top",
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.16)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    print(f"wrote: {out_png}")


def curves(out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    style(fig, ax)

    t = np.linspace(0, 1, 200)
    position = 0.55 * np.sin(2 * np.pi * t * 1.2) + 0.15
    rotation = 0.35 * np.sin(2 * np.pi * t * 0.8 + 1.1) - 0.15
    wing = 0.18 * np.sin(2 * np.pi * t * 6.0) + 0.55

    ax.plot(t, position, color=CYAN, linewidth=2.2, label="position")
    ax.plot(t, rotation, color=AMBER, linewidth=2.2, label="rotation")
    ax.plot(t, wing, color=PINK, linewidth=2.2, label="wing")
    for curve, color in ((position, CYAN), (rotation, AMBER), (wing, PINK)):
        idx = np.linspace(0, len(t) - 1, 7).astype(int)
        ax.scatter(t[idx], curve[idx], s=34, color=color, edgecolors=BACKGROUND, linewidths=1.0, zorder=5)

    ax.axvline(0.62, color=MUTED, linewidth=1.0, linestyle="--", alpha=0.8)
    ax.text(0.625, 1.18, "playhead", color=MUTED, fontsize=8.5, va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.0, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    fig.text(0.01, 0.965, "Hand-authored animation curves", fontsize=13, fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(
        0.01, 0.905, "keyframes · position / rotation / wing · authored by the team",
        fontsize=8.5, color=MUTED, ha="left", va="top",
    )
    ax.legend(loc="lower right", facecolor=BACKGROUND, edgecolor=GRID, labelcolor=TEXT, fontsize=8, framealpha=0.9)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.16)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    print(f"wrote: {out_png}")


def rate_trace(rate_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(rate_csv)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    style(fig, ax)

    t = df["time_s"].to_numpy(dtype=float)
    rate = df["rate_hz"].to_numpy(dtype=float)
    ax.plot(t, rate, color=CYAN, linewidth=1.8)
    ax.fill_between(t, 0, rate, color=CYAN, alpha=0.16)
    ax.set_xlim(0.0, max(1.0, float(t.max())))
    ax.set_ylim(0.0, max(1.0, float(rate.max())) * 1.15)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("MN9 firing rate (Hz)")
    fig.text(0.01, 0.965, "MN9 motor neuron activity", fontsize=13, fontweight="bold", color=TEXT, ha="left", va="top")
    fig.text(
        0.01, 0.905, "3,536-neuron connectome subcircuit · 10 s sugar stimulation",
        fontsize=8.5, color=MUTED, ha="left", va="top",
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.84, bottom=0.16)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), dpi=150)
    plt.close(fig)
    print(f"wrote: {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials-csv", required=True)
    parser.add_argument("--rate-csv", default=None, help="If provided, plot the MN9 rate trace instead of a raster.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--trials", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.rate_csv:
        rate_trace(Path(args.rate_csv), out_dir / "mn9_raster.png")
    else:
        raster(Path(args.trials_csv), out_dir / "mn9_raster.png", args.trials)
    curves(out_dir / "animation_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
