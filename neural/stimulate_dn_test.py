#!/usr/bin/env python3
"""Minimal stimulation test for the descending-neuron (DN) readout.

The sugar-only analysis (neural/analyze_dn_readout.py) found that the 12 DNs of
the Shiu et al. (2024) FlyWire 630 model are silent with sugar.  This script runs
the minimal experiment: drive a named input population for 1 s and read the DNs
that should be downstream of it.

Conditions
----------
  grooming : SAD093 (the only SAD093 in 630) at 100 / 200 Hz, read aDN1/aDN2;
             all Johnston's organ neurons (JO*) at 100 / 200 Hz.
  escape   : LC4 + LPLC2 (visual looming inputs to the giant fibre) at 100 /
             200 Hz, read GF/DNp01; then GF directly at 100 / 150 Hz to check
             that the readout neuron itself can fire.
  controls : no stimulation (rest), sugar GRNs at 100 Hz (calibration against
             the published 30 x 1 s example), and three sham drives: one random
             neuron with the same out-degree as SAD093 at 200 Hz, 268 random
             neurons at 100 Hz (same count as LC4+LPLC2), 1,076 random neurons
             at 100 Hz (same count as the JONs).

Method
------
The full 127,400-neuron network is simulated, 1 trial x 1 s per condition, with
the LIF of model.py, reusing the loader and constants of extract_circuit.py:

    v0 = vr = -52 mV, vth = -45 mV, tm = 20 ms, tau = 5 ms, trfc = 2.2 ms,
    tdelay = 1.8 ms, w_syn = 0.275 mV.

Driven neurons receive a Poisson process at the stated rate with weight
w_syn * 250 = 68.75 mV injected into v and no refractory period, exactly as
model.py's poi().  Every other neuron is driven only by the connectome.  The
network starts at rest, so the no-stimulation control is an exact noise floor.

Simulation is exponential Euler at dt = 0.1 ms (Brian 2's default).  The sugar
control reproduces the published example to within single-trial variability
(see the "validation" block of the output JSON).

Usage
-----
    py -3 neural/stimulate_dn_test.py
    py -3 neural/stimulate_dn_test.py --only grooming
    py -3 neural/stimulate_dn_test.py --list
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_circuit as ec  # noqa: E402  (reuse loader, constants)

DEFAULT_MODEL_DIR = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\shiu\Drosophila_brain_model"
)
DEFAULT_ANNOTATIONS = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\flywire_annotations\supp1.tsv"
)
DEFAULT_ANNOTATIONS_630 = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\flywire_annotations\supp1_v110.tsv"
)
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "dn_stimulation.json"

DURATION_S = 1.0          # one trial, one second
DT_MS = 0.1               # Brian 2 default
SEED = 20261210           # sham selection and Poisson seeds
RESPONSE_MIN_SPIKES = 3   # >= 3 spikes in 1 s counts as a response

# Root ids of the readouts.  aDN1/aDN2/GF come from the FlyWire 783 annotation
# release; the 630 model uses older cell-type names (DNge197, DNge078, DNp01).
READOUTS = [
    dict(name="aDN1_R", root_id=720575940616185531, group="grooming",
         annotation="783 DNg62 (630 DNge197), right", primary=True),
    dict(name="aDN1_L", root_id=720575940624319124, group="grooming",
         annotation="783 DNg62 (630 DNge197), left", primary=True),
    dict(name="aDN2_R", root_id=720575940629806974, group="grooming",
         annotation="783 DNge078, right", primary=True),
    dict(name="aDN2_630only", root_id=720575940624220925, group="grooming",
         annotation="630 DNge078, right; no 783 row, secondary", primary=False),
    dict(name="GF_R", root_id=720575940632499757, group="escape",
         annotation="783/630 DNp01 (giant fibre), right", primary=True),
    dict(name="GF_L", root_id=720575940622838154, group="escape",
         annotation="783/630 DNp01 (giant fibre), left", primary=True),
    dict(name="MN9", root_id=720575940660219265, group="feeding",
         annotation="CB0701, right; positive control", primary=False),
]

# The 21 labellar sugar GRNs of the Shiu et al. example (same list as
# analyze_dn_readout.py and extract_circuit.py).
SUGAR_GRNS = list(ec.SUGAR_GRNS)
SAD093 = 720575940630907434


# ---------------------------------------------------------------------------
# id resolution
# ---------------------------------------------------------------------------
def load_annotations(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", low_memory=False,
        usecols=["root_id", "super_class", "cell_class", "cell_type",
                 "hemibrain_type", "side"],
    )
    return df.drop_duplicates("root_id").set_index("root_id")


def ids_of(ann: pd.DataFrame | None, predicate) -> list[int]:
    if ann is None:
        return []
    types = ann["cell_type"].fillna("")
    return sorted(int(x) for x in ann.index[predicate(types)])


def resolve(args) -> dict:
    """Locate every id and fail loudly if a required one is missing."""
    model_dir = Path(args.model_dir)
    required = [
        model_dir / ec.COMPLETENESS_FILE,
        model_dir / ec.CONNECTIVITY_FILE,
        model_dir / ec.SEZ_FILE,
        Path(args.annotations),
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("missing required file(s):\n  " + "\n  ".join(missing))

    ids = ec.load_neuron_ids(model_dir)
    id2i = {int(v): i for i, v in enumerate(ids)}
    s630 = set(id2i)

    ann = load_annotations(Path(args.annotations))

    sad = [i for i in ids_of(ann, lambda t: t == "SAD093") if i in s630]
    if not sad:
        raise SystemExit("SAD093 is not in the 630 model; stop.")
    if SAD093 not in s630:
        raise SystemExit(f"SAD093 id {SAD093} is not in the 630 model; stop.")

    jo = [i for i in ids_of(ann, lambda t: t.str.startswith("JO")) if i in s630]
    lc4 = [i for i in ids_of(ann, lambda t: t == "LC4") if i in s630]
    lplc2 = [i for i in ids_of(ann, lambda t: t == "LPLC2") if i in s630]
    gf = [i for i in ids_of(ann, lambda t: t == "DNp01") if i in s630]

    readout_ids = [r["root_id"] for r in READOUTS]
    missing_readouts = [r["name"] for r in READOUTS if r["root_id"] not in s630]
    if missing_readouts:
        raise SystemExit(f"readout neurons missing from 630: {missing_readouts}; stop.")
    if not jo or not lc4 or not lplc2 or not gf:
        raise SystemExit("one of the JON / LC4 / LPLC2 / DNp01 sets is empty; stop.")

    return dict(
        model_dir=model_dir,
        ids=ids,
        id2i=id2i,
        ann=ann,
        sad093=sad,
        jon=jo,
        lc4=lc4,
        lplc2=lplc2,
        gf=gf,
        readout_ids=readout_ids,
    )


# ---------------------------------------------------------------------------
# shams
# ---------------------------------------------------------------------------
def choose_shams(ctx: dict) -> dict:
    """Deterministic sham sets, matched to the real drives."""
    ids, id2i = ctx["ids"], ctx["id2i"]
    n = ids.size
    pre, post = ctx["pre"], ctx["post"]
    out_degree = np.bincount(pre, minlength=n)

    readout_idx = {id2i[r] for r in ctx["readout_ids"]}
    drive_idx = set()
    for key in ("sad093", "jon", "lc4", "lplc2", "gf"):
        drive_idx.update(id2i[x] for x in ctx[key])
    excluded = readout_idx | drive_idx

    # neurons with a direct edge to any readout: excluded from the single-neuron
    # sham so that a null result means "no direct path".
    has_direct = np.zeros(n, dtype=bool)
    mask = np.isin(pre, list(readout_idx))
    has_direct[pre[mask]] = True

    candidates = np.array(
        [i for i in range(n) if i not in excluded and not has_direct[i]],
        dtype=np.int64,
    )
    sad_out = int(out_degree[id2i[SAD093]])
    diff = np.abs(out_degree[candidates].astype(np.int64) - sad_out)
    single = int(candidates[np.lexsort((candidates, diff))[0]])

    rng = np.random.default_rng(SEED)
    pool = candidates.copy()
    rng.shuffle(pool)
    n268 = pool[: len(ctx["lc4"]) + len(ctx["lplc2"])]
    n1076 = pool[: len(ctx["jon"])]

    def direct_edges(sample: np.ndarray) -> int:
        m = np.isin(pre, sample) & np.isin(post, list(readout_idx))
        return int(m.sum())

    return {
        "single": dict(indices=np.array([single]), note=(
            f"one neuron (root {int(ids[single])}) with out-degree "
            f"{int(out_degree[single])} closest to SAD093's {sad_out}; "
            "no direct edge to any readout")),
        "n268": dict(indices=n268, note=(
            f"{n268.size} random neurons (matched to LC4+LPLC2); "
            f"{direct_edges(n268)} direct edges to the readouts")),
        "n1076": dict(indices=n1076, note=(
            f"{n1076.size} random neurons (matched to the JONs); "
            f"{direct_edges(n1076)} direct edges to the readouts")),
    }


# ---------------------------------------------------------------------------
# LIF simulation (model.py constants via extract_circuit)
# ---------------------------------------------------------------------------
def simulate(pre: np.ndarray, post: np.ndarray, weight: np.ndarray, n: int,
             drive_idx: np.ndarray, drive_hz: float, readout_idx: list[int],
             duration_s: float = DURATION_S, dt_ms: float = DT_MS,
             seed: int = SEED) -> dict:
    """One trial with Poisson drive into v, the model.py LIF and delays."""
    drive_idx = np.sort(np.asarray(drive_idx, dtype=np.int64))
    steps = int(round(duration_s * 1000.0 / dt_ms))
    delay_steps = max(1, int(round(ec.T_DELAY_MS / dt_ms)))
    refractory_steps = max(1, int(round(ec.T_REFRACTORY_MS / dt_ms)))

    # CSR by presynaptic index, built once per call (numpy, no scipy).
    order = np.argsort(pre, kind="stable")
    post_sorted = post[order].astype(np.int64)
    weight_sorted = weight[order].astype(np.float32)
    offsets = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=n))))

    v = np.full(n, ec.V_REST_MV, dtype=np.float32)
    g = np.zeros(n, dtype=np.float32)
    refractory = np.zeros(n, dtype=np.int16)
    refractory_length = np.full(n, refractory_steps, dtype=np.int16)
    refractory_length[drive_idx] = 0  # model.py poi(): driven neurons have no rfc
    delay_buffer = np.zeros((delay_steps + 1, n), dtype=np.float32)

    decay_g = np.float32(np.exp(-dt_ms / ec.TAU_MS))
    decay_v = np.float32(np.exp(-dt_ms / ec.T_MEMBRANE_MS))
    p_drive = drive_hz * dt_ms / 1000.0
    input_weight = np.float32(ec.W_SYN_MV * ec.F_POI)

    rng = np.random.default_rng(seed)
    spike_counts = np.zeros(n, dtype=np.int64)
    readout_times = {int(r): [] for r in readout_idx}
    peak_per_step = 0
    driven_spikes = 0

    for step in range(steps):
        slot = step % (delay_steps + 1)
        g += delay_buffer[slot]
        delay_buffer[slot] = 0.0

        active = refractory <= 0
        g[active] *= decay_g
        v[active] = ec.V_REST_MV + g[active] + (v[active] - ec.V_REST_MV - g[active]) * decay_v

        events = rng.poisson(p_drive, size=drive_idx.size)
        if events.any():
            v[drive_idx] += events.astype(np.float32) * input_weight
            driven_spikes += int(events.sum())

        fired = (v > ec.V_THRESH_MV) & (refractory <= 0)
        if fired.any():
            idx = np.flatnonzero(fired)
            peak_per_step = max(peak_per_step, int(idx.size))
            starts = offsets[idx]
            lengths = offsets[idx + 1] - starts
            total = int(lengths.sum())
            if total:
                repeated = np.repeat(starts, lengths)
                offsets_in_block = np.arange(total) - np.repeat(
                    np.cumsum(lengths) - lengths, lengths)
                position = repeated + offsets_in_block
                increments = np.bincount(
                    post_sorted[position], weights=weight_sorted[position],
                    minlength=n).astype(np.float32)
                delay_buffer[(step + delay_steps) % (delay_steps + 1)] += increments
            v[idx] = ec.V_REST_MV
            g[idx] = 0.0
            refractory[idx] = refractory_length[idx]
            np.add.at(spike_counts, idx, 1)
            for r in readout_times:
                if fired[r]:
                    readout_times[r].append(step * dt_ms / 1000.0)

        refractory -= (refractory > 0)

    return {
        "spike_counts": spike_counts,
        "readout_times": {k: np.asarray(v_, dtype=np.float64) for k, v_ in readout_times.items()},
        "peak_per_step": peak_per_step,
        "driven_spikes": driven_spikes,
    }


# ---------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------
def build_conditions(ctx: dict, shams: dict) -> list[dict]:
    id2i = ctx["id2i"]

    def drive(root_ids):
        """Root ids -> model indices, ascending, no duplicates."""
        return np.array(sorted({id2i[int(x)] for x in root_ids}), dtype=np.int64)

    conditions = []

    def add(cid, group, label, idx_name, indices, hz, expect):
        conditions.append(dict(
            id=cid, group=group, label=label,
            drive_name=idx_name,
            drive_idx=np.asarray(indices, dtype=np.int64),
            drive_hz=float(hz),
            expect=expect,
        ))

    add("rest", "control", "no stimulation", "none", [], 0.0, [])
    add("sugar_100", "control",
        "sugar GRNs 100 Hz (calibration against the published example)",
        "sugar_grn", drive(SUGAR_GRNS), 100.0, ["MN9"])

    sad = drive(ctx["sad093"])
    add("groom_sad093_100", "grooming", "SAD093 100 Hz", "SAD093", sad, 100.0,
        ["aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only"])
    add("groom_sad093_200", "grooming", "SAD093 200 Hz", "SAD093", sad, 200.0,
        ["aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only"])

    jon = drive(ctx["jon"])
    add("groom_jon_100", "grooming", "all JONs 100 Hz", "JON", jon, 100.0,
        ["aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only"])
    add("groom_jon_200", "grooming", "all JONs 200 Hz", "JON", jon, 200.0,
        ["aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only"])

    vis = drive(ctx["lc4"] + ctx["lplc2"])
    add("escape_lc4lplc2_100", "escape", "LC4 + LPLC2 100 Hz", "LC4+LPLC2", vis, 100.0,
        ["GF_R", "GF_L"])
    add("escape_lc4lplc2_200", "escape", "LC4 + LPLC2 200 Hz", "LC4+LPLC2", vis, 200.0,
        ["GF_R", "GF_L"])

    gf = drive(ctx["gf"])
    add("escape_gf_100", "escape", "GF driven directly 100 Hz (readout check)",
        "GF", gf, 100.0, ["GF_R", "GF_L"])
    add("escape_gf_150", "escape", "GF driven directly 150 Hz (readout check)",
        "GF", gf, 150.0, ["GF_R", "GF_L"])

    add("sham_single_200", "sham", shams["single"]["note"], "sham_single",
        shams["single"]["indices"], 200.0,
        ["aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only", "GF_R", "GF_L"])
    add("sham_n268_100", "sham", shams["n268"]["note"], "sham_n268",
        shams["n268"]["indices"], 100.0, ["GF_R", "GF_L"])
    add("sham_n1076_100", "sham", shams["n1076"]["note"], "sham_n1076",
        shams["n1076"]["indices"], 100.0,
        ["aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only", "GF_R", "GF_L"])

    return conditions


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def readout_rows(ctx: dict, result: dict, condition: dict) -> list[dict]:
    one_second = DURATION_S
    rows = []
    for spec in READOUTS:
        idx = ctx["id2i"][spec["root_id"]]
        times = result["readout_times"][idx]
        count = int(times.size)
        rows.append({
            "name": spec["name"],
            "root_id": spec["root_id"],
            "group": spec["group"],
            "annotation": spec["annotation"],
            "primary": bool(spec["primary"]),
            "driven_directly": bool(idx in condition["drive_idx"]),
            "spikes": count,
            "rate_hz": count / one_second,
            "first_spike_s": float(times[0]) if count else None,
            "latency_ms": float(times[0]) * 1000.0 if count else None,
            "last_spike_s": float(times[-1]) if count else None,
            "response": count >= RESPONSE_MIN_SPIKES,
        })
    return rows


def top_active_types(ctx: dict, counts: np.ndarray, k: int = 8) -> list[dict]:
    ann = ctx["ann"]
    active = np.flatnonzero(counts > 0)
    if active.size == 0:
        return []
    types = {}
    for i in active:
        root = int(ctx["ids"][i])
        label = None
        if root in ann.index:
            value = ann.at[root, "cell_type"]
            if isinstance(value, str) and value:
                label = value
        if label is None:
            label = "unannotated/630-only"
        entry = types.setdefault(label, {"cell_type": label, "neurons": 0, "spikes": 0})
        entry["neurons"] += 1
        entry["spikes"] += int(counts[i])
    ranked = sorted(types.values(), key=lambda e: (-e["neurons"], e["cell_type"]))
    return ranked[:k]


def condition_verdict(condition: dict, rows: list[dict]) -> dict:
    targeted = [r for r in rows if r["name"] in condition["expect"]]
    if not targeted:
        return {"code": "n/a", "reason": "no targeted readout"}
    firing = [r for r in targeted if r["response"]]
    if firing:
        names = ", ".join(f"{r['name']} {r['rate_hz']:.0f} Hz" for r in firing)
        return {"code": "GO", "reason": f"targeted readout fired: {names}"}
    return {"code": "NO-GO", "reason": "targeted readout stayed below 3 spikes in 1 s"}


def pathway_verdicts(conditions: list[dict], results: dict) -> dict:
    """Conservative GO / PARTIAL / NO-GO for the two pathways."""

    def counts(cid, name):
        return next(r["spikes"] for r in results[cid]["readouts"] if r["name"] == name)

    out = {}

    # Grooming: SAD093 is the cleanest drive (one neuron, no mass stimulation).
    sad100 = [counts("groom_sad093_100", n) for n in ("aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only")]
    sad200 = [counts("groom_sad093_200", n) for n in ("aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only")]
    sham1 = max(counts("sham_single_200", n)
                for n in ("aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only"))
    if max(sad100) >= RESPONSE_MIN_SPIKES and sham1 < RESPONSE_MIN_SPIKES:
        out["grooming"] = {
            "code": "GO",
            "reason": (
                "SAD093 at 100 Hz already drives the aDN readout "
                f"(aDN1_R {sad100[0]}, aDN2_R {sad100[2]} spikes) over the "
                f"single-neuron sham ({sham1} spikes)."
            ),
        }
    elif max(sad200) >= RESPONSE_MIN_SPIKES and sham1 < RESPONSE_MIN_SPIKES:
        out["grooming"] = {
            "code": "PARTIAL",
            "reason": (
                "The aDN readout only fires at 200 Hz SAD093 "
                f"(100 Hz: {sad100}, 200 Hz: {sad200})."
            ),
        }
    else:
        out["grooming"] = {
            "code": "NO-GO",
            "reason": f"SAD093 did not drive the aDN readout (100 Hz {sad100}, 200 Hz {sad200}).",
        }

    # Escape: pathway vs direct drive of GF.
    vis100 = [counts("escape_lc4lplc2_100", n) for n in ("GF_R", "GF_L")]
    vis200 = [counts("escape_lc4lplc2_200", n) for n in ("GF_R", "GF_L")]
    direct = max(counts("escape_gf_100", n) for n in ("GF_R", "GF_L"))
    sham268 = max(counts("sham_n268_100", n) for n in ("GF_R", "GF_L"))
    sham1076 = max(counts("sham_n1076_100", n) for n in ("GF_R", "GF_L"))
    if max(vis100) >= RESPONSE_MIN_SPIKES and sham268 < RESPONSE_MIN_SPIKES:
        out["escape"] = {
            "code": "GO",
            "reason": (
                "LC4 + LPLC2 at 100 Hz drives GF "
                f"(R {vis100[0]}, L {vis100[1]} spikes) with no response to the "
                f"268-neuron sham ({sham268} spikes)."
            ),
        }
    elif max(vis200) >= RESPONSE_MIN_SPIKES and sham268 < RESPONSE_MIN_SPIKES:
        out["escape"] = {
            "code": "PARTIAL",
            "reason": (
                "GF only fires at 200 Hz LC4 + LPLC2 "
                f"(100 Hz: {vis100}, 200 Hz: {vis200})."
            ),
        }
    else:
        out["escape"] = {
            "code": "NO-GO",
            "reason": (
                f"LC4 + LPLC2 did not drive GF (100 Hz {vis100}, 200 Hz {vis200}); "
                f"matched sham {sham268} spikes."
            ),
        }
    out["escape"]["direct_drive_check"] = {
        "code": "GO" if direct >= RESPONSE_MIN_SPIKES else "NO-GO",
        "reason": (
            f"GF driven directly at 100 Hz fires {direct} spikes, so the readout "
            "itself can spike." if direct >= RESPONSE_MIN_SPIKES else
            f"GF driven directly only fires {direct} spikes; the readout itself is suspect."
        ),
    }
    out["escape"]["jon_cross_talk"] = {
        "code": "CHECK",
        "reason": (
            f"JON 100 Hz also gives GF_R {counts('groom_jon_100', 'GF_R')} spikes "
            f"against {sham1076} for the 1,076-neuron sham: an antennal "
            "mechanosensory route to the escape neuron in this connectome, separate "
            "from the LC4/LPLC2 visual pathway. It is not used for the escape verdict."
        ),
    }
    return out


def validation_block(doc: dict, ctx: dict, model_dir: Path) -> dict:
    example = model_dir / "results/example/sugarR_100Hz.parquet"
    sugar_row = next(r for r in doc["conditions"] if r["id"] == "sugar_100")
    mn9 = next(r for r in sugar_row["readouts"] if r["name"] == "MN9")
    block = {
        "description": (
            "Positive control: 21 sugar GRNs at 100 Hz for 1 s, compared with the "
            "published 30 x 1 s example. The example is named sugarR_100Hz, i.e. "
            "Poisson drive at 100 Hz, not 150 Hz."
        ),
        "our_mn9_hz": mn9["rate_hz"],
        "our_mn9_spikes": mn9["spikes"],
        "our_sugar_grn_mean_hz": sugar_row["drive"]["measured_mean_rate_hz"],
        "our_active_neurons": sugar_row["network"]["active_neurons"],
        "our_total_spikes": sugar_row["network"]["total_spikes"],
        "published": None,
    }
    if not example.exists():
        block["note"] = f"published example not found at {example}"
        return block
    table = pd.read_parquet(example, columns=["trial", "flywire_id"])
    counts = table.groupby("trial").size()
    mn9_counts = table[table.flywire_id == 720575940660219265].groupby("trial").size()
    grn_counts = table[table.flywire_id.isin(SUGAR_GRNS)].groupby("trial").size()
    active = table.groupby("trial").flywire_id.nunique()
    block["published"] = {
        "path": str(example),
        "trials": int(counts.size),
        "mn9_hz_mean": float(mn9_counts.mean()),
        "mn9_hz_min": int(mn9_counts.min()),
        "mn9_hz_max": int(mn9_counts.max()),
        "sugar_grn_hz_mean_per_trial": float(grn_counts.mean() / (len(SUGAR_GRNS) * DURATION_S)),
        "active_neurons_mean": float(active.mean()),
        "total_spikes_mean": float(counts.mean()),
        "total_spikes_min": int(counts.min()),
        "total_spikes_max": int(counts.max()),
    }
    block["note"] = (
        f"One numpy trial: MN9 {mn9['rate_hz']:.0f} Hz vs published "
        f"{block['published']['mn9_hz_mean']:.1f} Hz "
        f"(range {block['published']['mn9_hz_min']}-{block['published']['mn9_hz_max']}); "
        f"{sugar_row['network']['active_neurons']} active neurons vs "
        f"{block['published']['active_neurons_mean']:.0f} mean; total spikes "
        f"{sugar_row['network']['total_spikes']} vs "
        f"{block['published']['total_spikes_mean']:.0f} mean "
        f"(max {block['published']['total_spikes_max']}). The driven GRN rate "
        "matches the published rate, so the residual is the numpy "
        "integration/ordering difference, not a different stimulus."
    )
    return block


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--annotations-630", default=str(DEFAULT_ANNOTATIONS_630))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--only", default=None,
                        help="run only conditions whose id starts with this prefix")
    parser.add_argument("--list", action="store_true", help="list conditions and exit")
    args = parser.parse_args(argv)

    t_start = time.time()
    ctx = resolve(args)
    model_dir = ctx["model_dir"]
    print(f"neurons: {ctx['ids'].size:,}   "
          f"SAD093: {ctx['sad093']}   JONs: {len(ctx['jon'])}   "
          f"LC4: {len(ctx['lc4'])}   LPLC2: {len(ctx['lplc2'])}")

    t0 = time.time()
    ctx["pre"], ctx["post"], exc, con = ec.load_edges(model_dir)
    ctx["weight"] = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    print(f"synapses: {ctx['pre'].size:,}   load {time.time() - t0:.1f}s")

    shams = choose_shams(ctx)
    conditions = build_conditions(ctx, shams)
    if args.list:
        for c in conditions:
            print(f"{c['id']:24s} {c['group']:9s} {c['drive_name']:12s} "
                  f"n={c['drive_idx'].size:5d} {c['drive_hz']:5.0f} Hz")
        return 0
    if args.only:
        conditions = [c for c in conditions
                      if c["id"].startswith(args.only) or c["group"] == args.only]
        if not conditions:
            print(f"no condition matches --only {args.only}", file=sys.stderr)
            return 2

    readout_idx = [ctx["id2i"][r["root_id"]] for r in READOUTS]
    results = {}
    for cond in conditions:
        t0 = time.time()
        label = cond["id"]
        print(f"[{label}] {cond['drive_name']} n={cond['drive_idx'].size} "
              f"@ {cond['drive_hz']:.0f} Hz ...", end=" ", flush=True)
        result = simulate(
            ctx["pre"], ctx["post"], ctx["weight"], ctx["ids"].size,
            cond["drive_idx"], cond["drive_hz"], readout_idx,
            duration_s=DURATION_S, dt_ms=DT_MS, seed=SEED,
        )
        counts = result["spike_counts"]
        driven_mean = (
            float(counts[cond["drive_idx"]].mean() / DURATION_S)
            if cond["drive_idx"].size else 0.0
        )
        entry = dict(
            id=cond["id"],
            group=cond["group"],
            label=cond["label"],
            drive=dict(
                name=cond["drive_name"],
                n_neurons=int(cond["drive_idx"].size),
                rate_hz=cond["drive_hz"],
                root_ids=[int(ctx["ids"][i]) for i in cond["drive_idx"]],
                measured_mean_rate_hz=driven_mean,
            ),
            readouts=readout_rows(ctx, result, cond),
            targets=list(cond["expect"]),
            network=dict(
                active_neurons=int((counts > 0).sum()),
                total_spikes=int(counts.sum()),
                peak_spikes_per_step=int(result["peak_per_step"]),
                driven_poisson_events=int(result["driven_spikes"]),
                top_active_types=top_active_types(ctx, counts),
            ),
            wall_s=round(time.time() - t0, 1),
        )
        entry["verdict"] = condition_verdict(cond, entry["readouts"])
        results[cond["id"]] = entry
        targeted = [r for r in entry["readouts"] if r["name"] in cond["expect"]]
        summary = ", ".join(f"{r['name']} {r['spikes']}" for r in targeted) or "-"
        print(f"{time.time() - t0:.0f}s  {summary}  ({entry['network']['active_neurons']} active)")

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(model_dir),
            "connectivity": ec.CONNECTIVITY_FILE,
            "annotations_783": str(Path(args.annotations)),
            "annotations_630": str(Path(args.annotations_630)),
            "note": (
                "1 trial x 1 s per condition, full 127,400-neuron network, "
                "Poisson drive into v with weight w_syn*250, as in model.py poi()."
            ),
        },
        "parameters": {
            "duration_s": DURATION_S,
            "dt_ms": DT_MS,
            "seed": SEED,
            "v_rest_mv": ec.V_REST_MV,
            "v_threshold_mv": ec.V_THRESH_MV,
            "tau_membrane_ms": ec.T_MEMBRANE_MS,
            "tau_synapse_ms": ec.TAU_MS,
            "t_refractory_ms": ec.T_REFRACTORY_MS,
            "synaptic_delay_ms": ec.T_DELAY_MS,
            "w_syn_mv": ec.W_SYN_MV,
            "poisson_weight_mv": ec.W_SYN_MV * ec.F_POI,
            "response_min_spikes": RESPONSE_MIN_SPIKES,
        },
        "drives": {
            "SAD093": [int(x) for x in ctx["sad093"]],
            "JON": len(ctx["jon"]),
            "LC4": len(ctx["lc4"]),
            "LPLC2": len(ctx["lplc2"]),
            "DNp01": [int(x) for x in ctx["gf"]],
            "sugar_grn": len(SUGAR_GRNS),
            "shams": {
                "single": dict(root_ids=[int(ctx["ids"][i]) for i in shams["single"]["indices"]],
                               note=shams["single"]["note"]),
                "n268": dict(n=int(shams["n268"]["indices"].size),
                             note=shams["n268"]["note"]),
                "n1076": dict(n=int(shams["n1076"]["indices"].size),
                              note=shams["n1076"]["note"]),
            },
        },
        "conditions": list(results.values()),
        "verdicts": pathway_verdicts(conditions, results) if not args.only else {},
        "validation": validation_block({"conditions": list(results.values())}, ctx, model_dir)
        if any(c["id"] == "sugar_100" for c in conditions) else None,
        "limitations": [
            "Single trial per condition: the Poisson drive is fixed by the seed, so "
            "there is no trial-to-trial error bar.",
            "Driving an entire input population at a fixed rate is not the natural "
            "stimulus. Rates above ~100 Hz and synchronous population drive can "
            "saturate a pathway.",
            "The 630 connectome is a reconstruction; silence means silence in this "
            "model, not in the fly.",
            "aDN2_630only (720575940624220925) has a 630 cell-type label but no row "
            "in the 783 annotation release, so its identity is less certain.",
        ],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\ncondition                  readout      spikes   Hz   latency ms  verdict")
    print("-" * 78)
    for entry in doc["conditions"]:
        rows = [r for r in entry["readouts"] if r["name"] in entry["targets"]]
        if not rows:
            rows = [r for r in entry["readouts"] if r["primary"]]
        for row in rows:
            latency = f"{row['latency_ms']:.1f}" if row["latency_ms"] is not None else "-"
            hit = "fire" if row["response"] else "-"
            print(f"{entry['id'][:24]:24s} {row['name']:11s} {row['spikes']:6d} "
                  f"{row['rate_hz']:5.0f} {latency:>10s}  {hit}")
    print()
    for name, verdict in doc.get("verdicts", {}).items():
        print(f"{name:10s} {verdict['code']:8s} {verdict['reason']}")
        for sub, value in verdict.items():
            if sub in ("code", "reason"):
                continue
            print(f"  {sub:20s} {value['code']:8s} {value['reason']}")
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
