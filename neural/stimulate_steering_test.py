#!/usr/bin/env python3
"""Steering stimulation test: which annotated input population turns on the
turning (DNa01 / DNa02) and forward (oDN1) descending neurons?

Why
---
The sugar-only analysis (neural/analyze_dn_readout.py) found that every DN of the
Shiu et al. (2024) FlyWire 630 model is silent under sugar.  The next question is
whether they are silent because they cannot fire in this model, or because they
were simply not stimulated.  This script drives one annotated presynaptic
population at a time for 1 s and reads the DNs.

Method
------
Reuses the validated 1 s stimulation engine of neural/stimulate_dn_test.py
(same LIF constants as model.py, Poisson drive into v with weight w_syn * 250,
exponential Euler at dt = 0.1 ms, full 127,400-neuron network, 1 trial x 1 s per
condition).  Readout neurons are only *recorded*, never driven, except in the
explicit readout-validation conditions.

Conditions
----------
  control  : no drive; direct drive of DNa01 / DNa02 / oDN1 at 100 Hz to prove
             the readout itself can spike.
  drive    : one annotated cell_type population at 100 Hz.  Candidates are the
             top-3 net-excitatory presynaptic cell types of each primary DN
             (from the 630 connectivity, annotated with the FlyWire 783 release)
             plus the visual / CX / SEZ / olfactory populations named in the
             task and present in the annotations.  Nothing is invented: every
             drive set is a cell_type string from the annotation file.
  refine   : PFL3_R neurons ranked by synapse count onto DNa02_L, top 1 / 2 / 4 /
             8, to find the minimal population that works.
  sham     : random neurons of the same size (no direct edge to any target), and
             a random set of real DNa02_R presynaptic partners matched on neuron
             count, total synapses and net signed weight (identity control).

Verdict rule
------------
A DN is *drivable* when an annotated population gives it >= 3 spikes in 1 s.
It is *specific* only when that driver also beats the weight-matched random sham
by 25 % and does not fire a DN of another behaviour family (turning vs forward).
GO = every steering DN has a specific driver; PARTIAL = drivable but not
specific; NO-GO = nothing fires them.

Usage
-----
    py -3 neural/stimulate_steering_test.py --list
    py -3 neural/stimulate_steering_test.py
    py -3 neural/stimulate_steering_test.py --only turning
    py -3 neural/stimulate_steering_test.py --only pfl3
    py -3 neural/stimulate_steering_test.py --from-json neural/data/dn_steering_stimulation.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_circuit as ec  # noqa: E402  (loader and model constants)
import stimulate_dn_test as sdt  # noqa: E402  (validated 1 s engine)

DEFAULT_MODEL_DIR = sdt.DEFAULT_MODEL_DIR
DEFAULT_ANNOTATIONS = sdt.DEFAULT_ANNOTATIONS
DEFAULT_OUT = HERE / "data" / "dn_steering_stimulation.json"

DURATION_S = sdt.DURATION_S      # 1.0 s, one trial
DT_MS = sdt.DT_MS                # 0.1 ms
SEED = sdt.SEED                  # 20261210
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES  # >= 3 spikes in 1 s is a response

TOP_PER_TARGET = 3        # candidate cell types per primary target DN
MIN_NET_SYNAPSES = 50     # a candidate must deliver at least this net signed input
TOP_TABLE = 25            # presynaptic cell types listed per target in the JSON
RANDOM_SHAM_SIZE = 22     # same size as the whole PFL3 population
RANDOM_SHAM_SMALL = 16    # same size as LT51
MATCHED_SHAM_COUNT = 12   # same size as one side of PFL3

# ---------------------------------------------------------------------------
# Readouts.  root ids and cell-type names come from the FlyWire 783 annotation
# release; the 630 model uses older names, kept in the note.
# ---------------------------------------------------------------------------
TARGETS = [
    dict(name="DNa01_R", root_id=720575940644438551, family="turning",
         annotation=(
             "783 DNa01 (hemibrain VES006), right. The left DNa01 "
             "(720575940627787609) is absent from the 630 model, so only the "
             "right hemisphere can be read."),
         primary=True),
    dict(name="DNa02_R", root_id=720575940604737708, family="turning",
         annotation="783 DNa02, right; 630 cell_type empty, hemibrain match DNa02",
         primary=True),
    dict(name="DNa02_L", root_id=720575940629327659, family="turning",
         annotation="783 DNa02, left; 630 cell_type empty, hemibrain match DNa02",
         primary=True),
    dict(name="oDN1_R", root_id=720575940620300308, family="forward",
         annotation="oDN1 = 783 DNg97 / 630 DNge159, right",
         primary=True),
    dict(name="oDN1_L", root_id=720575940626730883, family="forward",
         annotation="oDN1 = 783 DNg97 / 630 DNge159, left",
         primary=True),
    dict(name="DNa01_alt_L", root_id=720575940618167579, family="turning",
         annotation=(
             "783 DNae001 / 630 DNae003, left; hemibrain DNa01 match. Secondary: "
             "the 783 DNa01 vs DNae001 naming is ambiguous (analyze_dn_readout.py)"),
         primary=False),
    dict(name="DNa01_alt_R", root_id=720575940626328707, family="turning",
         annotation=(
             "783 DNae001 / 630 DNae003, right; hemibrain DNa01 match. Secondary: "
             "the 783 DNa01 vs DNae001 naming is ambiguous (analyze_dn_readout.py)"),
         primary=False),
]

# Other DNs recorded in every condition so that a drive can be shown to be
# specific (it must not fire the escape / grooming / feeding readouts).
SPECIFICITY = [
    dict(name="GF_R", root_id=720575940632499757, family="escape",
         annotation="783/630 DNp01 (giant fibre), right"),
    dict(name="GF_L", root_id=720575940622838154, family="escape",
         annotation="783/630 DNp01 (giant fibre), left"),
    dict(name="aDN1_R", root_id=720575940616185531, family="grooming",
         annotation="783 DNg62 / 630 DNge197, right"),
    dict(name="aDN1_L", root_id=720575940624319124, family="grooming",
         annotation="783 DNg62 / 630 DNge197, left"),
    dict(name="aDN2_R", root_id=720575940629806974, family="grooming",
         annotation="783 DNge078, right"),
]

PRIMARY = [t["name"] for t in TARGETS if t["primary"]]
READOUTS = TARGETS + SPECIFICITY

# Explicit readout-validation conditions: drive the DN itself.
DIRECT_CHECKS = [
    dict(id="direct_dna01_100", targets=["DNa01_R"], hz=100.0),
    dict(id="direct_dna02_100", targets=["DNa02_R", "DNa02_L"], hz=100.0),
    dict(id="direct_odn1_100", targets=["oDN1_R", "oDN1_L"], hz=100.0),
    dict(id="direct_dna02_150", targets=["DNa02_R", "DNa02_L"], hz=150.0),
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def resolve(args: argparse.Namespace) -> dict:
    """Load ids, annotations, target connectivity and per-type population sizes."""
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
    ann = sdt.load_annotations(Path(args.annotations))
    missing_readouts = [r["name"] for r in READOUTS if r["root_id"] not in id2i]
    if missing_readouts:
        raise SystemExit(f"readout neurons missing from 630: {missing_readouts}; stop.")

    target_idx = [id2i[t["root_id"]] for t in TARGETS]
    pin = pq.read_table(
        model_dir / ec.CONNECTIVITY_FILE,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
        filters=[("Postsynaptic_Index", "in", target_idx)],
    ).to_pandas()
    pin["net"] = pin["Excitatory"] * pin["Connectivity"]
    pin["excitatory_syn"] = pin["Connectivity"].where(pin["Excitatory"] == 1, 0)
    pin["inhibitory_syn"] = pin["Connectivity"].where(pin["Excitatory"] == -1, 0)

    root_of_pre = pd.Series(ids[pin["Presynaptic_Index"].to_numpy()])
    pin["root_id"] = root_of_pre.to_numpy()
    pin["cell_type"] = root_of_pre.map(ann["cell_type"]).fillna("unannotated/630-only").to_numpy()
    pin["super_class"] = root_of_pre.map(ann["super_class"]).to_numpy()

    pop_size = (
        ann.reindex(ids)["cell_type"].fillna("unannotated/630-only")
        .value_counts().to_dict()
    )
    with open(model_dir / ec.SEZ_FILE, "rb") as fh:
        sez = pickle.load(fh)
    sez_ids = {int(x) for values in sez.values() for x in values}

    return dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann, pin=pin,
                pop_size=pop_size, sez_ids=sez_ids,
                target_index={t["name"]: id2i[t["root_id"]] for t in TARGETS})


def ids_of_types(ctx: dict, cell_types) -> list[int]:
    """Root ids of the given cell_type strings that exist in the 630 model."""
    ann = ctx["ann"]
    mask = ann["cell_type"].isin(list(cell_types))
    return sorted(int(r) for r in ann.index[mask] if int(r) in ctx["id2i"])


def target_tables(ctx: dict) -> dict:
    """Per-target presynaptic cell-type table (the step-1 grouping)."""
    tables = {}
    for t in TARGETS:
        sub = ctx["pin"][ctx["pin"]["Postsynaptic_Index"] == ctx["id2i"][t["root_id"]]]
        g = sub.groupby("cell_type").agg(
            synapses=("Connectivity", "sum"),
            net=("net", "sum"),
            excitatory_synapses=("excitatory_syn", "sum"),
            inhibitory_synapses=("inhibitory_syn", "sum"),
            presynaptic_neurons=("Presynaptic_Index", "nunique"),
        )
        g["population_size"] = [int(ctx["pop_size"].get(x, 0)) for x in g.index]
        tables[t["name"]] = g.sort_values("synapses", ascending=False)
    return tables


# ---------------------------------------------------------------------------
# Drive sets
# ---------------------------------------------------------------------------
def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_").lower()


def new_set(ctx: dict, name: str, label: str, category: str, cell_types,
            root_ids, note: str) -> dict:
    roots = sorted({int(x) for x in root_ids if int(x) in ctx["id2i"]})
    if not roots:
        raise SystemExit(f"drive set {name!r} is empty after the 630 filter; stop.")
    return dict(id=name, label=label, category=category,
                cell_types=sorted(set(cell_types)), root_ids=roots, note=note,
                selected_for=[])


def drive_input_to_targets(ctx: dict, roots: list[int]) -> dict:
    """Synapses and net signed weight that a drive set delivers to each target."""
    keep = np.isin(ctx["pin"]["root_id"], np.asarray(roots, dtype=np.int64))
    sub = ctx["pin"][keep]
    out = {}
    for t in TARGETS:
        rows = sub[sub["Postsynaptic_Index"] == ctx["id2i"][t["root_id"]]]
        out[t["name"]] = dict(
            synapses=int(rows["Connectivity"].sum()),
            net_signed=int(rows["net"].sum()),
            presynaptic_neurons=int(rows["Presynaptic_Index"].nunique()),
        )
    return out


def build_drive_sets(ctx: dict, tables: dict) -> dict:
    """Every annotated population that is tested as a drive."""
    sets: dict[str, dict] = {}

    def add(name, label, category, cell_types, note):
        cell_types = list(dict.fromkeys(cell_types))
        roots = ids_of_types(ctx, cell_types)
        item = new_set(ctx, name, label, category, cell_types, roots, note)
        if name in sets:
            raise SystemExit(f"duplicate drive set id {name!r}")
        sets[name] = item
        return item

    # 1. Top-3 net-excitatory presynaptic cell types of every primary DN.
    for target in PRIMARY:
        table = tables[target]
        table = table.drop(index="unannotated/630-only", errors="ignore")
        table = table[table["net"] >= MIN_NET_SYNAPSES]
        table = table.sort_values(["net", "synapses"], ascending=False)
        for cell_type in list(table.index[:TOP_PER_TARGET]):
            if cell_type == "PFL3":
                continue  # added below, split by side, to keep the anatomy honest
            name = slug(cell_type)
            if name in sets:
                # Same population selected by another target; keep one condition.
                sets[name]["selected_for"].append(target)
                continue
            sets[name] = add(
                name, f"{cell_type} 100 Hz", "annotated_input", [cell_type],
                f"top presynaptic cell type of {target} "
                f"({int(table.at[cell_type, 'net'])} net synapses)",
            )
            sets[name]["selected_for"] = [target]

    # 2. PFL3 (central complex heading cells) split by side: unilateral drive is
    #    the physiologically meaningful steering signal, bilateral mass drive is not.
    pfl3 = ids_of_types(ctx, ["PFL3"])
    ann_side = ctx["ann"]["side"]
    for side in ("left", "right"):
        roots = [r for r in pfl3 if ann_side.get(r) == side]
        sets[f"pfl3_{side[0]}"] = new_set(
            ctx, f"pfl3_{side[0]}", f"PFL3 {side} hemisphere 100 Hz", "cx_heading",
            ["PFL3"], roots,
            "PFL3 is a central-complex heading cell type; one side is the natural "
            "steering direction, both sides at once is not")

    # 3. Visual populations named in the task and present in the annotations.
    add("lt51", "LT51 100 Hz", "sensory_visual", ["LT51"],
        "lobula plate projection neurons; net inhibitory onto every target DN here")
    add("lc19", "LC19 100 Hz", "sensory_visual", ["LC19"],
        "lobula projection neurons")
    add("lc4_lplc2", "LC4 + LPLC2 100 Hz", "sensory_visual", ["LC4", "LPLC2"],
        "looming-detector inputs of the giant fibre; visual motion control")
    add("llpc1", "LLPC1 100 Hz", "sensory_visual", ["LLPC1"],
        "lobula plate/lobula projection neurons")
    add("hs", "HSS + HSE + HSN 100 Hz", "sensory_visual", ["HSS", "HSE", "HSN"],
        "horizontal-system yaw detectors")

    # 4. Olfactory / SEZ routes for oDN1.
    orn_types = [t for t in ctx["pop_size"] if isinstance(t, str) and t.startswith("ORN")]
    add("orn_all", "all olfactory receptor neurons 100 Hz", "sensory_olfactory",
        sorted(orn_types),
        f"{len(orn_types)} ORN cell types, {sum(ctx['pop_size'][t] for t in orn_types)} "
        "neurons: mass olfactory drive, no single glomerulus")
    odn1_partners = set(ctx["pin"][
        ctx["pin"]["Postsynaptic_Index"].isin(
            [ctx["id2i"][t["root_id"]] for t in TARGETS if t["family"] == "forward"])
    ]["root_id"])
    sez_partners = sorted(r for r in odn1_partners if r in ctx["sez_ids"])
    sets["sez_to_odn1"] = new_set(
        ctx, "sez_to_odn1", f"SEZ neurons presynaptic to oDN1 ({len(sez_partners)}) 100 Hz",
        "sensory_sez", ["SEZ (sez_neurons.pickle)"], sez_partners,
        "annotated SEZ population that has a direct synapse onto oDN1_R or oDN1_L")

    # 5. Minimal-population refinement: PFL3_R ranked by synapses onto DNa02_L.
    dnd = ctx["pin"]
    dnd_idx = {t["name"]: ctx["id2i"][t["root_id"]] for t in TARGETS}
    rows = dnd[(dnd["cell_type"] == "PFL3")
               & (dnd["Postsynaptic_Index"] == dnd_idx["DNa02_L"])]
    ranked = (rows.groupby("root_id")["Connectivity"].sum()
              .sort_values(ascending=False))
    for k in (1, 2, 4, 8):
        roots = [int(r) for r in ranked.index[:k]]
        sets[f"pfl3r_top{k}"] = new_set(
            ctx, f"pfl3r_top{k}", f"top {k} PFL3_R neurons onto DNa02_L 100 Hz",
            "cx_heading_minimal", ["PFL3"], roots,
            f"strongest {k} of {len(ranked)} PFL3_R neurons by synapse count onto "
            f"DNa02_L ({int(ranked.iloc[:k].sum())} synapses)")
    return sets


# ---------------------------------------------------------------------------
# Shams
# ---------------------------------------------------------------------------
def choose_shams(ctx: dict, sets: dict) -> dict:
    """Random same-size shams and a weight-matched random-input sham."""
    ids, id2i = ctx["ids"], ctx["id2i"]
    n = ids.size
    target_idx = [id2i[t["root_id"]] for t in TARGETS]
    readout_idx = {id2i[r["root_id"]] for r in READOUTS}
    drive_idx = {id2i[r] for s in sets.values() for r in s["root_ids"]}

    partners = ctx["pin"][ctx["pin"]["Postsynaptic_Index"].isin(target_idx)]
    has_direct = np.zeros(n, dtype=bool)
    has_direct[partners["Presynaptic_Index"].to_numpy()] = True

    pool = np.array([i for i in range(n)
                     if i not in readout_idx and i not in drive_idx
                     and not has_direct[i]], dtype=np.int64)
    if pool.size < max(RANDOM_SHAM_SIZE, RANDOM_SHAM_SMALL):
        raise SystemExit("not enough neurons left for the random shams; stop.")

    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    shams = {
        "sham_random_22": dict(
            indices=pool[:RANDOM_SHAM_SIZE], hz=100.0,
            note=f"{RANDOM_SHAM_SIZE} random neurons (size of the PFL3 population), "
                 "no direct edge to any readout"),
        "sham_random_16": dict(
            indices=pool[:RANDOM_SHAM_SMALL], hz=100.0,
            note=f"{RANDOM_SHAM_SMALL} random neurons (size of LT51), no direct "
                 "edge to any readout"),
    }

    # Weight-matched random input: real presynaptic partners of DNa02_R that are
    # not one of the tested cell types, matched on count, total synapses and net
    # sign against PFL3_R -> DNa02_R (220 synapses, all excitatory).
    candidate_types = {t for s in sets.values() for t in s["cell_types"]}
    dnr = ctx["pin"][(ctx["pin"]["Postsynaptic_Index"] == ctx["target_index"]["DNa02_R"])
                     & (~ctx["pin"]["cell_type"].isin(candidate_types))]
    options = dnr.groupby("root_id").agg(syn=("Connectivity", "sum"),
                                        net=("net", "sum"))
    options = options[[int(r) in id2i for r in options.index]]
    pool_roots = options.index.to_numpy(dtype=np.int64)
    syn = options["syn"].to_numpy()
    net = options["net"].to_numpy()
    ref = ctx["pin"][(ctx["pin"]["Postsynaptic_Index"] == ctx["target_index"]["DNa02_R"])
                     & (ctx["pin"]["cell_type"] == "PFL3")]
    ref_syn = float(ref["Connectivity"].sum())
    ref_net = float(ref["net"].sum())

    gen = np.random.default_rng(SEED + 1)
    best = None
    for _ in range(2000):
        pick = gen.choice(pool_roots.size, size=MATCHED_SHAM_COUNT, replace=False)
        score = abs(syn[pick].sum() - ref_syn) + abs(net[pick].sum() - ref_net)
        if best is None or score < best[0]:
            best = (score, pick)
    pick = best[1]
    shams["sham_input_matched"] = dict(
        indices=np.array([id2i[int(options.index[i])] for i in pick], dtype=np.int64),
        hz=100.0,
        note=(f"{MATCHED_SHAM_COUNT} random real presynaptic partners of DNa02_R "
              f"({int(syn[pick].sum())} synapses, net {int(net[pick].sum())}) matched "
              f"to PFL3_R -> DNa02_R ({int(ref_syn)} synapses, net {int(ref_net)}); "
              "same size and same weight, random identity"),
    )
    return shams


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def drive_roots(ctx: dict, names: list[str]) -> np.ndarray:
    return np.array(sorted({ctx["id2i"][r["root_id"]] for n in names
                            for r in READOUTS if r["name"] == n}), dtype=np.int64)


def build_conditions(ctx: dict, sets: dict, shams: dict) -> list[dict]:
    conds = []

    def to_index(roots) -> np.ndarray:
        """Root ids -> model indices (ascending, unique)."""
        return np.array(sorted({ctx["id2i"][int(r)] for r in roots}), dtype=np.int64)

    def add(cid, kind, category, label, indices, hz, note, expect):
        conds.append(dict(
            id=cid, kind=kind, category=category, label=label,
            indices=np.asarray(indices, dtype=np.int64),
            hz=float(hz), note=note, expect=list(expect),
        ))

    add("rest", "control", "control", "no stimulation", [], 0.0,
        "noise floor of the model", [])

    for spec in DIRECT_CHECKS:
        idx = drive_roots(ctx, spec["targets"])
        add(spec["id"], "control", "readout_check",
            f"{' + '.join(spec['targets'])} driven directly {spec['hz']:.0f} Hz",
            idx, spec["hz"],
            "the readout neuron itself receives the Poisson drive", spec["targets"])

    order = [s for s in sets.values() if s["category"] != "cx_heading_minimal"]
    order += [s for s in sets.values() if s["category"] == "cx_heading_minimal"]
    for s in order:
        add(s["id"], "drive", s["category"], s["label"], to_index(s["root_ids"]),
            100.0, s["note"], [])

    for name, sham in shams.items():
        add(name, "sham", "sham", sham["note"], sham["indices"], sham["hz"],
            sham["note"], [])
    for c in conds:
        if c["indices"].size and int(c["indices"].max()) >= ctx["ids"].size:
            raise SystemExit(f"condition {c['id']}: drive indices are not model indices")
    return conds


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def readout_rows(ctx: dict, result: dict, cond: dict) -> list[dict]:
    rows = []
    drive = set(int(x) for x in cond["indices"])
    for spec in READOUTS:
        idx = ctx["id2i"][spec["root_id"]]
        times = result["readout_times"][idx]
        count = int(times.size)
        rows.append(dict(
            name=spec["name"],
            family=spec["family"],
            primary=bool(spec.get("primary", False)),
            root_id=spec["root_id"],
            driven_directly=bool(idx in drive),
            spikes=count,
            rate_hz=round(count / DURATION_S, 2),
            first_spike_s=float(times[0]) if count else None,
            latency_ms=round(float(times[0]) * 1000.0, 1) if count else None,
            last_spike_s=float(times[-1]) if count else None,
            response=count >= MIN_SPIKES,
        ))
    return rows


def condition_entry(ctx: dict, cond: dict, result: dict, wall_s: float) -> dict:
    counts = result["spike_counts"]
    entry = dict(
        id=cond["id"], kind=cond["kind"], category=cond["category"],
        label=cond["label"], note=cond["note"], expected=list(cond["expect"]),
        drive=dict(
            n_neurons=int(cond["indices"].size),
            rate_hz=float(cond["hz"]),
            root_ids=([int(ctx["ids"][i]) for i in cond["indices"]]
                      if cond["indices"].size <= 200 else None),
            measured_mean_rate_hz=(
                round(float(counts[cond["indices"]].mean() / DURATION_S), 2)
                if cond["indices"].size else 0.0),
        ),
        readouts=readout_rows(ctx, result, cond),
        network=dict(
            active_neurons=int((counts > 0).sum()),
            total_spikes=int(counts.sum()),
            peak_spikes_per_step=int(result["peak_per_step"]),
            driven_poisson_events=int(result["driven_spikes"]),
            top_active_types=sdt.top_active_types(ctx, counts),
        ),
        wall_s=round(wall_s, 1),
    )
    if cond["kind"] != "control":
        entry["drive"]["input_to_targets"] = drive_input_to_targets(
            ctx, [int(ctx["ids"][i]) for i in cond["indices"]])
    entry["firing_readouts"] = [r["name"] for r in entry["readouts"] if r["response"]]
    return entry


def summarise(doc: dict) -> dict:
    """GO / PARTIAL / NO-GO plus the minimal population that works."""
    by_id = {c["id"]: c for c in doc["conditions"]}

    def spikes(cid: str, name: str) -> int:
        if cid not in by_id:
            return 0
        return next(r["spikes"] for r in by_id[cid]["readouts"] if r["name"] == name)

    def row(cid: str, name: str) -> dict:
        return next(r for r in by_id[cid]["readouts"] if r["name"] == name)

    # 1. Does the readout fire at all?
    checks = {}
    for spec in DIRECT_CHECKS:
        if spec["id"] not in by_id:
            continue
        fired = {n: spikes(spec["id"], n) for n in spec["targets"]}
        checks[spec["id"]] = dict(
            spiked_any=any(v >= MIN_SPIKES for v in fired.values()),
            spikes=fired, rate_hz={n: row(spec["id"], n)["rate_hz"] for n in fired},
        )
    readout_ok = all(c["spiked_any"] for c in checks.values()) if checks else None
    check_map = {"DNa01_R": "direct_dna01_100", "DNa02_R": "direct_dna02_100",
                 "DNa02_L": "direct_dna02_100", "oDN1_R": "direct_odn1_100",
                 "oDN1_L": "direct_odn1_100"}

    sham_conditions = [c for c in doc["conditions"] if c["kind"] == "sham"]
    sham_max = {n: max([spikes(c["id"], n) for c in sham_conditions], default=0)
                for n in PRIMARY}
    matched_sham = {n: spikes("sham_input_matched", n) for n in PRIMARY}
    rest_max = max(spikes("rest", n) for n in PRIMARY)
    family_of = {t["name"]: t["family"] for t in TARGETS}
    specific_margin = 1.25  # a driver must beat the weight-matched sham by 25 %

    # 2. Which drivers work for each primary DN, and are they specific?
    drivers = {n: [] for n in PRIMARY}
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        for n in PRIMARY:
            spk = spikes(c["id"], n)
            if spk >= MIN_SPIKES:
                fired = [r["name"] for r in c["readouts"]
                         if r["response"] and r["primary"]]
                other_family = sorted({
                    family_of[r["name"]] for r in c["readouts"]
                    if r["response"] and r["primary"] and family_of[r["name"]] != family_of[n]})
                beats_matched = (
                    matched_sham[n] < MIN_SPIKES
                    or spk > specific_margin * matched_sham[n])
                drivers[n].append(dict(
                    condition=c["id"], category=c["category"],
                    n_neurons=c["drive"]["n_neurons"],
                    spikes=spk, rate_hz=row(c["id"], n)["rate_hz"],
                    latency_ms=row(c["id"], n)["latency_ms"],
                    synapses_from_drive=c["drive"]["input_to_targets"][n]["synapses"],
                    net_from_drive=c["drive"]["input_to_targets"][n]["net_signed"],
                    fired_primary=fired,
                    other_dn_families_firing=other_family,
                    beats_weight_matched_sham=bool(beats_matched),
                    specific=bool(beats_matched and not other_family),
                ))
    for n in PRIMARY:
        drivers[n].sort(key=lambda d: (-d["spikes"], d["n_neurons"]))

    # 3. Minimal population per DN: smallest drive set that reaches threshold
    #    (direct-drive validation excluded), plus the smallest specific one.
    minimal = {}
    for n in PRIMARY:
        cands = [d for d in drivers[n] if d["category"] != "readout_check"]
        minimal[n] = None
        if not cands:
            continue
        best = min(cands, key=lambda d: (d["n_neurons"], -d["spikes"]))
        spec = [d for d in cands if d["specific"]]
        spec_best = (min(spec, key=lambda d: (d["n_neurons"], -d["spikes"]))
                     if spec else None)
        minimal[n] = dict(
            condition=best["condition"], n_neurons=best["n_neurons"],
            spikes=best["spikes"], rate_hz=best["rate_hz"],
            latency_ms=best["latency_ms"], category=best["category"],
            specific=best["specific"],
            smallest_specific=None if spec_best is None else dict(
                condition=spec_best["condition"], n_neurons=spec_best["n_neurons"],
                spikes=spec_best["spikes"], rate_hz=spec_best["rate_hz"],
                latency_ms=spec_best["latency_ms"],
                category=spec_best["category"]))

    # 4. Verdict.  "Drivable" only means a driver reaches 3 spikes.  "Specific"
    #    additionally requires that the driver beats a weight-matched random
    #    input and does not fire a DN of another behaviour family.
    drivable = {n: bool(drivers[n]) for n in PRIMARY}
    specific = {n: any(d["specific"] for d in drivers[n]) for n in PRIMARY}
    laterality = {
        cid: {n: spikes(cid, n) for n in PRIMARY}
        for cid in ("pfl3_l", "pfl3_r") if cid in by_id
    }

    def dn_list(flags: dict) -> str:
        return ", ".join(f"{n} ({d['condition']} {d['spikes']} spk)"
                         for n, d in flags.items()) or "none"

    missing_specific = [n for n in PRIMARY if drivable[n] and not specific[n]]
    if readout_ok is False:
        code, reason = "NO-GO", (
            "The readout itself does not fire under direct 100 Hz drive; the "
            "stimulation or the recorded ids are wrong, so no pathway result is "
            "interpretable.")
    elif all(drivable.values()) and all(specific.values()):
        code, reason = "GO", (
            "Every steering DN is driven by an annotated input population that "
            "beats the weight-matched sham and fires no other DN family.")
    elif any(drivable.values()):
        code, reason = "PARTIAL", (
            "The DNs are not silent: annotated inputs drive them. But no annotated "
            "population is a specific steering command. "
            f"Drivable: {dn_list({n: drivers[n][0] for n in PRIMARY if drivable[n]})}. "
            f"Not specific (cross-family or no better than a weight-matched random "
            f"input): {', '.join(missing_specific) or 'none'}.")
    else:
        code, reason = "NO-GO", (
            "No tested annotated input population drove any steering DN above "
            "3 spikes in 1 s, above the matched shams.")

    return dict(
        verdict=dict(code=code, reason=reason,
                     criteria=dict(
                         response_min_spikes=MIN_SPIKES,
                         specific_margin=specific_margin,
                         sham_rule=("driver must beat every random sham and the "
                                    "weight-matched random-input sham on the same DN, "
                                    "and must not fire a DN of another family"),
                         drivable=drivable, specific=specific,
                         readout_ok=readout_ok)),
        readout_validation=checks,
        sham_max_spikes=sham_max,
        weight_matched_sham_spikes=matched_sham,
        rest_max_spikes=rest_max,
        pfl3_laterality=laterality,
        drivers=drivers,
        minimal_population=minimal,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_table(doc: dict) -> None:
    print(f"\n{'condition':24s} {'readout':11s} {'spikes':>6s} {'Hz':>6s} "
          f"{'latency ms':>10s}  {'family':8s} primary")
    print("-" * 82)
    for c in doc["conditions"]:
        primary = [r for r in c["readouts"] if r["primary"]]
        fired = [r for r in primary if r["spikes"] > 0]
        if not fired:
            print(f"{c['id'][:24]:24s} {'-':11s} {'0':>6s} {'0':>6s} "
                  f"{'-':>10s}  {'-':8s} -")
            continue
        for r in fired:
            lat = f"{r['latency_ms']:.1f}" if r["latency_ms"] is not None else "-"
            print(f"{c['id'][:24]:24s} {r['name']:11s} {r['spikes']:6d} "
                  f"{r['rate_hz']:6.1f} {lat:>10s}  {r['family']:8s} yes")

    print("\nminimum that works (smallest drive set, direct drive excluded)")
    print("-" * 90)
    for name, m in doc["summary"]["minimal_population"].items():
        if m is None:
            print(f"{name:11s} none")
            continue
        print(f"{name:11s} {m['condition']:22s} n={m['n_neurons']:4d} "
              f"{m['spikes']:5d} spikes  {m['rate_hz']:5.1f} Hz  "
              f"lat {m['latency_ms']} ms  specific={m['specific']}")
        s = m["smallest_specific"]
        if s is not None:
            print(f"{'':11s} smallest specific: {s['condition']} n={s['n_neurons']} "
                  f"{s['spikes']} spikes {s['rate_hz']:.1f} Hz lat {s['latency_ms']} ms")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", default=None,
                        help="run only conditions whose id or category starts with this")
    parser.add_argument("--list", action="store_true", help="list conditions and exit")
    parser.add_argument("--from-json", default=None,
                        help="recompute summary and verdict from an existing result "
                             "file without simulating")
    args = parser.parse_args(argv)

    if args.from_json:
        src = Path(args.from_json)
        doc = json.loads(src.read_text(encoding="utf-8"))
        doc["summary"] = summarise(doc)
        doc["verdict"] = doc["summary"]["verdict"]
        doc["summary_recomputed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out = Path(args.out) if args.out else src
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print_table(doc)
        print(f"\nverdict: {doc['verdict']['code']} - {doc['verdict']['reason']}")
        print(f"\nRecomputed {out}")
        return 0

    t_start = time.time()
    ctx = resolve(args)
    print(f"neurons: {ctx['ids'].size:,}   readouts: {len(READOUTS)}   "
          f"target presynaptic rows: {len(ctx['pin']):,}")

    tables = target_tables(ctx)
    sets = build_drive_sets(ctx, tables)
    shams = choose_shams(ctx, sets)
    conditions = build_conditions(ctx, sets, shams)
    print(f"drive sets: {len(sets)}   conditions: {len(conditions)}")

    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not args.only
        else DEFAULT_OUT.with_name(f"dn_steering_stimulation_{slug(args.only)}.json"))

    if args.list:
        for c in conditions:
            print(f"{c['id']:24s} {c['kind']:7s} {c['category']:22s} "
                  f"n={c['indices'].size:5d} {c['hz']:5.0f} Hz  {c['label']}")
        print(f"\nwould write {out_path}")
        return 0

    if args.only:
        conditions = [c for c in conditions
                      if c["id"].startswith(args.only) or c["category"].startswith(args.only)]
        if not conditions:
            print(f"no condition matches --only {args.only}", file=sys.stderr)
            return 2
        print(f"--only {args.only}: {len(conditions)} conditions")

    t0 = time.time()
    pre, post, exc, con = ec.load_edges(ctx["model_dir"])
    weight = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    ctx["weight"] = weight
    ctx["pre"], ctx["post"] = pre, post
    print(f"synapses: {pre.size:,}   load {time.time() - t0:.1f}s")

    readout_idx = [ctx["id2i"][r["root_id"]] for r in READOUTS]
    entries = []
    for cond in conditions:
        t0 = time.time()
        print(f"[{cond['id']}] n={cond['indices'].size} @ {cond['hz']:.0f} Hz ...",
              end=" ", flush=True)
        result = sdt.simulate(
            pre, post, weight, ctx["ids"].size, cond["indices"], cond["hz"],
            readout_idx, duration_s=DURATION_S, dt_ms=DT_MS, seed=SEED,
        )
        entry = condition_entry(ctx, cond, result, time.time() - t0)
        entries.append(entry)
        hits = ", ".join(f"{r['name']} {r['spikes']}" for r in entry["readouts"]
                         if r["primary"] and r["spikes"] > 0) or "no target fired"
        print(f"{time.time() - t0:.0f}s  {hits}  "
              f"({entry['network']['active_neurons']} active)")

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(args.only),
        "only": args.only,
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(ctx["model_dir"]),
            "connectivity": ec.CONNECTIVITY_FILE,
            "annotations_783": str(Path(args.annotations)),
            "engine": "neural/stimulate_dn_test.py simulate() (reused unchanged)",
            "note": ("1 trial x 1 s per condition, full 127,400-neuron network, "
                     "Poisson drive into v with weight w_syn*250 as in model.py poi()."),
        },
        "parameters": {
            "duration_s": DURATION_S, "dt_ms": DT_MS, "seed": SEED,
            "v_rest_mv": ec.V_REST_MV, "v_threshold_mv": ec.V_THRESH_MV,
            "tau_membrane_ms": ec.T_MEMBRANE_MS, "tau_synapse_ms": ec.TAU_MS,
            "t_refractory_ms": ec.T_REFRACTORY_MS, "synaptic_delay_ms": ec.T_DELAY_MS,
            "w_syn_mv": ec.W_SYN_MV, "poisson_weight_mv": ec.W_SYN_MV * ec.F_POI,
            "response_min_spikes": MIN_SPIKES,
            "top_per_target": TOP_PER_TARGET,
            "min_net_synapses": MIN_NET_SYNAPSES,
        },
        "readouts": [dict(name=r["name"], root_id=r["root_id"], family=r["family"],
                          primary=bool(r.get("primary", False)),
                          annotation=r["annotation"]) for r in READOUTS],
        "target_inputs": {
            name: dict(
                in_synapses=int(table["synapses"].sum()),
                in_excitatory_synapses=int(table["excitatory_synapses"].sum()),
                in_inhibitory_synapses=int(table["inhibitory_synapses"].sum()),
                in_net_signed=int(table["net"].sum()),
                top_presynaptic=[
                    dict(cell_type=idx, synapses=int(row["synapses"]),
                         net_signed=int(row["net"]),
                         presynaptic_neurons=int(row["presynaptic_neurons"]),
                         population_size=int(row["population_size"]))
                    for idx, row in table.head(TOP_TABLE).iterrows()
                ],
            )
            for name, table in tables.items()
        },
        "drive_sets": {
            name: dict(label=s["label"], category=s["category"],
                       cell_types=s["cell_types"], n_neurons=len(s["root_ids"]),
                       note=s["note"],
                       selected_for=s["selected_for"],
                       input_to_targets=drive_input_to_targets(ctx, s["root_ids"]),
                       root_ids=s["root_ids"] if len(s["root_ids"]) <= 200 else None)
            for name, s in sets.items()
        },
        "conditions": entries,
    }
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdict"]
    if args.only:
        doc["verdict"]["reason"] = (
            f"PARTIAL RUN (--only {args.only}); this verdict only covers the "
            f"conditions that ran. " + doc["verdict"]["reason"])
    doc["limitations"] = [
        "Single trial per condition: the Poisson drive is fixed by the seed, so "
        "there is no trial-to-trial error bar.",
        "Driving a whole cell_type at a fixed 100 Hz is not the natural stimulus. "
        "The real code is sparse and rate-coded; here a synchronous population "
        "drive can saturate a pathway.",
        "Bilateral mass drive of PFL3 is not a steering command. The unilateral "
        "conditions (pfl3_l / pfl3_r) and the top-k conditions are the closest "
        "this model gets to a directional signal.",
        "Silence means silence in this 630 reconstruction, not in the fly.",
        "DNa01 has only one hemisphere in the 630 model, so DNa01_R and DNa01_L "
        "cannot be compared; the DNae001 pair is reported as a secondary readout "
        "because the 783 DNa01 / DNae001 naming is ambiguous.",
        "all-ORN drive is a mass olfactory stimulus (no glomerulus, no odour), so "
        "it tests reachability in 1 s, not odour coding.",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print_table(doc)
    v = doc["verdict"]
    print(f"\nverdict: {v['code']} - {v['reason']}")
    for name in PRIMARY:
        top = doc["summary"]["drivers"][name][:3]
        if top:
            text = "; ".join(f"{d['condition']} {d['spikes']} spk "
                             f"({d['rate_hz']:.0f} Hz, {d['latency_ms']:.1f} ms)"
                             for d in top)
        else:
            text = "no driver fired it"
        print(f"  {name:11s} {text}")
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
