#!/usr/bin/env python3
"""MDN (moonwalker descending neuron) stimulation test in the FlyWire 630 model.

Question
--------
The Unity build already uses three neural actions (feeding via MN9, grooming via
aDN1/aDN2, escape via the giant fibre).  The next candidate is backward walking
through the Moonwalker Descending Neurons (MDN), reported as command-type
neurons for backward locomotion (as cited in the task: Israel et al. 2022,
Curr Biol).

This script answers four questions with the 630 connectome and the validated
1 s stimulation engine:
  1. Are the MDNs present in the official annotations and in the 630 model?
  2. What are their strongest presynaptic partners (SEZ, LAL, olfactory, ...)?
  3. Can an annotated input population turn them on?
  4. Is the readout itself usable (spikes, latency, laterality)?

Method
------
Reuses the same 1 s engine as neural/stimulate_steering_test.py
(stimulate_dn_test.simulate): full 127,400-neuron LIF network, Poisson drive
into v with weight w_syn*250 (model.py poi()), dt 0.1 ms, one trial x 1 s per
condition.  Nothing is invented: every drive set is a cell_type from the
FlyWire 783 annotations (or the SEZ list shipped with the model) filtered to the
630 ids.  MDNs are only recorded; they are driven directly only in the explicit
readout-validation conditions.

Conditions
----------
  control  : rest (0 Hz) and direct drive of the four MDNs at 100 / 150 Hz.
  sensory  : all SEZ neurons, the SEZ neurons with a direct synapse onto MDN,
             and all ORNs (olfactory mass drive; no direct ORN->MDN edge).
  central  : LAL160,LAL161 (the strongest annotated excitatory input to MDN and
             the LAL population where the moonwalker circuit is organised),
             split by side; PFL2 and DNpe023 as anatomical controls.
  minimal  : top 1 and top 2 LAL160,L161 neurons by synapse count onto MDN.
  sham     : random neurons of the same size (4 / 13 / 369 / 2221) with no
             direct edge to MDN, and 4 random real MDN presynaptic partners
             matched on neuron count, total synapses and net sign.

Verdict
-------
GO      : a natural sensory route (SEZ or olfactory) drives at least one MDN
          with >= 3 spikes in 1 s, beats the size-matched sham on the same MDN,
          and fires no DN of another behaviour family.
PARTIAL : the MDNs exist and the direct readout works, and an annotated
          population drives them, but the sensory entry points are silent or
          non-specific.  The minimal working population is reported.
NO-GO   : MDNs are absent, the readout cannot fire under direct drive, or no
          tested population drives them.

Usage
-----
    py -3 neural/stimulate_mdn_test.py --list
    py -3 neural/stimulate_mdn_test.py
    py -3 neural/stimulate_mdn_test.py --only sensory_sez
    py -3 neural/stimulate_mdn_test.py --only lal
    py -3 neural/stimulate_mdn_test.py --from-json neural/data/dn_mdn_stimulation.json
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
DEFAULT_ANNOTATIONS_630 = sdt.DEFAULT_ANNOTATIONS_630
DEFAULT_OUT = HERE / "data" / "dn_mdn_stimulation.json"

DURATION_S = sdt.DURATION_S      # 1.0 s, one trial
DT_MS = sdt.DT_MS                # 0.1 ms
SEED = sdt.SEED                  # 20261210
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES  # >= 3 spikes in 1 s is a response
SPECIFIC_MARGIN = 1.25           # a driver must beat the best sham by 25 %
SHAM_SIZES = (4, 13, 369, 2221)  # LAL160/161, SEZ->MDN, all SEZ, all ORNs
MATCHED_SHAM_COUNT = 4           # same size as LAL160,L161
MATCHED_SEARCH = 4000
ENGINE_NOTE = ("stimulate_dn_test.simulate(), the 1 s engine wrapped by "
               "stimulate_steering_test.py (reused unchanged)")

DN_FAMILIES = ("turning", "forward", "escape", "grooming")
NATURAL_CATEGORIES = ("sensory_sez", "sensory_olfactory")

# ---------------------------------------------------------------------------
# Readouts.  All four MDNs are present in the 630 model with the same root ids
# as the FlyWire 783 annotation release.
# ---------------------------------------------------------------------------
MDN_READOUTS = [
    dict(name="MDN_L1", root_id=720575940631082808, side="left"),
    dict(name="MDN_L2", root_id=720575940616026939, side="left"),
    dict(name="MDN_R1", root_id=720575940610236514, side="right"),
    dict(name="MDN_R2", root_id=720575940640331472, side="right"),
]
MDN_LEFT = [r["name"] for r in MDN_READOUTS if r["side"] == "left"]
MDN_RIGHT = [r["name"] for r in MDN_READOUTS if r["side"] == "right"]

# Recorded in every condition to test whether a drive is specific to backward
# walking or also fires another DN family.  MN9 is a motor neuron, not a DN.
SPECIFICITY = [
    dict(name="DNa02_R", root_id=720575940604737708, family="turning",
         annotation="783 DNa02, right"),
    dict(name="oDN1_R", root_id=720575940620300308, family="forward",
         annotation="783 DNg97 / 630 DNge159, right"),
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
    dict(name="MN9", root_id=720575940660219265, family="feeding",
         annotation="CB0701, right; positive control, not a DN"),
]
READOUTS = (
    [dict(r, family="backward", primary=True,
          annotation="MDN / 630 DNpe078") for r in MDN_READOUTS]
    + [dict(r, primary=False) for r in SPECIFICITY]
)

ANNOTATION_COLUMNS = [
    "root_id", "super_class", "cell_class", "cell_type", "hemibrain_type",
    "side", "top_nt",
]
CONNECTIVITY_COLUMNS = [
    "Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def text(value) -> str | None:
    """Annotation value as a string, or None for NaN / missing."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    value = str(value)
    return None if value in ("", "nan", "NaN") else value


def slug(value: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in value).strip("_").lower()


def load_annotation_table(path: Path) -> pd.DataFrame:
    """Official FlyWire annotation TSV, indexed by root_id."""
    header = pd.read_csv(path, sep="\t", nrows=0)
    columns = [c for c in ANNOTATION_COLUMNS if c in header.columns]
    df = pd.read_csv(path, sep="\t", low_memory=False, usecols=columns)
    df = df.drop_duplicates("root_id").set_index("root_id")
    for column in ANNOTATION_COLUMNS[1:]:
        if column not in df.columns:
            df[column] = np.nan
    return df


def annotation_row(ann: pd.DataFrame | None, root_id: int) -> dict | None:
    if ann is None or root_id not in ann.index:
        return None
    row = ann.loc[root_id]
    return dict(
        cell_type=text(row.get("cell_type")),
        cell_class=text(row.get("cell_class")),
        super_class=text(row.get("super_class")),
        hemibrain_type=text(row.get("hemibrain_type")),
        side=text(row.get("side")),
        top_nt=text(row.get("top_nt")),
    )


def roots_of_type(ctx: dict, cell_type: str) -> list[int]:
    ann = ctx["ann"]
    mask = ann["cell_type"].astype(str) == cell_type
    return sorted(int(r) for r in ann.index[mask] if int(r) in ctx["id2i"])


def roots_of_prefix(ctx: dict, prefix: str) -> list[int]:
    ann = ctx["ann"]
    mask = ann["cell_type"].astype(str).str.startswith(prefix)
    return sorted(int(r) for r in ann.index[mask] if int(r) in ctx["id2i"])


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------
def resolve(args: argparse.Namespace) -> dict:
    """Load ids, annotations, MDN connectivity and every candidate population."""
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
    ann = load_annotation_table(Path(args.annotations))
    ann630 = (
        load_annotation_table(Path(args.annotations_630))
        if Path(args.annotations_630).exists() else None
    )

    # MDN in the official 783 release; the 630-era name is DNpe078.
    mdn_mask = (
        ann["cell_type"].astype(str).str.upper().eq("MDN")
        | ann["hemibrain_type"].astype(str).str.upper().eq("MDN")
    )
    mdn_roots = sorted(int(r) for r in ann.index[mdn_mask])
    mdn_roots = [r for r in mdn_roots if r in id2i]
    mdn_by_root = {r["root_id"]: r for r in MDN_READOUTS}
    mdn = []
    for root_id in mdn_roots:
        spec = mdn_by_root.get(root_id, {})
        mdn.append(dict(
            name=spec.get("name", f"MDN_{root_id}"),
            root_id=root_id,
            side=spec.get("side") or text(ann.at[root_id, "side"]),
            idx=id2i[root_id],
        ))

    if not mdn:
        return dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann,
                    ann630=ann630, mdn=[], pin=None, readouts=READOUTS)

    target_idx = [m["idx"] for m in mdn]
    pin = pq.read_table(
        model_dir / ec.CONNECTIVITY_FILE,
        columns=CONNECTIVITY_COLUMNS,
        filters=[("Postsynaptic_Index", "in", target_idx)],
    ).to_pandas()
    pin["root_id"] = ids[pin["Presynaptic_Index"].to_numpy()]
    pin["net"] = pin["Excitatory"] * pin["Connectivity"]
    pin["excitatory_syn"] = pin["Connectivity"].where(pin["Excitatory"] == 1, 0)
    pin["inhibitory_syn"] = pin["Connectivity"].where(pin["Excitatory"] == -1, 0)
    pin["cell_type"] = pin["root_id"].map(ann["cell_type"])
    pin["side"] = pin["root_id"].map(ann["side"])

    with open(model_dir / ec.SEZ_FILE, "rb") as fh:
        sez = pickle.load(fh)
    sez_all = sorted({int(x) for values in sez.values() for x in values
                      if int(x) in id2i})
    sez_to_mdn = sorted({int(r) for r in pin["root_id"].unique()
                         if int(r) in set(sez_all)})
    orn_all = roots_of_prefix({"ann": ann, "id2i": id2i}, "ORN")
    lal = roots_of_type({"ann": ann, "id2i": id2i}, "LAL160,LAL161")
    pfl2 = roots_of_type({"ann": ann, "id2i": id2i}, "PFL2")
    dnpe023 = roots_of_type({"ann": ann, "id2i": id2i}, "DNpe023")

    side_lookup = {r["root_id"]: r["side"] for r in MDN_READOUTS}
    mdn_info = []
    for m in mdn:
        sub = pin[pin["Postsynaptic_Index"] == m["idx"]]
        grouped = (
            sub.groupby("root_id")
            .agg(synapses=("Connectivity", "sum"),
                 net_signed=("net", "sum"),
                 excitatory=("excitatory_syn", "sum"),
                 inhibitory=("inhibitory_syn", "sum"))
            .sort_values(["synapses", "net_signed"], ascending=False)
        )
        top = []
        for root_id, row in grouped.head(12).iterrows():
            meta = annotation_row(ann, int(root_id))
            top.append(dict(
                root_id=int(root_id),
                cell_type=(meta or {}).get("cell_type") or text(ann630["cell_type"].get(int(root_id))
                                                                 if ann630 is not None else None),
                side=(meta or {}).get("side"),
                top_nt=(meta or {}).get("top_nt"),
                synapses=int(row["synapses"]),
                net_signed=int(row["net_signed"]),
            ))
        row630 = annotation_row(ann630, m["root_id"])
        mdn_info.append(dict(
            name=m["name"], root_id=m["root_id"],
            side=m["side"] or side_lookup.get(m["root_id"]),
            annotation_783=annotation_row(ann, m["root_id"]),
            annotation_630=row630,
            in_synapses=int(sub["Connectivity"].sum()),
            in_excitatory_synapses=int(sub["excitatory_syn"].sum()),
            in_inhibitory_synapses=int(sub["inhibitory_syn"].sum()),
            in_net_signed=int(sub["net"].sum()),
            n_presynaptic=int(sub["root_id"].nunique()),
            top_presynaptic=top,
        ))
        m["info"] = mdn_info[-1]

    # Cross-check the 630-era label.
    type630_mask = (
        ann630["cell_type"].astype(str).str.upper().eq("DNPE078")
        if ann630 is not None else pd.Series(False, index=ann.index)
    )
    n630_type = sum(1 for r in ann630.index[type630_mask] if int(r) in id2i) if ann630 is not None else None

    # "moonwalker" is not a cell-type label in the official annotations.
    moonwalker_hits = 0
    for column in ("cell_type", "hemibrain_type", "cell_class", "super_class"):
        moonwalker_hits += int(ann[column].astype(str).str.contains(
            "moonwalker", case=False, na=False).sum())

    presence = dict(
        n_783=int(mdn_mask.sum()),
        n_in_630=len(mdn),
        n_left=sum(1 for m in mdn if m["side"] == "left"),
        n_right=sum(1 for m in mdn if m["side"] == "right"),
        n_dnpe078_630=n630_type,
        moonwalker_string_hits=moonwalker_hits,
        note=(
            "MDN is an explicit cell_type / hemibrain_type in the FlyWire 783 "
            "annotations (4 neurons, 2 per side). The 630-era name is DNpe078. "
            "No cell-type label contains 'moonwalker': 'MDN' is the only "
            "moonwalker-related label in the official annotation file."
        ),
        mdn=mdn_info,
    )

    # Direct routes that matter for the question.
    sez_sub = pin[pin["root_id"].isin(sez_to_mdn)]
    orn_sub = pin[pin["root_id"].isin(orn_all)]
    lal_sub = pin[pin["root_id"].isin(lal)]
    presence["routes"] = dict(
        sez_to_mdn=dict(
            n_neurons=len(sez_to_mdn),
            synapses=int(sez_sub["Connectivity"].sum()),
            net_signed=int(sez_sub["net"].sum()),
            excitatory_synapses=int(sez_sub["excitatory_syn"].sum()),
            inhibitory_synapses=int(sez_sub["inhibitory_syn"].sum()),
            cell_types=sorted({text(x) or "unannotated/630-only"
                               for x in sez_sub["cell_type"]}),
        ),
        orn_to_mdn=dict(
            n_neurons=int(orn_sub["root_id"].nunique()),
            synapses=int(orn_sub["Connectivity"].sum()),
            note="no direct ORN->MDN synapse in the 630 connectome",
        ),
        lal160_161=dict(
            n_neurons=len(lal),
            synapses=int(lal_sub["Connectivity"].sum()),
            net_signed=int(lal_sub["net"].sum()),
            note="strongest annotated excitatory input to the MDN population",
        ),
    )

    return dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann,
                ann630=ann630, mdn=mdn, pin=pin, presence=presence,
                sez_all=sez_all, sez_to_mdn=sez_to_mdn, orn_all=orn_all,
                lal=lal, pfl2=pfl2, dnpe023=dnpe023)


# ---------------------------------------------------------------------------
# drive sets
# ---------------------------------------------------------------------------
def new_set(ctx: dict, name: str, label: str, category: str, roots,
            note: str) -> dict:
    roots = sorted({int(r) for r in roots if int(r) in ctx["id2i"]})
    if not roots:
        raise SystemExit(f"drive set {name!r} is empty after the 630 filter; stop.")
    return dict(id=name, label=label, category=category, roots=roots,
                note=note, selected_for=[])


def build_drive_sets(ctx: dict) -> dict:
    sets: dict[str, dict] = {}

    def add(name, label, category, roots, note):
        if name in sets:
            raise SystemExit(f"duplicate drive set id {name!r}")
        sets[name] = new_set(ctx, name, label, category, roots, note)
        return sets[name]

    add("sez_all", f"all SEZ neurons ({len(ctx['sez_all'])}) 100 Hz",
        "sensory_sez", ctx["sez_all"],
        "the SEZ population shipped with the model (sez_neurons.pickle); mass "
        "SEZ drive, no single glomerulus or cell type")
    add("sez_to_mdn",
        f"SEZ neurons presynaptic to MDN ({len(ctx['sez_to_mdn'])}) 100 Hz",
        "sensory_sez", ctx["sez_to_mdn"],
        "the direct SEZ->MDN route; net inhibitory in the 630 connectome "
        "(CB0095/CB0543 GABA plus unannotated 630-only partners)")
    add("orn_all", f"all ORNs ({len(ctx['orn_all'])}) 100 Hz",
        "sensory_olfactory", ctx["orn_all"],
        "all olfactory receptor neurons; there is no direct ORN->MDN edge, so "
        "any effect is polysynaptic and not odour-specific")
    add("lal160_161",
        f"LAL160,LAL161 ({len(ctx['lal'])}) 100 Hz",
        "moonwalker_circuit", ctx["lal"],
        "strongest annotated excitatory input to the MDN population, in the "
        "lateral accessory lobe where the moonwalker circuit is organised; the "
        "label is not proof that these are the command cells")
    add("lal_left", "LAL160,LAL161 left hemisphere 100 Hz",
        "moonwalker_circuit", [r for r in ctx["lal"]
                               if text(ctx["ann"].at[r, "side"]) == "left"],
        "unilateral LAL drive; the natural steering/backward signal is lateralised")
    add("lal_right", "LAL160,LAL161 right hemisphere 100 Hz",
        "moonwalker_circuit", [r for r in ctx["lal"]
                               if text(ctx["ann"].at[r, "side"]) == "right"],
        "unilateral LAL drive; the natural steering/backward signal is lateralised")
    add("pfl2", f"PFL2 ({len(ctx['pfl2'])}) 100 Hz", "anatomy_extra",
        ctx["pfl2"],
        "central-complex output with excitatory synapses onto MDN; anatomical "
        "control, not a sensory entry point")
    add("dnpe023", f"DNpe023 ({len(ctx['dnpe023'])}) 100 Hz", "anatomy_extra",
        ctx["dnpe023"],
        "descending neuron with a strong excitatory edge onto MDN; anatomical "
        "control, not a sensory entry point")

    # Minimal population: LAL160/161 neurons ranked by synapses onto the MDN
    # population (all four summed).
    lal_rows = ctx["pin"][ctx["pin"]["root_id"].isin(ctx["lal"])]
    ranked = (lal_rows.groupby("root_id")["Connectivity"].sum()
              .sort_values(ascending=False))
    for k in (1, 2):
        roots = [int(r) for r in ranked.index[:k]]
        sets[f"lal_top{k}"] = new_set(
            ctx, f"lal_top{k}",
            f"top {k} LAL160,L161 neuron(s) by synapses onto MDN 100 Hz",
            "moonwalker_minimal", roots,
            f"strongest {k} of {len(ranked)} LAL160,L161 neurons by synapse "
            f"count onto the four MDNs ({int(ranked.iloc[:k].sum())} synapses)")
    return sets


# ---------------------------------------------------------------------------
# shams
# ---------------------------------------------------------------------------
def choose_shams(ctx: dict, sets: dict) -> dict:
    """Random same-size shams plus a weight-matched input sham."""
    ids, id2i = ctx["ids"], ctx["id2i"]
    n = ids.size
    readout_idx = {id2i[r["root_id"]] for r in READOUTS if r["root_id"] in id2i}
    drive_idx = {id2i[r] for s in sets.values() for r in s["roots"]}
    has_direct = np.zeros(n, dtype=bool)
    has_direct[ctx["pin"]["Presynaptic_Index"].to_numpy()] = True

    pool = np.array([i for i in range(n)
                     if i not in readout_idx and i not in drive_idx
                     and not has_direct[i]], dtype=np.int64)
    if pool.size < max(SHAM_SIZES):
        raise SystemExit("not enough neurons left for the random shams; stop.")

    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    shams = {}
    for size in SHAM_SIZES:
        shams[f"sham_random_{size}"] = dict(
            indices=pool[:size], hz=100.0,
            note=(f"{size} random neurons with no direct edge to any MDN and "
                  f"not in any drive set; same size as the matching drive "
                  f"(nested with the smaller shams)"))

    # Weight-matched random input: real presynaptic partners of the MDN
    # population, matched on count, total synapses and net sign to LAL160,L161.
    # Every tested population is excluded, so the sham cannot be another known
    # driver (e.g. DNpe023); it is a random-identity input of the same weight.
    readout_roots = {r["root_id"] for r in READOUTS}
    tested_roots = {int(r) for s in sets.values() for r in s["roots"]}
    grouped = (ctx["pin"].groupby("root_id")
               .agg(syn=("Connectivity", "sum"), net=("net", "sum")))
    options = grouped[[int(r) in id2i
                       and int(r) not in readout_roots
                       and int(r) not in tested_roots
                       for r in grouped.index]]
    pool_roots = options.index.to_numpy(dtype=np.int64)
    syn = options["syn"].to_numpy(dtype=np.float64)
    net = options["net"].to_numpy(dtype=np.float64)
    ref_syn = float(ctx["pin"][ctx["pin"]["root_id"].isin(ctx["lal"])]
                    ["Connectivity"].sum())
    ref_net = float(ctx["pin"][ctx["pin"]["root_id"].isin(ctx["lal"])]
                    ["net"].sum())

    gen = np.random.default_rng(SEED + 1)
    best = None
    for _ in range(MATCHED_SEARCH):
        pick = gen.choice(pool_roots.size, size=MATCHED_SHAM_COUNT, replace=False)
        score = abs(syn[pick].sum() - ref_syn) + abs(net[pick].sum() - ref_net)
        if best is None or score < best[0]:
            best = (score, pick)
    pick = best[1]
    shams["sham_input_matched"] = dict(
        indices=np.array([id2i[int(options.index[i])] for i in pick],
                         dtype=np.int64),
        hz=100.0,
        note=(f"{MATCHED_SHAM_COUNT} random real MDN presynaptic partners "
              f"({int(syn[pick].sum())} synapses, net {int(net[pick].sum())}) "
              f"matched on count and weight to LAL160,L161 -> MDN "
              f"({int(ref_syn)} synapses, net {int(ref_net)}); same size and "
              f"same weight, random identity"))
    return shams


# ---------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------
def build_conditions(ctx: dict, sets: dict, shams: dict) -> list[dict]:
    conds = []

    def to_index(roots) -> np.ndarray:
        return np.array(sorted({ctx["id2i"][int(r)] for r in roots}),
                        dtype=np.int64)

    def add(cid, kind, category, label, indices, hz, note):
        conds.append(dict(
            id=cid, kind=kind, category=category, label=label,
            indices=np.asarray(indices, dtype=np.int64),
            hz=float(hz), note=note, expect=[r["name"] for r in MDN_READOUTS],
        ))

    add("rest", "control", "control", "no stimulation", [], 0.0,
        "noise floor of the model; the network starts at rest")
    add("direct_mdn_100", "control", "readout_check",
        "the four MDNs driven directly at 100 Hz",
        to_index([m["root_id"] for m in ctx["mdn"]]), 100.0,
        "the readout neuron itself receives the Poisson drive")
    add("direct_mdn_150", "control", "readout_check",
        "the four MDNs driven directly at 150 Hz",
        to_index([m["root_id"] for m in ctx["mdn"]]), 150.0,
        "the readout neuron itself receives the Poisson drive")

    order = ["sez_all", "sez_to_mdn", "orn_all",
             "lal160_161", "lal_left", "lal_right",
             "pfl2", "dnpe023", "lal_top1", "lal_top2"]
    for name in order:
        s = sets[name]
        add(s["id"], "drive", s["category"], s["label"],
            to_index(s["roots"]), 100.0, s["note"])
    for name, sham in shams.items():
        add(name, "sham", "sham", sham["note"], sham["indices"], sham["hz"],
            sham["note"])
    for c in conds:
        if c["indices"].size and int(c["indices"].max()) >= ctx["ids"].size:
            raise SystemExit(f"condition {c['id']}: drive indices are not model indices")
    return conds


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def drive_input_to_mdn(ctx: dict, roots: list[int]) -> dict:
    """Synapses and net weight that a drive set delivers to each MDN."""
    if not roots:
        return {m["name"]: dict(synapses=0, net_signed=0) for m in ctx["mdn"]}
    keep = np.isin(ctx["pin"]["root_id"], np.asarray(roots, dtype=np.int64))
    sub = ctx["pin"][keep]
    out = {}
    for m in ctx["mdn"]:
        rows = sub[sub["Postsynaptic_Index"] == m["idx"]]
        out[m["name"]] = dict(
            synapses=int(rows["Connectivity"].sum()),
            net_signed=int(rows["net"].sum()),
        )
    return out


def readout_rows(ctx: dict, result: dict, cond: dict) -> list[dict]:
    rows = []
    drive = set(int(x) for x in cond["indices"])
    for spec in READOUTS:
        idx = ctx["id2i"].get(spec["root_id"])
        if idx is None:
            continue
        times = result["readout_times"][idx]
        count = int(times.size)
        rows.append(dict(
            name=spec["name"],
            root_id=spec["root_id"],
            family=spec["family"],
            primary=bool(spec["primary"]),
            side=spec.get("side"),
            annotation=spec["annotation"],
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
    driven = cond["indices"]
    entry = dict(
        id=cond["id"], kind=cond["kind"], category=cond["category"],
        label=cond["label"], note=cond["note"],
        drive=dict(
            n_neurons=int(driven.size),
            rate_hz=float(cond["hz"]),
            root_ids=([int(ctx["ids"][i]) for i in driven]
                      if driven.size <= 200 else None),
            measured_mean_rate_hz=(
                round(float(counts[driven].mean() / DURATION_S), 2)
                if driven.size else 0.0),
            input_to_mdn=(
                drive_input_to_mdn(ctx, [int(ctx["ids"][i]) for i in driven])
                if driven.size else None),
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
    entry["firing_mdn"] = [r["name"] for r in entry["readouts"]
                           if r["primary"] and r["response"]]
    return entry


# ---------------------------------------------------------------------------
# summary and verdict
# ---------------------------------------------------------------------------
def summarise(doc: dict) -> dict:
    """Readout validation, drivers, laterality, minimal population, verdict."""
    conds = {c["id"]: c for c in doc["conditions"]}
    mdn = [r["name"] for r in doc["readouts"]
           if r["family"] == "backward" and r["primary"]]

    def rows(cid: str, name: str) -> dict | None:
        cond = conds.get(cid)
        if cond is None:
            return None
        return next((r for r in cond["readouts"] if r["name"] == name), None)

    def spikes(cid: str, name: str) -> int | None:
        row = rows(cid, name)
        return None if row is None else int(row["spikes"])

    def total(cid: str, names) -> int:
        return int(sum(spikes(cid, n) or 0 for n in names))

    # 1. Readout validation: drive the MDN itself.
    checks = {}
    for cid in ("direct_mdn_100", "direct_mdn_150"):
        if cid not in conds:
            continue
        fired = {n: spikes(cid, n) for n in mdn}
        checks[cid] = dict(
            spikes=fired,
            rate_hz={n: (rows(cid, n) or {}).get("rate_hz") for n in mdn},
            latency_ms={n: (rows(cid, n) or {}).get("latency_ms") for n in mdn},
            spiked_any=any((v or 0) >= MIN_SPIKES for v in fired.values()),
            spiked_all=all((v or 0) >= MIN_SPIKES for v in fired.values()),
        )
    readout_ok = checks.get("direct_mdn_100", {}).get("spiked_all")

    # 2. Sham ceiling per MDN.  The global max is reported for context, but a
    #    driver is compared with the sham of the nearest size: a 4-neuron LAL
    #    drive must not have to beat a 2,221-neuron random mass drive.  Small
    #    LAL drives also have to beat the weight-matched input sham.
    sham_conditions = [c for c in doc["conditions"] if c["kind"] == "sham"]
    sham_by_cid = {
        c["id"]: {name: (spikes(c["id"], name) or 0) for name in mdn}
        for c in sham_conditions
    }
    sham_max = {}
    sham_worst = {}
    for name in mdn:
        values = [(c["id"], sham_by_cid[c["id"]][name]) for c in sham_conditions]
        if values:
            cid, value = max(values, key=lambda x: x[1])
            sham_max[name] = int(value)
            sham_worst[name] = cid
        else:
            sham_max[name] = 0
            sham_worst[name] = None
    matched_sham = {n: spikes("sham_input_matched", n) for n in mdn}
    rest_max = {n: (spikes("rest", n) or 0) for n in mdn}

    def nearest_size(n_neurons: int) -> int:
        return min(SHAM_SIZES, key=lambda s: (abs(s - n_neurons), s))

    def reference_sham(name: str, n_neurons: int, category: str) -> tuple[str, int]:
        cid = f"sham_random_{nearest_size(n_neurons)}"
        value = sham_by_cid.get(cid, {}).get(name, 0)
        if category.startswith("moonwalker"):
            matched = sham_by_cid.get("sham_input_matched", {}).get(name, 0)
            if matched > value:
                return "sham_input_matched", int(matched)
        return cid, int(value)

    # 3. Every drive that reaches >= 3 spikes on an MDN.
    drivers = {n: [] for n in mdn}
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        for name in mdn:
            spk = spikes(c["id"], name)
            if spk is None or spk < MIN_SPIKES:
                continue
            other_families = sorted({
                r["family"] for r in c["readouts"]
                if not r["primary"] and r["response"]
                and r["family"] in DN_FAMILIES})
            other_names = sorted({
                r["name"] for r in c["readouts"]
                if not r["primary"] and r["response"]
                and r["family"] in DN_FAMILIES})
            best_sham_cid, best_sham = reference_sham(
                name, c["drive"]["n_neurons"], c["category"])
            beats_sham = spk > SPECIFIC_MARGIN * best_sham if best_sham else spk > 0
            beats_matched = (
                (matched_sham.get(name) or 0) < MIN_SPIKES
                or spk > SPECIFIC_MARGIN * (matched_sham.get(name) or 0))
            row = rows(c["id"], name) or {}
            input_to = (c["drive"].get("input_to_mdn") or {}).get(name, {})
            drivers[name].append(dict(
                mdn=name, condition=c["id"], category=c["category"],
                n_neurons=c["drive"]["n_neurons"],
                spikes=int(spk), rate_hz=row.get("rate_hz"),
                latency_ms=row.get("latency_ms"),
                synapses_from_drive=input_to.get("synapses"),
                net_from_drive=input_to.get("net_signed"),
                other_dn_families_firing=other_families,
                other_dns_firing=other_names,
                best_sham=best_sham, best_sham_condition=best_sham_cid,
                beats_best_sham=bool(beats_sham),
                beats_weight_matched_sham=bool(beats_matched),
                specific=bool(beats_sham and not other_families),
            ))
    for name in mdn:
        drivers[name].sort(key=lambda d: (-d["spikes"], d["n_neurons"]))

    # 4. Minimal population: smallest drive set that reaches threshold.
    candidates = []
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        for name in mdn:
            spk = spikes(c["id"], name)
            if spk is None or spk < MIN_SPIKES:
                continue
            entry = next(d for d in drivers[name] if d["condition"] == c["id"])
            candidates.append(dict(
                condition=c["id"], mdn=name, category=c["category"],
                n_neurons=c["drive"]["n_neurons"], spikes=int(spk),
                rate_hz=entry["rate_hz"], latency_ms=entry["latency_ms"],
                specific=entry["specific"], note=c["note"]))

    def smallest(items):
        return (min(items, key=lambda d: (d["n_neurons"], -d["spikes"]))
                if items else None)

    minimal = dict(
        any_mdn=smallest(candidates),
        per_mdn={name: smallest([c for c in candidates if c["mdn"] == name])
                 for name in mdn},
        smallest_specific=smallest([c for c in candidates if c["specific"]]),
        smallest_natural_sensory=smallest([
            c for c in candidates if c["category"] in NATURAL_CATEGORIES]),
        smallest_moonwalker=smallest([
            c for c in candidates if c["category"].startswith("moonwalker")]),
        smallest_central=smallest([
            c for c in candidates if c["category"] in
            ("moonwalker_circuit", "moonwalker_minimal", "anatomy_extra")]),
        smallest_anatomy_extra=smallest([
            c for c in candidates if c["category"] == "anatomy_extra"]),
    )

    # 5. Laterality per condition and for the unilateral LAL drives.
    laterality = {}
    for c in doc["conditions"]:
        laterality[c["id"]] = dict(
            left=total(c["id"], MDN_LEFT),
            right=total(c["id"], MDN_RIGHT),
            per_mdn={n: (spikes(c["id"], n) or 0) for n in mdn},
        )

    # 6. Verdict.  A natural sensory route has to be demonstrably specific;
    #    direct and central drives only make the readout PARTIAL.
    natural = [d for name in mdn for d in drivers[name]
               if d["category"] in NATURAL_CATEGORIES]
    natural_specific = [d for d in natural if d["specific"]]
    central = [d for name in mdn for d in drivers[name]
               if d["category"] in ("moonwalker_circuit", "moonwalker_minimal",
                                    "anatomy_extra")]

    def fmt(items, k=3):
        best = {}
        for item in items:
            best.setdefault(item["mdn"], item)
        return ", ".join(
            f"{d['mdn']} {d['spikes']} spk ({d['condition']}, "
            f"{d['rate_hz']:.0f} Hz, {d['latency_ms']} ms)"
            for d in list(best.values())[:k]) or "none"

    if doc["presence"]["n_in_630"] == 0:
        code, reason = "NO-GO", (
            "No MDN neuron is annotated with cell_type/hemibrain_type MDN in "
            "the 630 model; there is no readout to stimulate.")
    elif readout_ok is False:
        code, reason = "NO-GO", (
            "The MDN readout does not fire under direct 100 Hz drive; the "
            "stimulation or the recorded ids are wrong, so no pathway result "
            "is interpretable.")
    elif natural_specific:
        code = "GO"
        top = [d for d in natural_specific if d["mdn"] == natural_specific[0]["mdn"]]
        reason = (
            "A natural sensory route fires the MDN specifically: "
            + fmt(top) + "; no other DN family fired and the size-matched "
            "sham stayed below the 25 % margin.")
    elif natural:
        code = "PARTIAL"
        reason = (
            "SEZ/olfaction can fire the MDN, but not specifically: "
            + fmt(natural) + ". Either another DN family fired or the "
            "size-matched (or weight-matched) sham reached the same MDN, so "
            "this is reachability, not a backward-walking command.")
    elif central:
        code = "PARTIAL"
        lal_drivers = [d for d in central
                       if d["category"].startswith("moonwalker")]
        reason = (
            "SEZ and olfactory drive do not reach the MDN in 1 s, but the "
            "readout is valid and an annotated central population drives it: "
            + fmt(lal_drivers or central) + ". The minimal working population "
            "is reported; the LAL160,L161 input is anatomical, not a sensory "
            "entry point.")
    else:
        code = "NO-GO", (
            "The MDN readout is valid but no tested annotated population drove "
            "it above 3 spikes in 1 s.")

    return dict(
        mdn_present=bool(doc["presence"]["n_in_630"]),
        n_mdn=doc["presence"]["n_in_630"],
        readout_validation=checks,
        readout_ok=readout_ok,
        rest_max_spikes=rest_max,
        sham_max_spikes=sham_max,
        worst_sham=sham_worst,
        weight_matched_sham_spikes=matched_sham,
        drivers=drivers,
        minimal_population=minimal,
        laterality=laterality,
        natural_sensory_drivers=natural,
        central_drivers=central,
        verdict=dict(code=code, reason=reason, criteria=dict(
            response_min_spikes=MIN_SPIKES,
            specific_margin=SPECIFIC_MARGIN,
            sham_rule=("driver must beat the random sham of the nearest size "
                       "on the same MDN (and, for LAL160,L161 drives, the "
                       "weight-matched random-input sham), and must not fire "
                       "a DN of the turning/forward/escape/grooming families"),
            natural_routes=["SEZ (all / direct to MDN)", "olfactory ORNs"],
            readout_ok=readout_ok,
        )),
    )


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_presence(doc: dict) -> None:
    p = doc["presence"]
    print(f"\nMDN presence: {p['n_in_630']}/{p['n_783']} in 630 "
          f"({p['n_left']} left, {p['n_right']} right), "
          f"630 cell_type DNpe078: {p['n_dnpe078_630']}; "
          f"'moonwalker' hits in the annotations: {p['moonwalker_string_hits']}")
    print(f"{'MDN':7s} {'root_id':>18s} {'side':5s} {'in_syn':>7s} "
          f"{'net':>6s} {'npre':>5s}  top presynaptic (synapses)")
    for m in p["mdn"]:
        top = ", ".join(f"{t['cell_type'] or '630-only'} {t['synapses']}"
                        for t in m["top_presynaptic"][:5])
        print(f"{m['name']:7s} {m['root_id']:18d} {str(m['side']):5s} "
              f"{m['in_synapses']:7d} {m['in_net_signed']:6d} "
              f"{m['n_presynaptic']:5d}  {top}")
    r = p["routes"]
    print(f"SEZ->MDN: {r['sez_to_mdn']['n_neurons']} neurons, "
          f"{r['sez_to_mdn']['synapses']} synapses, net "
          f"{r['sez_to_mdn']['net_signed']:+d} "
          f"(exc {r['sez_to_mdn']['excitatory_synapses']}, "
          f"inh {r['sez_to_mdn']['inhibitory_synapses']})")
    print(f"ORN->MDN: {r['orn_to_mdn']['n_neurons']} direct synapses")
    print(f"LAL160,L161->MDN: {r['lal160_161']['n_neurons']} neurons, "
          f"{r['lal160_161']['synapses']} synapses, net "
          f"{r['lal160_161']['net_signed']:+d}")


def print_table(doc: dict) -> None:
    print(f"\n{'condition':22s} {'MDN':7s} {'side':5s} {'spikes':>6s} "
          f"{'Hz':>6s} {'lat_ms':>7s}  verdict")
    print("-" * 72)
    for c in doc["conditions"]:
        mdn_rows = [r for r in c["readouts"] if r["primary"]]
        for r in mdn_rows:
            lat = f"{r['latency_ms']:.1f}" if r["latency_ms"] is not None else "-"
            hit = "fire" if r["response"] else "-"
            print(f"{c['id'][:22]:22s} {r['name']:7s} {str(r['side']):5s} "
                  f"{r['spikes']:6d} {r['rate_hz']:6.1f} {lat:>7s}  {hit}")

    s = doc["summary"]
    print("\nreadout validation (direct drive of the MDN itself)")
    for cid, check in s["readout_validation"].items():
        text = ", ".join(f"{n} {v} spk" for n, v in check["spikes"].items())
        print(f"  {cid:18s} {text}")

    print("\nsham ceiling and weight-matched sham (spikes per MDN)")
    print(f"  {'MDN':7s} {'best sham':>9s} {'condition':22s} {'matched sham':>13s}")
    for name in s["weight_matched_sham_spikes"]:
        print(f"  {name:7s} {s['sham_max_spikes'].get(name, 0):9d} "
              f"{str(s['worst_sham'].get(name)):22s} "
              f"{str(s['weight_matched_sham_spikes'].get(name)):>13s}")

    print("\ndrivers (>= 3 spikes in 1 s), strongest first")
    for name, entries in s["drivers"].items():
        if not entries:
            print(f"  {name:7s} none")
            continue
        for d in entries[:5]:
            other = ",".join(d["other_dn_families_firing"]) or "-"
            print(f"  {name:7s} {d['condition']:22s} n={d['n_neurons']:4d} "
                  f"{d['spikes']:5d} spk {d['rate_hz']:5.1f} Hz "
                  f"lat {d['latency_ms']} ms  other={other}  "
                  f"specific={d['specific']}")

    m = s["minimal_population"]
    print("\nminimum that works (direct drive excluded)")
    for key, value in m.items():
        if key == "per_mdn":
            continue
        if value is None:
            print(f"  {key:26s} none")
        else:
            print(f"  {key:26s} {value['condition']:22s} n={value['n_neurons']:4d} "
                  f"{value['spikes']:5d} spk ({value['mdn']}) "
                  f"{value['rate_hz']:5.1f} Hz lat {value['latency_ms']} ms "
                  f"specific={value['specific']}")
    for name, value in m["per_mdn"].items():
        if value is None:
            print(f"    {name:7s} none")
        else:
            print(f"    {name:7s} {value['condition']:22s} "
                  f"n={value['n_neurons']:4d} {value['spikes']:5d} spk "
                  f"lat {value['latency_ms']} ms")

    print("\nlaterality (MDN spikes, left vs right)")
    for cid in ("lal_left", "lal_right", "lal160_161", "lal_top1",
                "sez_all", "orn_all"):
        if cid not in s["laterality"]:
            continue
        lat = s["laterality"][cid]
        print(f"  {cid:22s} left {lat['left']:4d}  right {lat['right']:4d}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--annotations-630", default=str(DEFAULT_ANNOTATIONS_630))
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", default=None,
                        help="run only conditions whose id or category starts with this")
    parser.add_argument("--list", action="store_true",
                        help="list conditions and exit")
    parser.add_argument("--from-json", default=None,
                        help="recompute summary and verdict from an existing "
                             "result file without simulating")
    args = parser.parse_args(argv)

    if args.from_json:
        src = Path(args.from_json)
        doc = json.loads(src.read_text(encoding="utf-8"))
        doc.setdefault("source", {})["engine"] = ENGINE_NOTE
        doc["summary"] = summarise(doc)
        doc["verdict"] = doc["summary"]["verdict"]
        doc["summary_recomputed_utc"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        out = Path(args.out) if args.out else src
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print_table(doc)
        print(f"\nverdict: {doc['verdict']['code']} - {doc['verdict']['reason']}")
        print(f"\nRecomputed {out}")
        return 0

    t_start = time.time()
    ctx = resolve(args)
    print(f"neurons: {ctx['ids'].size:,}   MDN in 630: {len(ctx['mdn'])}")

    # Step 1 stop rule: no MDN in the model.
    if not ctx["mdn"]:
        doc = {
            "schema": 1,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "partial_run": False,
            "only": None,
            "question": ("Do the moonwalker descending neurons (MDN) exist in the "
                         "FlyWire 630 model, can a natural input drive them, and "
                         "is the readout usable?"),
            "source": {
                "model": "Shiu et al. (2024) FlyWire 630 LIF model",
                "model_dir": str(ctx["model_dir"]),
                "connectivity": ec.CONNECTIVITY_FILE,
                "annotations_783": str(Path(args.annotations)),
            },
            "presence": {
                "n_783": 0, "n_in_630": 0, "n_left": 0, "n_right": 0,
                "n_dnpe078_630": 0, "moonwalker_string_hits": 0,
                "mdn": [], "note": "No MDN in the official annotations.",
            },
            "readouts": [dict(name=r["name"], root_id=r["root_id"],
                              family=r["family"], primary=bool(r["primary"]),
                              annotation=r["annotation"]) for r in READOUTS],
            "conditions": [],
            "limitations": [
                "The 630 model is a reconstruction; absence is a statement about "
                "this release, not about the fly.",
            ],
        }
        doc["summary"] = summarise(doc)
        doc["verdict"] = doc["summary"]["verdict"]
        out = Path(args.out) if args.out else DEFAULT_OUT
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print(f"\nverdict: {doc['verdict']['code']} - {doc['verdict']['reason']}")
        print(f"\nWrote {out}")
        return 0

    sets = build_drive_sets(ctx)
    shams = choose_shams(ctx, sets)
    conditions = build_conditions(ctx, sets, shams)
    print(f"drive sets: {len(sets)}   conditions: {len(conditions)}")

    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not args.only
        else DEFAULT_OUT.with_name(f"dn_mdn_stimulation_{slug(args.only)}.json"))

    if args.list:
        for c in conditions:
            print(f"{c['id']:22s} {c['kind']:7s} {c['category']:20s} "
                  f"n={c['indices'].size:5d} {c['hz']:5.0f} Hz  {c['label']}")
        print(f"\nwould write {out_path}")
        return 0

    if args.only:
        conditions = [c for c in conditions
                      if c["id"].startswith(args.only)
                      or c["category"].startswith(args.only)]
        if not conditions:
            print(f"no condition matches --only {args.only}", file=sys.stderr)
            return 2
        print(f"--only {args.only}: {len(conditions)} conditions")

    t0 = time.time()
    pre, post, exc, con = ec.load_edges(ctx["model_dir"])
    weight = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    ctx["pre"], ctx["post"] = pre, post
    print(f"synapses: {pre.size:,}   load {time.time() - t0:.1f}s")

    readout_idx = [ctx["id2i"][r["root_id"]] for r in READOUTS
                   if r["root_id"] in ctx["id2i"]]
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
        hits = ", ".join(f"{r['name']} {r['spikes']}"
                         for r in entry["readouts"]
                         if r["primary"] and r["spikes"] > 0) or "no MDN fired"
        print(f"{time.time() - t0:.0f}s  {hits}  "
              f"({entry['network']['active_neurons']} active)")

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(args.only),
        "only": args.only,
        "question": ("Do the moonwalker descending neurons (MDN) exist in the "
                     "FlyWire 630 model, can a natural input (SEZ / olfaction) "
                     "drive them, and is the readout usable for the study?"),
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(ctx["model_dir"]),
            "connectivity": ec.CONNECTIVITY_FILE,
            "annotations_783": str(Path(args.annotations)),
            "annotations_630": (str(Path(args.annotations_630))
                                if Path(args.annotations_630).exists() else None),
            "engine": ENGINE_NOTE,
            "note": ("1 trial x 1 s per condition, full 127,400-neuron network, "
                     "Poisson drive into v with weight w_syn*250 as in model.py "
                     "poi()."),
        },
        "parameters": {
            "duration_s": DURATION_S, "dt_ms": DT_MS, "seed": SEED,
            "v_rest_mv": ec.V_REST_MV, "v_threshold_mv": ec.V_THRESH_MV,
            "tau_membrane_ms": ec.T_MEMBRANE_MS, "tau_synapse_ms": ec.TAU_MS,
            "t_refractory_ms": ec.T_REFRACTORY_MS,
            "synaptic_delay_ms": ec.T_DELAY_MS,
            "w_syn_mv": ec.W_SYN_MV, "poisson_weight_mv": ec.W_SYN_MV * ec.F_POI,
            "response_min_spikes": MIN_SPIKES,
            "specific_margin": SPECIFIC_MARGIN,
            "sham_sizes": list(SHAM_SIZES),
        },
        "presence": ctx["presence"],
        "readouts": [dict(name=r["name"], root_id=r["root_id"],
                          family=r["family"], side=r.get("side"),
                          primary=bool(r["primary"]),
                          annotation=r["annotation"]) for r in READOUTS],
        "drive_sets": {
            name: dict(
                label=s["label"], category=s["category"],
                n_neurons=len(s["roots"]), note=s["note"],
                input_to_mdn=drive_input_to_mdn(ctx, s["roots"]),
                root_ids=(s["roots"] if len(s["roots"]) <= 200 else None),
            )
            for name, s in sets.items()
        },
        "conditions": entries,
    }
    # Write the raw results before the summary: a summary bug must not throw
    # away seven minutes of simulation (recover with --from-json).
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdict"]
    if args.only:
        doc["verdict"]["reason"] = (
            f"PARTIAL RUN (--only {args.only}); this verdict only covers the "
            f"conditions that ran. " + doc["verdict"]["reason"])

    doc["limitations"] = [
        "Single trial per condition: the Poisson drive is fixed by the seed, so "
        "there is no trial-to-trial error bar.",
        "The 100 Hz population drive uses the model's Poisson weight w_syn*250 "
        "= 68.75 mV per event. A single presynaptic spike can already cross the "
        "7 mV threshold, so population drive is a reachability test, not the "
        "natural gain of the circuit.",
        "Driving a whole cell_type at a fixed rate is not the natural stimulus. "
        "A positive result proves that the pathway exists; a negative result "
        "means silence in this 630 model in 1 s, not in the fly.",
        "The 630 model is brain-only: there is no VNC and no leg motor output, "
        "so the readout is the MDN spike, not backward walking. The behavioural "
        "claim must come from the published MDN physiology, not from this test.",
        "LAL160,L161 is the strongest annotated excitatory input to the MDN "
        "population, but it is not proven to be the moonwalker command cell. "
        "'Moonwalker' is not a cell-type label in the FlyWire annotations; MDN "
        "is the only moonwalker-related label.",
        "SEZ->MDN is net inhibitory in the 630 connectome (CB0095/CB0543 GABA "
        "and unannotated partners), so a mass SEZ drive can fire the MDN only "
        "by disinhibiting other paths; a positive SEZ result would not prove a "
        "direct excitatory SEZ->MDN synapse.",
        "There is no direct ORN->MDN synapse; any olfactory effect is "
        "polysynaptic and not odour-specific.",
        "The weight-matched sham controls for input mass, not for the identity "
        "of the LAL neurons. If it also fires the MDN, the readout cannot "
        "distinguish inputs by identity at this drive strength.",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    print_presence(doc)
    print_table(doc)
    v = doc["verdict"]
    print(f"\nverdict: {v['code']} - {v['reason']}")
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
