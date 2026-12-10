#!/usr/bin/env python3
"""Taste stimulation test: do water / bitter / salt (Ir94e) GRNs drive MN9?

Question
--------
The Unity build already uses the sugar -> SEZ -> MN9 feeding pathway
(3,536 neurons, ``neural/extract_circuit.py``) from Shiu et al. (2024).
The same paper also models labellar water, bitter and Ir94e (salt) gustatory
receptor neurons (GRNs).  This script asks, in the FlyWire 630 model:

  1. Which GRNs are the water / bitter / Ir94e populations?  The drive lists
     are the official labellar lists shipped with the model
     (``figures.ipynb``: ``neu_water``, ``neu_bitter``, ``neu_ir94e``), cross-
     checked against the FlyWire annotations in ``flywire_annotations``
     (``supp1.tsv`` and ``supp1_v110.tsv``).  Annotation-defined populations
     (``cell_sub_class`` = water / bitter / high_salt/heavy_metal) are reported
     and also stimulated at 100 Hz as a sensitivity check, because the two
     definitions do not coincide (see "presence" in the output JSON).
  2. Does driving each population at 50 / 100 / 200 Hz for 1 s excite MN9
     (720575940660219265, the proboscis motor neuron of the feeding circuit)?
  3. Does co-driving a taste population with sugar change the MN9 response
     (inhibition / enhancement relative to sugar alone at the same rate)?
  4. Controls: no drive, MN9 driven directly (readout check), sugar alone
     (positive control), size-matched random shams (18 / 21 neurons at
     100 and 200 Hz), and sugar + size-matched random sham at 100 Hz
     (the correct control for a combo inhibition claim).

Method
------
Reuses the validated 1 s engine of ``neural/stimulate_dn_test.py``, which in
turn reuses the loader, LIF constants and simulation logic of
``neural/extract_circuit.py`` (``ec.load_neuron_ids``, ``ec.load_edges``,
model.py parameters; Poisson drive into v with weight w_syn * 250, no
refractory period for driven neurons, dt = 0.1 ms, full 127,400-neuron
network, 1 trial x 1 s per condition).  Combo conditions drive both
populations at the *same* rate (100 + 100 Hz, or 200 + 200 Hz) because the
reused engine has a single Poisson rate; every combo is therefore compared
with sugar alone at that same rate.  Shiu et al. used independent rates for
the two inputs (r_poi / r_poi2); that mixed-rate design is not reproduced
here and is stated as a limitation.

Verdict rule (per taste pathway, and overall)
---------------------------------------------
  GO      : at 100 Hz the population either fires MN9 alone (>= 3 spikes,
            beating the size-matched sham by > 25 %), or cleanly modulates
            sugar (combo ratio <= 0.5 or >= 1.5 vs sugar alone at 100 Hz,
            while sugar + size-matched sham does not show the same change).
  PARTIAL : an effect exists but only at 200 Hz, or at 100 Hz without
            beating the sham / sugar+sham control, or only for an
            annotation-defined set or an annotated subpopulation.
  NO-GO   : no alone excitation and no combo modulation at any tested
            rate, despite sugar 100 Hz and direct MN9 drive firing.
The output JSON also reports, per pathway, the smallest taste population
(neurons and rate) that produces a clean excitatory or modulatory effect.

Usage
-----
    py -3 neural/stimulate_taste_test.py --list
    py -3 neural/stimulate_taste_test.py
    py -3 neural/stimulate_taste_test.py --only water_100,sugar_100
    py -3 neural/stimulate_taste_test.py --only combo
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
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract_circuit as ec  # noqa: E402  (loader and model constants)
import stimulate_dn_test as sdt  # noqa: E402  (validated 1 s engine, built on extract_circuit)

DEFAULT_MODEL_DIR = sdt.DEFAULT_MODEL_DIR
DEFAULT_ANNOTATIONS = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\flywire_annotations\supp1.tsv"
)
DEFAULT_ANNOTATIONS_630 = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\flywire_annotations\supp1_v110.tsv"
)
DEFAULT_OUT = HERE / "data" / "dn_taste_stimulation.json"

DURATION_S = sdt.DURATION_S      # 1.0 s, one trial
DT_MS = sdt.DT_MS                # 0.1 ms
SEED = sdt.SEED                  # 20261210
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES  # >= 3 spikes in 1 s is a response
SPECIFIC_MARGIN = 1.25           # a driver must beat the best sham by 25 %
INHIBIT_RATIO = 0.5              # combo <= 50 % of sugar alone = inhibition
ENHANCE_RATIO = 1.5              # combo >= 150 % of sugar alone = enhancement
MN9_ID = ec.MN9_ID

# ---------------------------------------------------------------------------
# Official labellar GRN lists from the Shiu et al. (2024) model repository
# (figures.ipynb: neu_sugar / neu_bitter / neu_ir94e / neu_water).  Sugar is
# the same 21 ids as extract_circuit.SUGAR_GRNS.  All four lists are pairwise
# disjoint and every id is present in the 630 model (checked in resolve()).
# ---------------------------------------------------------------------------
BITTER_SHIU = (
    720575940621778381, 720575940602353632, 720575940617094208, 720575940619197093,
    720575940626287336, 720575940618600651, 720575940627692048, 720575940630195909,
    720575940646212996, 720575940610483162, 720575940645743412, 720575940627578156,
    720575940622298631, 720575940621008895, 720575940629146711, 720575940610259370,
    720575940610481370, 720575940619028208, 720575940614281266, 720575940613061118,
    720575940604027168,
)  # 21, labellar bitter GRNs
IR94E_SHIU = (
    720575940614211295, 720575940638218173, 720575940628832256, 720575940626016017,
    720575940621375231, 720575940612920386, 720575940614273292, 720575940628198503,
    720575940626241636, 720575940619387814, 720575940624604560, 720575940615274425,
    720575940610683315, 720575940627265265, 720575940624079544, 720575940629211607,
    720575940615089369, 720575940631082124,
)  # 18, labellar Ir94e (salt) GRNs
WATER_SHIU = (
    720575940612950568, 720575940631898285, 720575940606002609, 720575940612579053,
    720575940622902535, 720575940616177458, 720575940660292225, 720575940622486922,
    720575940613786774, 720575940629852866, 720575940625861168, 720575940613996959,
    720575940617857694, 720575940644965399, 720575940625203504, 720575940630553415,
    720575940635172191, 720575940634796536,
)  # 18, labellar water GRNs

SHIU_SETS = {
    "sugar_shiu": tuple(ec.SUGAR_GRNS),
    "bitter_shiu": BITTER_SHIU,
    "salt_ir94e_shiu": IR94E_SHIU,
    "water_shiu": WATER_SHIU,
}

READOUTS = [
    dict(name="MN9", root_id=MN9_ID, family="feeding", primary=True,
         annotation="CB0701, right; proboscis motor neuron (feeding readout)"),
]

# pathway key -> condition-id fragments and sham size.  Combo condition ids
# use the short suffix (water / bitter / salt); single ids use the prefix.
PATHWAYS = [
    dict(key="water", label="water", set_id="water_shiu", prefix="water",
         combo_suffix="water", sham_size=18, ann_condition="ann_water_100",
         ann_set="ann_water",
         sub_conditions=[("sub_water_lb3a_100", "sub_water_lb3a"),
                         ("sub_water_lb3c_100", "sub_water_lb3c")]),
    dict(key="bitter", label="bitter", set_id="bitter_shiu", prefix="bitter",
         combo_suffix="bitter", sham_size=21, ann_condition="ann_bitter_100",
         ann_set="ann_bitter", sub_conditions=[]),
    dict(key="salt_ir94e", label="salt (Ir94e)", set_id="salt_ir94e_shiu",
         prefix="salt_ir94e", combo_suffix="salt", sham_size=18,
         ann_condition="ann_highsalt_100", ann_set="ann_highsalt",
         sub_conditions=[("sub_ir94e_lb1e_100", "sub_ir94e_lb1e"),
                         ("sub_ir94e_lb2_100", "sub_ir94e_lb2")]),
]

ANNOTATION_COLUMNS = [
    "root_id", "super_class", "cell_class", "cell_sub_class", "cell_type",
    "hemibrain_type", "side", "top_nt",
]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    value = str(value)
    return None if value in ("", "nan", "NaN") else value


def slug(value: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in value).strip("_").lower()


def load_annotation_table(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, sep="\t", nrows=0)
    columns = [c for c in ANNOTATION_COLUMNS if c in header.columns]
    df = pd.read_csv(path, sep="\t", low_memory=False, usecols=columns)
    df = df.drop_duplicates("root_id").set_index("root_id")
    for column in ANNOTATION_COLUMNS[1:]:
        if column not in df.columns:
            df[column] = np.nan
    return df


def breakdown(ann: pd.DataFrame, roots: list[int], column: str) -> dict:
    present = [r for r in roots if r in ann.index]
    if not present:
        return {}
    values = ann.loc[present, column].astype(object)
    out: dict[str, int] = {}
    for value in values:
        key = text(value) or "unannotated"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def agg_edges(df: pd.DataFrame) -> dict:
    if df is None or len(df) == 0:
        return dict(n_edges=0, n_presynaptic_neurons=0, synapses=0,
                    net_signed=0, excitatory_synapses=0, inhibitory_synapses=0)
    return dict(
        n_edges=int(len(df)),
        n_presynaptic_neurons=int(df["root_id"].nunique()),
        synapses=int(df["Connectivity"].sum()),
        net_signed=int(df["net"].sum()),
        excitatory_synapses=int(df.loc[df["Excitatory"] == 1, "Connectivity"].sum()),
        inhibitory_synapses=int(df.loc[df["Excitatory"] == -1, "Connectivity"].sum()),
    )


# ---------------------------------------------------------------------------
# resolution: ids, annotations, MN9 connectivity, drive sets
# ---------------------------------------------------------------------------
def resolve(args: argparse.Namespace) -> dict:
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
    if MN9_ID not in id2i:
        raise SystemExit(f"MN9 ({MN9_ID}) missing from the 630 list; stop.")

    # --- Shiu lists: present in 630, pairwise disjoint -------------------
    seen: set[int] = set()
    for name, roots in SHIU_SETS.items():
        absent = [r for r in roots if r not in id2i]
        if absent:
            raise SystemExit(f"{name}: ids missing from 630: {absent}; stop.")
        overlap = seen & set(roots)
        if overlap:
            raise SystemExit(f"{name}: overlaps an earlier Shiu set: {sorted(overlap)}")
        seen.update(roots)

    # --- annotations --------------------------------------------------------
    ann = load_annotation_table(Path(args.annotations))
    ann630_path = Path(args.annotations_630)
    ann630 = load_annotation_table(ann630_path) if ann630_path.exists() else None
    ann_in630 = ann[ann.index.isin(id2i.keys())]

    # Annotation-defined (supp1.tsv cell_sub_class) populations inside 630.
    # (There is no annotation-defined Ir94e set; see the Ir94e search below.)
    def ann_roots(subclass: str) -> list[int]:
        return sorted(int(r) for r in ann_in630.index[ann_in630["cell_sub_class"] == subclass])

    ann_sets = {
        "ann_water": ann_roots("water"),
        "ann_bitter": ann_roots("bitter"),
        "ann_highsalt": ann_roots("high_salt/heavy_metal"),
        "ann_sugar": ann_roots("sugar"),
        "ann_sugar_low_salt": ann_roots("sugar/low_salt"),
        "ann_water_pn": ann_roots("water_PN"),
    }

    # Annotated subpopulations of the Shiu water / Ir94e lists (supp1 cell_type).
    def ann_type(root_id: int, column: str = "cell_type") -> str | None:
        if root_id not in ann.index:
            return None
        return text(ann.at[root_id, column])

    sub_sets = {
        "sub_water_lb3a": sorted(r for r in WATER_SHIU if ann_type(r) == "LB3a"),
        "sub_water_lb3c": sorted(r for r in WATER_SHIU if ann_type(r) == "LB3c"),
        "sub_ir94e_lb1e": sorted(r for r in IR94E_SHIU if ann_type(r) == "LB1e"),
        "sub_ir94e_lb2": sorted(r for r in IR94E_SHIU
                                if (ann_type(r) or "").startswith("LB2")),
    }
    for name, roots in sub_sets.items():
        if not roots:
            raise SystemExit(f"subpopulation {name!r} is empty after annotation mapping; stop.")

    # Search the annotation text columns for an Ir94e label (expected: none).
    ir94_search = {}
    for column in ("cell_type", "cell_sub_class", "cell_class", "super_class",
                   "hemibrain_type", "top_nt"):
        values = ann[column].astype(str)
        hits = values.str.contains("ir94", case=False, na=False)
        ir94_search[column] = dict(
            n_rows_all=int(hits.sum()),
            n_rows_in_630=int(ann_in630[column].astype(str)
                              .str.contains("ir94", case=False, na=False).sum()),
        )

    # --- connectivity into MN9 (and into MN9's presynaptic pool) -----------
    mn9_idx = id2i[MN9_ID]
    pin = pq.read_table(
        model_dir / ec.CONNECTIVITY_FILE,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
        filters=[("Postsynaptic_Index", "in", [mn9_idx])],
    ).to_pandas()
    pin["root_id"] = ids[pin["Presynaptic_Index"].to_numpy()]
    pin["net"] = pin["Excitatory"] * pin["Connectivity"]
    pre_mn9_idx = sorted(int(x) for x in pin["Presynaptic_Index"].unique())
    net_to_mn9 = pin.groupby("Presynaptic_Index")["net"].sum()

    pin2 = pq.read_table(
        model_dir / ec.CONNECTIVITY_FILE,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
        filters=[("Postsynaptic_Index", "in", pre_mn9_idx)],
    ).to_pandas()
    pin2["root_id"] = ids[pin2["Presynaptic_Index"].to_numpy()]
    pin2["net"] = pin2["Excitatory"] * pin2["Connectivity"]
    pin2["post_root_id"] = ids[pin2["Postsynaptic_Index"].to_numpy()]
    pin2["net_post_to_mn9"] = pin2["Postsynaptic_Index"].map(net_to_mn9)

    ctx = dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann, ann630=ann630,
               pin=pin, pin2=pin2, pre_mn9_idx=pre_mn9_idx, mn9_idx=mn9_idx,
               ann_sets=ann_sets, sub_sets=sub_sets, ir94_search=ir94_search)

    # Presence block (purely descriptive; drives are the Shiu lists).
    presence = {"shiu_sets": {}, "annotation_defined_sets": {},
                "supp1_v110": {}, "ir94e_string_search": ir94_search,
                "mn9_inputs": agg_edges(pin),
                "notes": []}
    for name, roots in SHIU_SETS.items():
        roots = [int(r) for r in roots]
        present = [r for r in roots if r in ann.index]
        presence["shiu_sets"][name] = dict(
            n_listed=len(roots),
            n_in_630=sum(1 for r in roots if r in id2i),
            missing_in_630=[r for r in roots if r not in id2i],
            n_in_supp1=len(present),
            missing_in_supp1=[r for r in roots if r not in ann.index],
            side_in_supp1=breakdown(ann, present, "side"),
            cell_type_in_supp1=breakdown(ann, present, "cell_type"),
            cell_sub_class_in_supp1=breakdown(ann, present, "cell_sub_class"),
            top_nt_in_supp1=breakdown(ann, present, "top_nt"),
            cell_class_in_supp1=breakdown(ann, present, "cell_class"),
        )
    for name, roots in ann_sets.items():
        presence["annotation_defined_sets"][name] = dict(
            n_in_630=len(roots),
            overlap_with_shiu={k: len(set(roots) & set(v)) for k, v in SHIU_SETS.items()},
            cell_type_in_supp1=breakdown(ann, roots, "cell_type"),
            side_in_supp1=breakdown(ann, roots, "side"),
        )
    for name, roots in SHIU_SETS.items():
        if ann630 is None:
            presence["supp1_v110"][name] = {"note": "supp1_v110.tsv not found"}
            continue
        present630 = [int(r) for r in roots if int(r) in ann630.index]
        presence["supp1_v110"][name] = dict(
            n_present=len(present630),
            n_cell_type_annotated=sum(1 for r in present630 if text(ann630.at[r, "cell_type"])),
            n_cell_sub_class_annotated=sum(
                1 for r in present630 if text(ann630.at[r, "cell_sub_class"])),
        )
    presence["notes"] = [
        "Drive lists are the official Shiu et al. labellar GRN lists "
        "(figures.ipynb). supp1.tsv annotations are a cross-check, not the "
        "drive definition: the Shiu water list contains neurons annotated "
        "cell_sub_class=sugar (cell_type LB3c), and no annotation row "
        "contains 'Ir94e' (the Ir94e list is annotated LB1e/LB2a-c, "
        "cell_sub_class glutamate / putative_aversive).",
        "supp1_v110.tsv carries no cell_type / cell_sub_class for these "
        "GRNs (present rows are unannotated), so identification of the "
        "taste subtypes relies on supp1.tsv plus the Shiu lists.",
        "Side labels are reported exactly as in supp1.tsv; drives are "
        "selected by root_id, so a side-label discrepancy does not change "
        "which neurons are simulated.",
    ]
    ctx["presence"] = presence
    return ctx


def connectivity_stats(ctx: dict, roots: list[int]) -> dict:
    """Direct and two-hop signed input of a drive set to MN9 (descriptive)."""
    roots_arr = np.asarray(sorted({int(r) for r in roots}), dtype=np.int64)
    direct = ctx["pin"][ctx["pin"]["root_id"].isin(roots_arr)]
    to_pool = ctx["pin2"][ctx["pin2"]["root_id"].isin(roots_arr)]
    flow = int((to_pool["net"] * to_pool["net_post_to_mn9"]).sum()) if len(to_pool) else 0
    return dict(
        direct_to_mn9=agg_edges(direct),
        to_mn9_presynaptic_pool=dict(
            agg_edges(to_pool),
            n_target_presynaptic_neurons=int(to_pool["post_root_id"].nunique()) if len(to_pool) else 0,
            two_hop_signed_flow_raw=flow,
            two_hop_signed_flow_k=round(flow / 1000.0, 3),
            note="sum over edges drive->x (x presynaptic to MN9) of "
                 "net(drive->x) * net(x->MN9); descriptive, not causal",
        ),
    )


# ---------------------------------------------------------------------------
# drive sets and shams
# ---------------------------------------------------------------------------
def new_set(ctx: dict, name: str, label: str, category: str, roots, note: str) -> dict:
    roots = sorted({int(r) for r in roots if int(r) in ctx["id2i"]})
    if not roots:
        raise SystemExit(f"drive set {name!r} is empty after the 630 filter; stop.")
    return dict(id=name, label=label, category=category, roots=roots, note=note)


def build_drive_sets(ctx: dict) -> dict:
    sets: dict[str, dict] = {}

    def add(name, label, category, roots, note):
        if name in sets:
            raise SystemExit(f"duplicate drive set id {name!r}")
        sets[name] = new_set(ctx, name, label, category, roots, note)
        return sets[name]

    add("sugar_shiu", "sugar GRNs (Shiu list, 21)", "sugar", SHIU_SETS["sugar_shiu"],
        "the 21 labellar sugar GRNs of the feeding circuit; positive control")
    add("water_shiu", "water GRNs (Shiu list, 18)", "water", SHIU_SETS["water_shiu"],
        "labellar water GRNs (figures.ipynb neu_water); annotated LB3a (11) "
        "plus LB3c annotated as sugar (7) in supp1.tsv")
    add("bitter_shiu", "bitter GRNs (Shiu list, 21)", "bitter", SHIU_SETS["bitter_shiu"],
        "labellar bitter GRNs (figures.ipynb neu_bitter); annotated "
        "cell_sub_class=bitter, LB1a-d, in supp1.tsv")
    add("salt_ir94e_shiu", "salt / Ir94e GRNs (Shiu list, 18)", "salt_ir94e",
        SHIU_SETS["salt_ir94e_shiu"],
        "labellar Ir94e GRNs (figures.ipynb neu_ir94e); no Ir94e label in the "
        "annotations (LB1e/LB2a-c, glutamate / putative_aversive)")
    add("ann_water", "annotation water GRNs (cell_sub_class=water)", "ann_sensitivity",
        ctx["ann_sets"]["ann_water"],
        "all supp1.tsv cell_sub_class=water neurons in the 630 model; "
        "sensitivity check, not the Shiu list (overlap reported in presence)")
    add("ann_bitter", "annotation bitter GRNs (cell_sub_class=bitter)", "ann_sensitivity",
        ctx["ann_sets"]["ann_bitter"],
        "all supp1.tsv cell_sub_class=bitter neurons in the 630 model; "
        "sensitivity check (contains the Shiu bitter list plus homologues)")
    add("ann_highsalt", "annotation high-salt GRNs (cell_sub_class=high_salt/heavy_metal)",
        "ann_sensitivity", ctx["ann_sets"]["ann_highsalt"],
        "annotation salt definition; disjoint from the Shiu Ir94e list, "
        "overlaps the Shiu sugar list (see presence)")
    add("sub_water_lb3a", "Shiu water neurons annotated LB3a (water)", "subpopulation",
        ctx["sub_sets"]["sub_water_lb3a"], "water-annotated subset of neu_water")
    add("sub_water_lb3c", "Shiu water neurons annotated LB3c (sugar)", "subpopulation",
        ctx["sub_sets"]["sub_water_lb3c"],
        "sugar-annotated subset of neu_water; tests whether a water-list "
        "effect is carried by these neurons")
    add("sub_ir94e_lb1e", "Shiu Ir94e neurons annotated LB1e (glutamate)", "subpopulation",
        ctx["sub_sets"]["sub_ir94e_lb1e"], "LB1e subset of neu_ir94e")
    add("sub_ir94e_lb2", "Shiu Ir94e neurons annotated LB2a-c (putative_aversive)",
        "subpopulation", ctx["sub_sets"]["sub_ir94e_lb2"], "LB2 subset of neu_ir94e")
    return sets


def choose_shams(ctx: dict, sets: dict) -> dict:
    """Nested size-matched random shams (18 subset of 21), MN9-blind by construction."""
    ids, id2i = ctx["ids"], ctx["id2i"]
    excluded = {ctx["mn9_idx"]} | set(ctx["pre_mn9_idx"])
    for s in sets.values():
        excluded.update(id2i[r] for r in s["roots"])
    pool = np.array([i for i in range(ids.size) if i not in excluded], dtype=np.int64)
    if pool.size < 21:
        raise SystemExit("not enough neurons left for the random shams; stop.")
    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    shams = {}
    for size in (18, 21):
        indices = pool[:size]
        shams[f"sham{size}"] = dict(
            indices=indices,
            roots=[int(ids[i]) for i in indices],
            note=(f"{size} random neurons (nested: the 18-sham is a subset of "
                  f"the 21-sham), excluding every taste drive set, MN9 and "
                  f"all {len(ctx['pre_mn9_idx'])} direct presynaptic neurons "
                  f"of MN9, so the sham has no direct edge to MN9"),
        )
    return shams


# ---------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------
def build_conditions(ctx: dict, sets: dict, shams: dict) -> list[dict]:
    id2i = ctx["id2i"]

    def to_index(roots) -> np.ndarray:
        return np.array(sorted({id2i[int(r)] for r in roots}), dtype=np.int64)

    idx = {name: to_index(s["roots"]) for name, s in sets.items()}
    conds: list[dict] = []

    def add(cid, kind, category, label, components, hz, note):
        parts = [(name, np.asarray(indices, dtype=np.int64)) for name, indices in components]
        union = (np.unique(np.concatenate([c[1] for c in parts]))
                 if parts else np.empty(0, dtype=np.int64))
        conds.append(dict(id=cid, kind=kind, category=category, label=label,
                          components=parts, drive_idx=union, hz=float(hz), note=note))

    add("rest", "control", "control", "no stimulation", [], 0.0,
        "noise floor; the network starts at rest")
    add("direct_mn9_100", "control", "control", "MN9 driven directly at 100 Hz",
        [("mn9", np.array([ctx["mn9_idx"]], dtype=np.int64))], 100.0,
        "readout check: the recorded neuron itself receives the Poisson drive")
    for hz in (50, 100, 200):
        add(f"sugar_{hz}", "control", "sugar", f"sugar GRNs {hz} Hz",
            [("sugar", idx["sugar_shiu"])], float(hz),
            "positive control / combo baseline at the same rate")

    single = [("water", "water_shiu"), ("bitter", "bitter_shiu"),
              ("salt_ir94e", "salt_ir94e_shiu")]
    for prefix, set_id in single:
        for hz in (50, 100, 200):
            add(f"{prefix}_{hz}", "drive", prefix, f"{prefix} GRNs {hz} Hz",
                [(prefix, idx[set_id])], float(hz),
                "single-population drive; MN9 is only recorded")

    for pathway in PATHWAYS:
        prefix, suffix = pathway["prefix"], pathway["combo_suffix"]
        set_id = pathway["set_id"]
        comp_name = "salt_ir94e" if set_id == "salt_ir94e_shiu" else prefix
        for hz in (100, 200):
            add(f"combo_sugar_{suffix}_{hz}", "combo", "combo",
                f"sugar {hz} Hz + {pathway['label']} {hz} Hz (equal rates)",
                [("sugar", idx["sugar_shiu"]), (comp_name, idx[set_id])], float(hz),
                "equal-rate co-drive (single-rate engine); compare with "
                f"sugar_{hz} alone at the same rate")

    add("ann_water_100", "drive", "ann_sensitivity", "annotation water GRNs 100 Hz",
        [("ann_water", idx["ann_water"])], 100.0, sets["ann_water"]["note"])
    add("ann_bitter_100", "drive", "ann_sensitivity", "annotation bitter GRNs 100 Hz",
        [("ann_bitter", idx["ann_bitter"])], 100.0, sets["ann_bitter"]["note"])
    add("ann_highsalt_100", "drive", "ann_sensitivity",
        "annotation high-salt GRNs 100 Hz",
        [("ann_highsalt", idx["ann_highsalt"])], 100.0, sets["ann_highsalt"]["note"])

    for cid, set_id in [("sub_water_lb3a_100", "sub_water_lb3a"),
                        ("sub_water_lb3c_100", "sub_water_lb3c"),
                        ("sub_ir94e_lb1e_100", "sub_ir94e_lb1e"),
                        ("sub_ir94e_lb2_100", "sub_ir94e_lb2")]:
        comp = set_id.replace("sub_", "")
        add(cid, "drive", "subpopulation", f"{set_id} 100 Hz",
            [(comp, idx[set_id])], 100.0, sets[set_id]["note"])

    for size in (18, 21):
        for hz in (100, 200):
            add(f"sham{size}_{hz}", "sham", "sham",
                f"random sham {size} neurons {hz} Hz",
                [(f"sham{size}", shams[f"sham{size}"]["indices"])], float(hz),
                shams[f"sham{size}"]["note"])
    for size in (18, 21):
        add(f"sugar_plus_sham{size}_100", "sham", "sham",
            f"sugar 100 Hz + random sham {size} at 100 Hz",
            [("sugar", idx["sugar_shiu"]),
             (f"sham{size}", shams[f"sham{size}"]["indices"])], 100.0,
            "combo control: adding any size-matched random population to "
            "sugar must not reproduce a taste combo effect")
    return conds


# ---------------------------------------------------------------------------
# running / reporting helpers
# ---------------------------------------------------------------------------
def readout_rows(ctx: dict, result: dict, cond: dict) -> list[dict]:
    rows = []
    drive = set(int(x) for x in cond["drive_idx"])
    for spec in READOUTS:
        idx = ctx["id2i"][spec["root_id"]]
        times = result["readout_times"][idx]
        count = int(times.size)
        rows.append(dict(
            name=spec["name"], root_id=spec["root_id"], family=spec["family"],
            primary=bool(spec["primary"]), annotation=spec["annotation"],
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
    components = []
    for name, indices in cond["components"]:
        components.append(dict(
            name=name,
            n_neurons=int(indices.size),
            command_rate_hz=float(cond["hz"]),
            measured_mean_rate_hz=(
                round(float(counts[indices].mean() / DURATION_S), 2)
                if indices.size else 0.0),
            total_spikes=int(counts[indices].sum()) if indices.size else 0,
            root_ids=[int(ctx["ids"][i]) for i in indices],
        ))
    rows = readout_rows(ctx, result, cond)
    entry = dict(
        id=cond["id"], kind=cond["kind"], category=cond["category"],
        label=cond["label"], note=cond["note"],
        drive=dict(
            n_neurons=int(cond["drive_idx"].size),
            rate_hz=float(cond["hz"]),
            components=components,
            root_ids=[int(ctx["ids"][i]) for i in cond["drive_idx"]],
        ),
        readouts=rows,
        mn9=rows[0],
        network=dict(
            active_neurons=int((counts > 0).sum()),
            total_spikes=int(counts.sum()),
            peak_spikes_per_step=int(result["peak_per_step"]),
            driven_poisson_events=int(result["driven_spikes"]),
            top_active_types=sdt.top_active_types(ctx, counts),
        ),
        wall_s=round(wall_s, 1),
    )
    return entry


CORE_IDS = (
    ["rest", "direct_mn9_100", "sugar_50", "sugar_100", "sugar_200"]
    + [f"{p}_{hz}" for p in ("water", "bitter", "salt_ir94e") for hz in (50, 100, 200)]
    + [f"combo_sugar_{s}_{hz}" for s in ("water", "bitter", "salt")
       for hz in (100, 200)]
    + ["sham18_100", "sham21_100", "sham18_200", "sham21_200",
       "sugar_plus_sham18_100", "sugar_plus_sham21_100"]
)


def summarise(doc: dict) -> dict:
    by_id = {c["id"]: c for c in doc["conditions"]}
    complete = all(cid in by_id for cid in CORE_IDS) and not doc.get("partial_run")

    def spikes(cid: str) -> int | None:
        cond = by_id.get(cid)
        return None if cond is None else int(cond["mn9"]["spikes"])

    def row(cid: str) -> dict | None:
        cond = by_id.get(cid)
        return None if cond is None else cond["mn9"]

    def sham_spikes(size: int, hz: int) -> int | None:
        return spikes(f"sham{size}_{hz}")

    def beats_sham(value: int | None, size: int, hz: int) -> bool:
        if value is None:
            return False
        ref = sham_spikes(size, hz)
        if ref is None:
            ref = sham_spikes(size, 100)
        if ref is None:
            return bool(value >= MIN_SPIKES)
        return bool(value >= MIN_SPIKES and value > SPECIFIC_MARGIN * ref)

    direct_ok = bool((spikes("direct_mn9_100") or 0) >= MIN_SPIKES)
    sugar100 = spikes("sugar_100")
    sugar100_ok = bool(sugar100 is not None and sugar100 >= MIN_SPIKES)
    readout_ok = direct_ok and sugar100_ok

    effects: dict[str, str] = {}
    candidates: list[dict] = []   # minimal-population candidates (primary sets)
    sensitivity_candidates: list[dict] = []
    pathways: dict[str, dict] = {}

    for pathway in PATHWAYS:
        key, prefix = pathway["key"], pathway["prefix"]
        suffix, size = pathway["combo_suffix"], pathway["sham_size"]
        set_id = pathway["set_id"]
        go_reasons: list[str] = []
        partial_reasons: list[str] = []
        any_effect = False

        alone = {}
        for hz in (50, 100, 200):
            cid = f"{prefix}_{hz}"
            value = spikes(cid)
            clean = beats_sham(value, size, hz)
            fired = bool(value is not None and value >= MIN_SPIKES)
            alone[str(hz)] = dict(condition=cid, spikes=value,
                                  rate_hz=(row(cid) or {}).get("rate_hz"),
                                  latency_ms=(row(cid) or {}).get("latency_ms"),
                                  response=fired, beats_size_matched_sham=clean,
                                  sham_reference_spikes=(sham_spikes(size, hz)
                                                         if sham_spikes(size, hz) is not None
                                                         else sham_spikes(size, 100)))
            if fired and clean:
                any_effect = True
                candidates.append(dict(
                    pathway=key, condition=cid, effect="excitatory_alone",
                    taste_set=set_id, taste_n_neurons=size,
                    total_driven_neurons=size, rate_hz=float(hz),
                    mn9_spikes=value, mn9_rate_hz=alone[str(hz)]["rate_hz"],
                    latency_ms=alone[str(hz)]["latency_ms"]))
                if hz <= 100:
                    go_reasons.append(
                        f"{prefix} alone at {hz} Hz fires MN9 {value} spikes "
                        f"and beats the {size}-neuron sham")
                else:
                    partial_reasons.append(
                        f"{prefix} alone only fires MN9 at 200 Hz ({value} spikes)")
                effects[cid] = "excitatory, sham-clean"
            elif fired:
                any_effect = True
                partial_reasons.append(
                    f"{prefix} alone at {hz} Hz fires MN9 {value} spikes but "
                    "does not beat the size-matched sham by 25 %")
                effects[cid] = "excitatory, not sham-clean"
            else:
                effects[cid] = "silent (<3 spikes)"

        combos = {}
        sham_combo = spikes(f"sugar_plus_sham{size}_100")
        sham_combo_ratio = (sham_combo / sugar100
                            if sham_combo is not None and sugar100_ok and sugar100 else None)
        for hz in (100, 200):
            cid = f"combo_sugar_{suffix}_{hz}"
            value = spikes(cid)
            base = spikes(f"sugar_{hz}")
            base_row, crow = row(f"sugar_{hz}"), row(cid)
            ratio = (value / base if value is not None and base else None)
            if base is None or base < MIN_SPIKES:
                cls = "uninterpretable: sugar baseline silent"
            elif ratio is not None and ratio <= INHIBIT_RATIO:
                cls = "inhibitory vs sugar alone"
            elif ratio is not None and ratio >= ENHANCE_RATIO:
                cls = "enhancing vs sugar alone"
            else:
                cls = "no clear modulation"
            latency_delta = (round(crow["latency_ms"] - base_row["latency_ms"], 1)
                             if crow and base_row and crow["latency_ms"] is not None
                             and base_row["latency_ms"] is not None else None)
            combos[str(hz)] = dict(
                condition=cid, spikes=value,
                rate_hz=(crow or {}).get("rate_hz"),
                latency_ms=(crow or {}).get("latency_ms"),
                sugar_baseline_spikes=base, ratio_to_sugar=ratio,
                latency_delta_vs_sugar_ms=latency_delta, class_=cls,
                sugar_plus_sham100_spikes=sham_combo,
                sugar_plus_sham100_ratio=sham_combo_ratio)
            effects[cid] = cls
            if ratio is None:
                continue
            is_inhib = ratio <= INHIBIT_RATIO
            is_enh = ratio >= ENHANCE_RATIO
            if not (is_inhib or is_enh):
                continue
            any_effect = True
            word = "inhibitory" if is_inhib else "enhancing"
            clean = True
            if hz == 100 and sham_combo_ratio is not None:
                clean = (sham_combo_ratio > INHIBIT_RATIO if is_inhib
                         else sham_combo_ratio < ENHANCE_RATIO)
            candidates.append(dict(
                pathway=key, condition=cid, effect=f"{word}_combo",
                taste_set=set_id, taste_n_neurons=size,
                total_driven_neurons=size + len(SHIU_SETS["sugar_shiu"]),
                rate_hz=float(hz), mn9_spikes=value,
                mn9_rate_hz=combos[str(hz)]["rate_hz"],
                latency_ms=combos[str(hz)]["latency_ms"],
                sugar_baseline_spikes=base, ratio_to_sugar=ratio,
                sham_clean_100=clean if hz == 100 else None))
            if hz <= 100 and clean:
                go_reasons.append(
                    f"sugar+{key} at 100 Hz is {word} vs sugar alone "
                    f"(ratio {ratio:.2f}) and sugar+sham{size} does not "
                    f"reproduce it (ratio {sham_combo_ratio})")
            elif hz <= 100:
                partial_reasons.append(
                    f"sugar+{key} at 100 Hz looks {word} (ratio {ratio:.2f}) "
                    f"but sugar+sham{size} shows a similar change "
                    f"(ratio {sham_combo_ratio}); not specific")
            else:
                partial_reasons.append(
                    f"sugar+{key} only modulates MN9 at 200+200 Hz "
                    f"(ratio {ratio:.2f} vs sugar_200)")

        # Annotation-defined sensitivity condition (100 Hz only).
        ann_value = spikes(pathway["ann_condition"])
        ann_fired = bool(ann_value is not None and ann_value >= MIN_SPIKES)
        ann_clean = bool(ann_fired and beats_sham(ann_value, 21, 100))
        effects[pathway["ann_condition"]] = (
            "excitatory (annotation set)" if ann_fired else "silent (<3 spikes)")
        if ann_fired:
            any_effect = True
            sensitivity_candidates.append(dict(
                pathway=key, condition=pathway["ann_condition"],
                effect="excitatory_alone_annotation_set",
                taste_set=pathway["ann_set"],
                taste_n_neurons=len(doc["drive_sets"][pathway["ann_set"]]["root_ids"])
                if doc["drive_sets"][pathway["ann_set"]]["root_ids"] else None,
                total_driven_neurons=len(doc["drive_sets"][pathway["ann_set"]]["root_ids"] or []),
                rate_hz=100.0, mn9_spikes=ann_value,
                beats_sham21_100=ann_clean))
            if not go_reasons:
                partial_reasons.append(
                    f"only the annotation-defined set fires MN9 at 100 Hz "
                    f"({ann_value} spikes); the Shiu {key} list does not")

        # Annotated subpopulations (100 Hz only).
        subs = {}
        for cid, set_id_sub in pathway["sub_conditions"]:
            value = spikes(cid)
            fired = bool(value is not None and value >= MIN_SPIKES)
            clean = bool(fired and beats_sham(value, 21, 100))
            subs[cid] = dict(condition=cid, taste_set=set_id_sub, spikes=value,
                             response=fired, beats_sham21_100=clean)
            effects[cid] = "excitatory (subpopulation)" if fired else "silent (<3 spikes)"
            if fired:
                any_effect = True
                n_sub = len(doc["drive_sets"][set_id_sub]["root_ids"] or [])
                sensitivity_candidates.append(dict(
                    pathway=key, condition=cid, effect="excitatory_alone_subpopulation",
                    taste_set=set_id_sub, taste_n_neurons=n_sub,
                    total_driven_neurons=n_sub, rate_hz=100.0, mn9_spikes=value,
                    beats_sham21_100=clean))
                if not go_reasons:
                    partial_reasons.append(
                        f"only the annotated subpopulation {set_id_sub} fires "
                        f"MN9 at 100 Hz ({value} spikes)")

        if go_reasons:
            code = "GO"
        elif partial_reasons or any_effect:
            code = "PARTIAL"
        else:
            code = "NO-GO"
        pathways[key] = dict(
            label=pathway["label"], taste_set=set_id,
            taste_n_neurons=size, verdict_code=code,
            go_reasons=go_reasons, partial_reasons=partial_reasons,
            alone=alone, combos=combos,
            annotation_condition=dict(condition=pathway["ann_condition"],
                                      spikes=ann_value, response=ann_fired,
                                      beats_sham21_100=ann_clean),
            subpopulations=subs, any_effect=any_effect)

    # Textbook condition labels for the remaining conditions.
    effects.setdefault("rest", "noise floor")
    effects["direct_mn9_100"] = ("readout fires" if direct_ok
                                  else "readout FAILS under direct drive")
    for hz in (50, 100, 200):
        cid = f"sugar_{hz}"
        effects.setdefault(cid, "positive control fires"
                           if (spikes(cid) or 0) >= MIN_SPIKES else "positive control silent")
    for size in (18, 21):
        for hz in (100, 200):
            cid = f"sham{size}_{hz}"
            effects.setdefault(cid, f"{spikes(cid)} spikes on MN9")
        cid = f"sugar_plus_sham{size}_100"
        base = sugar100
        value = spikes(cid)
        ratio = (value / base if value is not None and base else None)
        effects.setdefault(cid, f"sugar+sham ratio {ratio}")

    def smallest(items: list[dict]) -> dict | None:
        if not items:
            return None
        return min(items, key=lambda d: (d["taste_n_neurons"] or 10 ** 9,
                                         d["rate_hz"], -(d["mn9_spikes"] or 0)))

    minimal_primary = smallest(candidates)
    minimal_all = smallest(candidates + sensitivity_candidates)
    by_effect_min = {
        eff: smallest([c for c in candidates if c["effect"] == eff])
        for eff in ("excitatory_alone", "inhibitory_combo", "enhancing_combo")
    }

    if not complete:
        overall = dict(code="PARTIAL-RUN", reason=(
            "Partial run (--only or missing core conditions); this file does "
            "not support a GO / PARTIAL / NO-GO verdict. Rerun without --only."))
    elif not readout_ok:
        overall = dict(code="NO-GO", reason=(
            f"Readout/positive control failed (direct MN9 100 Hz: "
            f"{spikes('direct_mn9_100')} spikes, sugar 100 Hz: {sugar100} "
            "spikes); no taste result is interpretable."))
    elif any(p["verdict_code"] == "GO" for p in pathways.values()):
        names = ", ".join(k for k, p in pathways.items() if p["verdict_code"] == "GO")
        details = "; ".join(
            f"{k}: {'; '.join(p['go_reasons'])}"
            for k, p in pathways.items() if p["verdict_code"] == "GO")
        overall = dict(code="GO", reason=(
            f"A non-sugar taste pathway cleanly moves MN9 at 100 Hz ({names}): "
            f"{details}. Minimal working taste population: {minimal_primary}."))
    elif any(p["verdict_code"] == "PARTIAL" for p in pathways.values()):
        names = ", ".join(k for k, p in pathways.items() if p["verdict_code"] == "PARTIAL")
        details = "; ".join(
            f"{k}: {'; '.join(p['partial_reasons'] or p['go_reasons'])}"
            for k, p in pathways.items() if p["verdict_code"] == "PARTIAL")
        overall = dict(code="PARTIAL", reason=(
            f"Taste input reaches MN9 but not cleanly at 100 Hz ({names}): {details}"))
    else:
        overall = dict(code="NO-GO", reason=(
            "No water / bitter / Ir94e population fires MN9 alone at "
            "50/100/200 Hz and no equal-rate sugar+taste combo changes the "
            "sugar response by >= 50 % at 100 or 200 Hz, while sugar 100 Hz "
            f"({sugar100} spikes) and direct MN9 drive "
            f"({spikes('direct_mn9_100')} spikes) fire. In this 630 model "
            "these taste GRNs do not engage MN9 within 1 s."))

    return dict(
        complete_run=complete,
        readout_validation=dict(
            direct_mn9_100_spikes=spikes("direct_mn9_100"), direct_ok=direct_ok,
            sugar_100_spikes=sugar100, sugar_100_ok=sugar100_ok,
            readout_ok=readout_ok),
        rest_mn9_spikes=spikes("rest"),
        sham_mn9_spikes={f"sham{s}_{hz}": spikes(f"sham{s}_{hz}")
                         for s in (18, 21) for hz in (100, 200)},
        sugar_plus_sham_ratios={
            f"sugar_plus_sham{s}_100": (
                spikes(f"sugar_plus_sham{s}_100") / sugar100
                if spikes(f"sugar_plus_sham{s}_100") is not None and sugar100 else None)
            for s in (18, 21)},
        pathways=pathways,
        condition_effects=effects,
        minimal_population=dict(
            primary=minimal_primary, including_sensitivity=minimal_all,
            by_effect=by_effect_min,
            sensitivity_candidates=sensitivity_candidates,
            primary_candidates=candidates,
            criterion=("smallest taste_n_neurons, then lowest rate, among "
                       "sham-clean excitatory-alone or clean/equal-rate combo "
                       "modulatory conditions (subpopulation and "
                       "annotation-defined hits are listed separately)")),
        verdict_criteria=dict(
            response_min_spikes=MIN_SPIKES, specific_margin=SPECIFIC_MARGIN,
            inhibit_ratio=INHIBIT_RATIO, enhance_ratio=ENHANCE_RATIO,
            go=("fires MN9 alone at <=100 Hz beating the size-matched sham "
                "by >25 %, or modulates sugar 100 Hz by >=50 % without the "
                "sugar+sham control doing so"),
            partial="effect only at 200 Hz, not sham-clean, or only via an "
                    "annotation-defined set / subpopulation",
            no_go="no alone excitation and no combo modulation at any rate, "
                  "with readout and sugar controls firing"),
        verdict=overall,
    )


def validation_block(doc: dict, model_dir: Path) -> dict:
    example = model_dir / "results/example/sugarR_100Hz.parquet"
    sugar_row = next((r for r in doc["conditions"] if r["id"] == "sugar_100"), None)
    block = {
        "description": ("Positive control sugar_100 (21 sugar GRNs at 100 Hz, "
                        "1 s) compared with the published 30 x 1 s example "
                        "sugarR_100Hz (Poisson drive at 100 Hz, not 150 Hz)."),
        "our_mn9_spikes": None if sugar_row is None else sugar_row["mn9"]["spikes"],
        "our_mn9_rate_hz": None if sugar_row is None else sugar_row["mn9"]["rate_hz"],
        "published": None,
    }
    if sugar_row is None:
        block["note"] = "sugar_100 was not run in this (partial) run."
        return block
    if not example.exists():
        block["note"] = f"published example not found at {example}"
        return block
    try:
        table = pd.read_parquet(example, columns=["trial", "flywire_id"])
    except Exception as exc:  # pragma: no cover - diagnostic only
        block["note"] = f"could not read published example: {exc}"
        return block
    per_trial = table.groupby("trial").size()
    mn9_per_trial = table[table.flywire_id == MN9_ID].groupby("trial").size()
    # Trials with zero MN9 spikes are absent from the filtered frame.
    mn9_full = mn9_per_trial.reindex(per_trial.index, fill_value=0)
    block["published"] = dict(
        path=str(example), trials=int(per_trial.size),
        mn9_hz_mean=float(mn9_full.mean()), mn9_hz_min=int(mn9_full.min()),
        mn9_hz_max=int(mn9_full.max()),
        active_neurons_mean=float(table.groupby("trial").flywire_id.nunique().mean()))
    block["note"] = (
        f"Ours (1 trial): MN9 {block['our_mn9_spikes']} spikes vs published "
        f"mean {block['published']['mn9_hz_mean']:.1f} Hz "
        f"(range {block['published']['mn9_hz_min']}-{block['published']['mn9_hz_max']}); "
        "single-trial Poisson/network variability is expected.")
    return block


def print_table(doc: dict) -> None:
    effects = doc.get("summary", {}).get("condition_effects", {})
    print(f"\n{'condition':26s} {'MN9':>4s} {'spikes':>6s} {'Hz':>6s} {'lat ms':>7s}  effect")
    print("-" * 96)
    for c in doc["conditions"]:
        r = c["mn9"]
        lat = f"{r['latency_ms']:.1f}" if r["latency_ms"] is not None else "-"
        print(f"{c['id'][:26]:26s} {'yes' if r['driven_directly'] else '-':>4s} "
              f"{r['spikes']:6d} {r['rate_hz']:6.1f} {lat:>7s}  {effects.get(c['id'], '')}")
    s = doc.get("summary", {})
    print("\nper pathway (alone -> MN9; combo ratio vs sugar alone at same rate)")
    for key, p in s.get("pathways", {}).items():
        alone = ", ".join(f"{hz} Hz: {v['spikes']}" for hz, v in p["alone"].items())
        combos = ", ".join(
            f"{hz} Hz: {v['spikes']} (ratio {v['ratio_to_sugar']})"
            for hz, v in p["combos"].items())
        print(f"  {key:12s} [{p['verdict_code']}] alone MN9 spikes {alone}; combos {combos}")
    print("\nminimal working taste population")
    print(f"  {s.get('minimal_population', {}).get('primary')}")
    print(f"  including sensitivity sets: {s.get('minimal_population', {}).get('including_sensitivity')}")
    v = doc.get("verdict", {})
    print(f"\nverdict: {v.get('code')} - {v.get('reason')}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--annotations-630", default=str(DEFAULT_ANNOTATIONS_630))
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", default=None,
                        help="comma-separated id/category prefixes; run only "
                             "matching conditions (partial run)")
    parser.add_argument("--list", action="store_true", help="list conditions and exit")
    args = parser.parse_args(argv)

    t_start = time.time()
    ctx = resolve(args)
    print(f"neurons: {ctx['ids'].size:,}   MN9 inputs: "
          f"{len(ctx['pin'])} presynaptic neurons   preMN9 pool: "
          f"{len(ctx['pre_mn9_idx'])}")
    for name, roots in ctx["ann_sets"].items():
        print(f"  annotation set {name}: {len(roots)} in 630")
    for name, roots in ctx["sub_sets"].items():
        print(f"  subpopulation {name}: {len(roots)}")

    sets = build_drive_sets(ctx)
    shams = choose_shams(ctx, sets)
    conditions = build_conditions(ctx, sets, shams)
    print(f"drive sets: {len(sets)}   shams: {len(shams)}   conditions: {len(conditions)}")

    only_list = ([p.strip() for p in args.only.split(",") if p.strip()]
                 if args.only else None)
    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not only_list
        else DEFAULT_OUT.with_name(f"dn_taste_stimulation_{slug('_'.join(only_list))}.json"))

    if args.list:
        for c in conditions:
            comps = "+".join(n for n, _ in c["components"]) or "none"
            print(f"{c['id']:26s} {c['kind']:8s} {c['category']:16s} "
                  f"n={c['drive_idx'].size:3d} {c['hz']:5.0f} Hz  [{comps}] {c['label']}")
        print(f"\nwould write {out_path}")
        return 0

    if only_list:
        conditions = [c for c in conditions
                      if any(c["id"].startswith(p) or c["category"].startswith(p)
                             for p in only_list)]
        if not conditions:
            print(f"no condition matches --only {args.only}", file=sys.stderr)
            return 2
        print(f"--only {args.only}: {len(conditions)} conditions")

    t0 = time.time()
    pre, post, exc, con = ec.load_edges(ctx["model_dir"])
    weight = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    print(f"synapses: {pre.size:,}   load {time.time() - t0:.1f}s")

    readout_idx = [ctx["mn9_idx"]]
    entries = []
    for cond in conditions:
        t0 = time.time()
        print(f"[{cond['id']}] n={cond['drive_idx'].size} @ {cond['hz']:.0f} Hz ...",
              end=" ", flush=True)
        result = sdt.simulate(
            pre, post, weight, ctx["ids"].size, cond["drive_idx"], cond["hz"],
            readout_idx, duration_s=DURATION_S, dt_ms=DT_MS, seed=SEED,
        )
        entry = condition_entry(ctx, cond, result, time.time() - t0)
        entries.append(entry)
        print(f"{time.time() - t0:.0f}s  MN9 {entry['mn9']['spikes']} spikes, "
              f"lat {entry['mn9']['latency_ms']} ms  "
              f"({entry['network']['active_neurons']} active)")

    all_sets = dict(sets)
    for name, sham in shams.items():
        all_sets[name] = dict(id=name, label=sham["note"], category="sham",
                              roots=sham["roots"], note=sham["note"])
    drive_sets_doc = {}
    for name, s in all_sets.items():
        drive_sets_doc[name] = dict(
            label=s["label"], category=s["category"], n_neurons=len(s["roots"]),
            note=s["note"],
            root_ids=s["roots"] if len(s["roots"]) <= 60 else None,
            connectivity_to_mn9=connectivity_stats(ctx, s["roots"]))

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(only_list),
        "only": only_list,
        "question": ("Do the Shiu et al. (2024) labellar water, bitter and "
                     "Ir94e (salt) GRN populations excite or inhibit MN9 in "
                     "the FlyWire 630 model, alone and combined with sugar, "
                     "within 1 s?"),
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(ctx["model_dir"]),
            "connectivity": ec.CONNECTIVITY_FILE,
            "annotations_783": str(Path(args.annotations)),
            "annotations_630": (str(Path(args.annotations_630))
                                if Path(args.annotations_630).exists() else None),
            "shiu_grn_lists": ("Drosophila_brain_model/figures.ipynb "
                               "(neu_sugar / neu_bitter / neu_ir94e / neu_water)"),
            "engine": ("neural/stimulate_dn_test.py simulate(), reusing "
                       "neural/extract_circuit.py loader/constants (the "
                       "validated 1 s multi-readout engine)"),
            "note": ("1 trial x 1 s per condition, full 127,400-neuron "
                     "network, Poisson drive into v with weight w_syn*250 "
                     "as in model.py poi()."),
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
            "inhibit_ratio": INHIBIT_RATIO, "enhance_ratio": ENHANCE_RATIO,
        },
        "presence": ctx["presence"],
        "drive_sets": drive_sets_doc,
        "conditions": entries,
        "limitations": [
            "Single trial per condition (fixed seed): MN9 counts carry "
            "Poisson/network variability with no trial-to-trial error bar; "
            "the >= 3-spike and >= 50 % combo-change thresholds are the "
            "guard against over-reading single spikes.",
            "Combo conditions are equal-rate co-drives (100+100 or "
            "200+200 Hz). Shiu et al. varied the two input rates "
            "independently (r_poi / r_poi2, Fig. 3/4); a selective "
            "sugar-100 + taste-200 test would need a two-rate engine and "
            "is not claimed here.",
            "Driving a whole GRN population at a fixed rate is not the "
            "natural stimulus; synchronous mass drive can saturate or "
            "recruit polysynaptic routes that a sparse natural code "
            "would not. Silence means silence in this 630 reconstruction "
            "within 1 s, not in the fly.",
            "Annotation-defined sets (ann_*) contain every matching "
            "supp1.tsv neuron in the 630 model, unlike the one-list "
            "Shiu labellar sets; their sham reference (21 neurons) is "
            "size-undermatched and they are sensitivity checks only.",
            "The network starts at rest, so inhibition is only visible "
            "as suppression of the sugar-evoked MN9 response in combos; "
            "a taste population that is silent alone may still be "
            "inhibitory in combo (that is exactly what combos test).",
            "No GRN in any tested set has a direct synapse onto MN9 "
            "(see presence.drive_sets connectivity); all effects are "
            "polysynaptic through SEZ and beyond.",
        ],
    }
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdict"]
    doc["validation"] = validation_block(doc, ctx["model_dir"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print_table(doc)
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
