#!/usr/bin/env python3
"""Leg-grooming (DNg11/DNg12) and wing-grooming command test in the FlyWire 630 model.

Question
--------
Antennal grooming is already neurally driven in this model (SAD093 -> aDN1/aDN2).
Do the other grooming commands exist in the 630 brain model, what are their
strongest presynaptic inputs grouped by cell type, and can a mechanosensory
(leg/wing/head) or ascending-relay input drive them at 100 Hz in 1 s?

Literature anchors (not assumed in the code paths below):
  * DNg11: front-leg rubbing command DN (Guo et al. 2022, Curr Biol).
  * DNg12: front-leg rubbing + ventral head-sweep command DN (Guo et al. 2022).
  * wPN1: pair of VNC interneurons, command-like for wing grooming, receiving
    wing campaniform-sensilla and wing-bristle input (iScience 2022).  wPN1 is
    a VNC neuron, not a brain DN, so it may be absent from this brain model.

Method
------
Reuses the validated 1 s engine of neural/stimulate_dn_test.py
(stimulate_dn_test.simulate): full 127,400-neuron LIF network, Poisson drive
into v with weight w_syn*250 (model.py poi()), dt 0.1 ms, exactly 1 trial x 1 s
per condition.  Nothing is invented: every drive set is an annotated cell type
(FlyWire 783 annotations, 630-era annotations as cross-check/fallback) filtered
to the 630 ids, or neurons presynaptic to the target DNs in the 630 connectome.
Leg DNs are only recorded; they are driven directly only in the explicit
readout-check conditions.

Conditions
----------
  control    : rest; DNg11 and DNg12 (all subtypes) driven directly at
               100 / 150 Hz (readout check).
  antennal   : SAD093 100 Hz (known antennal-grooming driver; specificity ref).
  sensory    : all JO neurons (JO*), all BM_InOm head/eye-bristle neurons, and
               the mechanosensory neurons presynaptic to DNg12 (100 Hz each).
  ascending  : ascending (VNC->brain, CV) neurons presynaptic with net-positive
               weight to DNg11 / DNg12, and AN_GNG_6 (strongest ascending
               excitatory type onto DNg12) (100 Hz each).
  pooled     : all net-positive presynaptic neurons of DNg11 / DNg12 (100 Hz).
  top types  : SAD034+CB0368 (top central input to DNg11), CB1582 (top central
               input to DNg12), DNge027 (top DN input to DNg12), cM01c (top
               single presynaptic neuron of DNg11) (100 Hz each).
  sham       : random neurons with no direct edge to any readout, at the exact
               sizes of the direct-DNg12, sensory-partner, pooled-DNg12 and JO
               drives (nested), plus a weight-matched random-input sham (4 real
               DNg12 presynaptic partners matched to CB1582 on count/synapses/net).

Verdict (per leg family / wing / overall)
-----------------------------------------
GO      : a mechanosensory or ascending-relay drive fires >= 1 target DN
          (>= 3 spikes in 1 s), beats the nearest-size sham on that DN, and no
          primary antennal DN fires in that condition.
PARTIAL : the DNs exist, the direct readout works, and some drive fires them,
          but only pooled/top-presynaptic (anatomical) drives work, or the
          mechanosensory drive is non-specific / does not beat its sham.
NO-GO   : the type is absent from 630, the direct readout cannot fire, or no
          tested drive fires the DNs.
Wing (wPN1) gets its own verdict from presence alone: absent from the 630
brain annotations/connectome means NO-GO for wing in this model.

Usage
-----
    py -3 neural/stimulate_leg_grooming_test.py --list
    py -3 neural/stimulate_leg_grooming_test.py
    py -3 neural/stimulate_leg_grooming_test.py --only asc_to_dng12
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
import stimulate_dn_test as sdt  # noqa: E402  (validated 1 s engine)

DEFAULT_MODEL_DIR = sdt.DEFAULT_MODEL_DIR
DEFAULT_ANNOTATIONS = sdt.DEFAULT_ANNOTATIONS
DEFAULT_ANNOTATIONS_630 = sdt.DEFAULT_ANNOTATIONS_630
DEFAULT_OUT = HERE / "data" / "dn_leg_grooming_stimulation.json"

DURATION_S = sdt.DURATION_S      # 1.0 s, one trial
DT_MS = sdt.DT_MS                # 0.1 ms
SEED = sdt.SEED                  # 20261210
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES  # >= 3 spikes in 1 s is a response
SPECIFIC_MARGIN = 1.25           # a driver must beat its sham by 25 %
MATCHED_SHAM_COUNT = 4           # same size as CB1582
MATCHED_SEARCH = 4000
ENGINE_NOTE = ("stimulate_dn_test.simulate(), the 1 s engine of "
               "stimulate_dn_test.py (reused unchanged)")

SAD093 = 720575940630907434
MN9_ROOT = 720575940660219265
# Antennal grooming readouts (same ids as stimulate_dn_test.py).
ANTENNAL_SPECS = [
    dict(name="aDN1_R", root_id=720575940616185531, side="right",
         annotation="783 DNg62 / 630 DNge197 (aDN1), right"),
    dict(name="aDN1_L", root_id=720575940624319124, side="left",
         annotation="783 DNg62 / 630 DNge197 (aDN1), left"),
    dict(name="aDN2_R", root_id=720575940629806974, side="right",
         annotation="783/630 DNge078 (aDN2), right"),
    dict(name="aDN2_630only", root_id=720575940624220925, side="right",
         annotation="630 DNge078 (aDN2), right; no 783 row, secondary"),
]
LEG_TYPES = ["DNg11", "DNg12_a", "DNg12_b", "DNg12_c", "DNg12_d", "DNg12_e"]
LEG12_TYPES = [t for t in LEG_TYPES if t.startswith("DNg12")]
# Literature command name for wing grooming; searched for, not assumed present.
WING_COMMAND_NAMES = ["wPN1", "wpN1"]
MECHANO_CATEGORIES = ("sensory_mechano", "ascending_relay")

ANNOTATION_COLUMNS = [
    "root_id", "super_class", "cell_class", "cell_sub_class", "cell_type",
    "hemibrain_type", "side", "nerve", "top_nt", "synonyms", "supertype",
]
CONNECTIVITY_COLUMNS = [
    "Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory",
]


# ---------------------------------------------------------------------------
# helpers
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
    """Official FlyWire annotation TSV, indexed by root_id (missing cols -> NaN)."""
    header = pd.read_csv(path, sep="\t", nrows=0)
    columns = [c for c in ANNOTATION_COLUMNS if c in header.columns]
    df = pd.read_csv(path, sep="\t", low_memory=False, usecols=columns)
    df = df.drop_duplicates("root_id").set_index("root_id")
    for column in ANNOTATION_COLUMNS[1:]:
        if column not in df.columns:
            df[column] = np.nan
    return df


def type_roots_in630(ctx: dict, cell_type: str) -> list[int]:
    """Exact cell_type roots in 630, union of the 783 and 630-era annotations."""
    roots = set()
    for ann in (ctx["ann"], ctx["ann630"]):
        if ann is None:
            continue
        mask = ann["cell_type"].astype(str) == cell_type
        roots.update(int(r) for r in ann.index[mask] if int(r) in ctx["id2i"])
    return sorted(roots)


def prefix_roots_in630(ctx: dict, prefix: str) -> list[int]:
    roots = set()
    for ann in (ctx["ann"], ctx["ann630"]):
        if ann is None:
            continue
        mask = ann["cell_type"].astype(str).str.startswith(prefix)
        roots.update(int(r) for r in ann.index[mask] if int(r) in ctx["id2i"])
    return sorted(roots)


def annotation_row(ann: pd.DataFrame | None, root_id: int) -> dict | None:
    if ann is None or root_id not in ann.index:
        return None
    row = ann.loc[root_id]
    return dict(
        cell_type=text(row.get("cell_type")),
        cell_class=text(row.get("cell_class")),
        cell_sub_class=text(row.get("cell_sub_class")),
        super_class=text(row.get("super_class")),
        hemibrain_type=text(row.get("hemibrain_type")),
        side=text(row.get("side")),
        nerve=text(row.get("nerve")),
        top_nt=text(row.get("top_nt")),
    )


# ---------------------------------------------------------------------------
# resolution: presence, presynaptic inputs, drive sets
# ---------------------------------------------------------------------------
def resolve(args: argparse.Namespace) -> dict:
    """Locate every id, load incoming connectivity to the leg DNs, group inputs."""
    model_dir = Path(args.model_dir)
    required = [
        model_dir / ec.COMPLETENESS_FILE,
        model_dir / ec.CONNECTIVITY_FILE,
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
    ctx = dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann, ann630=ann630)

    # --- presence of every queried type (exact cell_type, both releases) ---
    presence_types = {}
    for cell_type in LEG_TYPES + ["DNg62", "DNge078"]:
        entry = {}
        for label, table in (("783", ann), ("630ann", ann630)):
            if table is None:
                entry[label] = None
                continue
            roots = [int(r) for r in table.index[table["cell_type"].astype(str) == cell_type]]
            entry[label] = dict(
                n_annotated=len(roots),
                n_in_630=sum(1 for r in roots if r in id2i),
                roots_in_630=sorted(r for r in roots if r in id2i),
            )
        entry["union_in_630"] = type_roots_in630(ctx, cell_type)
        presence_types[cell_type] = entry

    # --- wing-grooming command (wPN1): search every text column, both releases ---
    wing_hits = []
    for label, table in (("783", ann), ("630ann", ann630)):
        if table is None:
            continue
        for column in table.columns:
            if table[column].dtype != object:
                continue
            for needle in WING_COMMAND_NAMES + ["wing"]:
                mask = table[column].astype(str).str.contains(needle, case=False, na=False)
                for root_id in table.index[mask]:
                    wing_hits.append(dict(
                        release=label, column=column, needle=needle,
                        root_id=int(root_id), in_630=int(root_id) in id2i,
                        cell_type=text(table.at[root_id, "cell_type"]),
                    ))
    wpn_hits = [h for h in wing_hits if h["needle"].lower() == "wpn1"]
    wing_word_hits_celltype = [h for h in wing_hits if h["needle"] == "wing"
                               and h["column"] in ("cell_type", "hemibrain_type")]

    # --- sensory inventory of the 630 ids (which nerves exist at all?) ---
    ann_in = ann[ann.index.isin(ids)]
    sensory_in = ann_in[ann_in["super_class"].astype(str) == "sensory"]
    mechano_in = sensory_in[sensory_in["cell_class"].astype(str) == "mechanosensory"]
    sensory_inventory = dict(
        n_sensory_in_630=int(len(sensory_in)),
        n_mechanosensory_in_630=int(len(mechano_in)),
        sensory_nerves_783=sorted(str(x) for x in sensory_in["nerve"].dropna().unique()),
        mechanosensory_by_nerve={
            str(k): int(v) for k, v in
            mechano_in.groupby("nerve", dropna=False).size().items()},
        mechanosensory_by_subclass_type={
            f"{k[0]}|{k[1]}": int(v) for k, v in
            mechano_in.groupby([mechano_in["cell_sub_class"].fillna(""),
                                  mechano_in["cell_type"].fillna("")]).size().items()
            if v >= 5},
        n_ascending_cv_in_630=int(
            ((ann630["super_class"].astype(str) == "ascending")
             & (ann630["nerve"].astype(str) == "CV")
             & ann630.index.isin(ids)).sum()) if ann630 is not None else None,
        note=("The 630 model is a brain model: its annotated sensory nerves are "
              "head nerves (AN, MxLbN, ON, aPhN, PhN, OCN). There is no leg or "
              "wing afferent in the annotations; leg/wing mechanosensory input "
              "can only reach brain DNs through ascending (CV) relay neurons."),
    )

    # --- leg DN readouts: exact 630-era types present in the model ---
    leg_readouts = []
    leg_by_type: dict[str, list[int]] = {}
    for cell_type in LEG_TYPES:
        roots = type_roots_in630(ctx, cell_type)
        leg_by_type[cell_type] = roots
        for k, root_id in enumerate(roots, start=1):
            meta = annotation_row(ann, root_id) or annotation_row(ann630, root_id) or {}
            side = meta.get("side") or "?"
            leg_readouts.append(dict(
                name=f"{cell_type}_{side}_{k}",
                root_id=root_id,
                family=("leg11" if cell_type == "DNg11" else f"leg12_{cell_type[-1]}"),
                cell_type=cell_type,
                side=side,
                primary=True,
                annotation=f"630 {cell_type}, {side}",
            ))
    antennal_readouts = [
        dict(r, family="antennal", cell_type=("DNg62" if r["name"].startswith("aDN1")
                                              else "DNge078"),
             primary=r["name"] != "aDN2_630only")
        for r in ANTENNAL_SPECS
    ]
    readouts = leg_readouts + antennal_readouts + [
        dict(name="MN9", root_id=MN9_ROOT, family="feeding", cell_type="CB0701",
             side="right", primary=False,
             annotation="CB0701 (MN9), right; positive control, not a DN"),
    ]
    for spec in readouts:
        if spec["root_id"] not in id2i:
            raise SystemExit(f"readout {spec['name']} ({spec['root_id']}) not in 630; stop.")
    if SAD093 not in id2i:
        raise SystemExit("SAD093 is not in the 630 model; stop.")
    ctx["readouts"] = readouts
    ctx["leg_by_type"] = leg_by_type
    ctx["leg_roots"] = [r["root_id"] for r in leg_readouts]
    ctx["antennal_roots"] = [r["root_id"] for r in antennal_readouts]

    presence = dict(
        types=presence_types,
        wing_command=dict(
            names_searched=WING_COMMAND_NAMES,
            n_hits_wpn1=len(wpn_hits),
            hits_wpn1=wpn_hits[:20],
            n_hits_wing_in_cell_type_or_hemibrain=len(wing_word_hits_celltype),
            hits_wing=wing_word_hits_celltype[:20],
            n_in_630=0,
            note=("wPN1 (wing grooming command pair, VNC interneurons) has no row "
                  "in either official annotation release and no cell type "
                  "containing 'wing' exists in either file, so there is no wPN1 "
                  "readout in the 630 brain model. Wing grooming cannot be tested "
                  "here; that is reported as NO-GO (absent), not simulated."),
        ),
        sensory_inventory=sensory_inventory,
        leg_counts={t: len(leg_by_type[t]) for t in LEG_TYPES},
        n_leg_in_630=len(leg_readouts),
    )
    ctx["presence"] = presence

    # --- incoming connectivity to the leg DNs and to the antennal DNs ---
    def load_incoming(root_ids: list[int]) -> pd.DataFrame:
        idx = [id2i[r] for r in root_ids]
        df = pq.read_table(
            model_dir / ec.CONNECTIVITY_FILE,
            columns=CONNECTIVITY_COLUMNS,
            filters=[("Postsynaptic_Index", "in", idx)],
        ).to_pandas()
        df["pre_root"] = ids[df["Presynaptic_Index"].to_numpy()]
        df["post_root"] = ids[df["Postsynaptic_Index"].to_numpy()]
        df["net"] = df["Excitatory"] * df["Connectivity"]
        return df

    pin = load_incoming(ctx["leg_roots"])
    pin_ant = load_incoming(ctx["antennal_roots"])
    ctx["pin"] = pin
    ctx["pin_ant"] = pin_ant

    def meta_of(root_id: int, field: str):
        """783 annotation first, 630-era fallback (matches earlier tests)."""
        for table in (ann, ann630):
            if table is not None and int(root_id) in table.index:
                value = text(table.at[int(root_id), field])
                if value is not None:
                    return value
        return None

    for field, column in (("cell_type", "pre_type"), ("super_class", "pre_super"),
                          ("cell_class", "pre_class"), ("cell_sub_class", "pre_sub"),
                          ("nerve", "pre_nerve"), ("side", "pre_side")):
        lookup = {int(r): meta_of(int(r), field) for r in pin["pre_root"].unique()}
        pin[column] = pin["pre_root"].map(lookup)
    pin["post_type"] = pin["post_root"].map(
        lambda r: meta_of(int(r), "cell_type"))
    ctx["meta_of"] = meta_of

    # SAD093 direct edges: leg DNs (expect none) vs antennal DNs (known drives).
    sad_leg = pin[pin["pre_root"] == SAD093]
    ctx["sad093_to_leg_synapses"] = int(sad_leg["Connectivity"].sum())
    sad_ant = pin_ant[pin_ant["pre_root"] == SAD093]
    ctx["sad093_to_antennal"] = [
        dict(post_root=int(row["post_root"]), synapses=int(row["Connectivity"]))
        for _, row in sad_ant.iterrows()
    ]
    return ctx


# ---------------------------------------------------------------------------
# presynaptic grouping (step 2 of the plan)
# ---------------------------------------------------------------------------
def group_inputs(ctx: dict) -> dict:
    """Top presynaptic partners of each leg group, grouped by cell type."""
    pin = ctx["pin"]
    groups = {
        "DNg11": ["DNg11"],
        "DNg12_all": LEG12_TYPES,
        "DNg12_a": ["DNg12_a"], "DNg12_b": ["DNg12_b"], "DNg12_c": ["DNg12_c"],
        "DNg12_d": ["DNg12_d"], "DNg12_e": ["DNg12_e"],
    }
    out = {}
    for name, types in groups.items():
        sub = pin[pin["post_type"].isin(types)]
        entry = dict(
            cell_types=types,
            n_post=len(ctx["leg_by_type"][types[0]]) if len(types) == 1
            else sum(len(ctx["leg_by_type"][t]) for t in types),
            in_synapses=int(sub["Connectivity"].sum()),
            in_excitatory_synapses=int(sub.loc[sub["Excitatory"] == 1, "Connectivity"].sum()),
            in_inhibitory_synapses=int(sub.loc[sub["Excitatory"] == -1, "Connectivity"].sum()),
            in_net_signed=int(sub["net"].sum()),
            n_presynaptic_neurons=int(sub["pre_root"].nunique()),
        )
        agg = (sub.groupby("pre_root")
               .agg(synapses=("Connectivity", "sum"), net_signed=("net", "sum"),
                    pre_type=("pre_type", "first"), pre_super=("pre_super", "first"),
                    pre_class=("pre_class", "first"), pre_sub=("pre_sub", "first"),
                    pre_nerve=("pre_nerve", "first")))
        entry["n_presynaptic_net_positive"] = int((agg["net_signed"] > 0).sum())
        entry["by_super_class"] = [
            dict(super_class=(None if pd.isna(k) else str(k)), synapses=int(v["synapses"]),
                 net_signed=int(v["net_signed"]), n_neurons=int(v["n"]))
            for k, v in sub.groupby("pre_super", dropna=False)
            .agg(synapses=("Connectivity", "sum"), net_signed=("net", "sum"),
                 n=("pre_root", "nunique")).sort_values("synapses", ascending=False).iterrows()
        ]
        for key, frame in (("sensory_by_cell_type", sub[sub["pre_super"] == "sensory"]),
                           ("ascending_by_cell_type", sub[sub["pre_super"].isin(
                               ["ascending", "sensory_ascending"])])):
            if frame.empty:
                entry[key] = []
                continue
            grouped = (frame.groupby(["pre_type", "pre_class", "pre_sub"], dropna=False)
                       .agg(synapses=("Connectivity", "sum"), net_signed=("net", "sum"),
                            n_neurons=("pre_root", "nunique"))
                       .sort_values("synapses", ascending=False).head(15))
            entry[key] = [
                dict(cell_type=(None if pd.isna(k[0]) else str(k[0])),
                     cell_class=(None if pd.isna(k[1]) else str(k[1])),
                     cell_sub_class=(None if pd.isna(k[2]) else str(k[2])),
                     synapses=int(row["synapses"]), net_signed=int(row["net_signed"]),
                     n_neurons=int(row["n_neurons"]))
                for k, row in grouped.iterrows()
            ]
        # agg has one row per presynaptic neuron, so "count" is the neuron count
        # (also correct for the unannotated/None type groups).
        by_type = (agg.groupby(["pre_type", "pre_super"], dropna=False)
                   .agg(synapses=("synapses", "sum"), net_signed=("net_signed", "sum"),
                        n_neurons=("synapses", "count"))
                   .sort_values("net_signed", ascending=False).head(15))
        entry["top_excitatory_cell_types"] = [
            dict(cell_type=(None if pd.isna(k[0]) else str(k[0])),
                 super_class=(None if pd.isna(k[1]) else str(k[1])),
                 synapses=int(row["synapses"]), net_signed=int(row["net_signed"]),
                 n_neurons=int(row["n_neurons"]))
            for k, row in by_type.iterrows()
        ]
        entry["top_presynaptic_neurons"] = [
            dict(root_id=int(root_id), cell_type=(None if pd.isna(row["pre_type"]) else str(row["pre_type"])),
                 super_class=(None if pd.isna(row["pre_super"]) else str(row["pre_super"])),
                 synapses=int(row["synapses"]), net_signed=int(row["net_signed"]))
            for root_id, row in agg.sort_values("net_signed", ascending=False).head(15).iterrows()
        ]
        out[name] = entry
    out["antennal_aDN"] = dict(
        note="Reference only; SAD093 input is documented in stimulate_dn_test.py.",
        sad093_synapses_to_antennal=ctx.get("sad093_to_antennal", []),
        sad093_synapses_to_leg=int(ctx.get("sad093_to_leg_synapses", 0)),
    )
    ctx["target_inputs"] = out
    return out


# ---------------------------------------------------------------------------
# drive sets and shams
# ---------------------------------------------------------------------------
def presynaptic_agg(ctx: dict, post_types: list[str]) -> pd.DataFrame:
    """Per-neuron presynaptic aggregate onto a leg group."""
    sub = ctx["pin"][ctx["pin"]["post_type"].isin(post_types)]
    return (sub.groupby("pre_root")
            .agg(synapses=("Connectivity", "sum"), net_signed=("net", "sum"),
                 pre_super=("pre_super", "first"), pre_class=("pre_class", "first"),
                 pre_type=("pre_type", "first")))


def build_drive_sets(ctx: dict) -> dict:
    pin = ctx["pin"]
    leg_set = set(ctx["leg_roots"])
    ant_set = set(ctx["antennal_roots"])
    readout_set = leg_set | ant_set | {MN9_ROOT}

    def net_positive_roots(post_types, extra_filter=None):
        agg = presynaptic_agg(ctx, post_types)
        keep = agg["net_signed"] > 0
        if extra_filter is not None:
            keep &= extra_filter(agg)
        roots = [int(r) for r in agg.index[keep]
                 if int(r) not in readout_set]
        return sorted(roots), agg

    sets: dict[str, dict] = {}

    def add(name, label, category, roots, note):
        roots = sorted({int(r) for r in roots if int(r) in ctx["id2i"]})
        if not roots:
            raise SystemExit(f"drive set {name!r} is empty after the 630 filter; stop.")
        sets[name] = dict(id=name, label=label, category=category,
                          roots=roots, note=note)

    add("sad093", "SAD093 (antennal grooming driver) 100 Hz", "antennal_ref",
        [SAD093], "the one SAD093 neuron; known aDN1/aDN2 driver, no direct "
                  "edge to DNg11/DNg12 in the 630 connectome (checked in pin)")
    add("jo_all", "all JO neurons (JO*) 100 Hz", "sensory_mechano",
        prefix_roots_in630(ctx, "JO"),
        "antennal mechanosensory (Johnston's organ) mass drive, includes the "
        "JO-FV grooming subgroup; antennal-mechanosensory reference/comparator")
    add("bm_inom_all", "all BM_InOm eye-bristle neurons 100 Hz", "sensory_mechano",
        type_roots_in630(ctx, "BM_InOm"),
        "BM_InOm is the mechanosensory type presynaptic to DNg12_e; this is the "
        "whole annotated population, not only the direct partners")
    bm_roots, _ = net_positive_roots(
        LEG12_TYPES,
        lambda a: (a["pre_super"] == "sensory") & (a["pre_class"] == "mechanosensory"))
    add("bm_to_dng12", f"mechanosensory neurons presynaptic to DNg12 ({len(bm_roots)}) 100 Hz",
        "sensory_mechano", bm_roots,
        "direct mechanosensory partners of DNg12 with net-positive weight "
        "(head/eye bristles, mostly onto DNg12_e); there is no leg afferent "
        "in this brain model")
    asc11_roots, _ = net_positive_roots(
        ["DNg11"],
        lambda a: a["pre_super"].isin(["ascending", "sensory_ascending"]))
    add("asc_to_dng11", f"ascending neurons presynaptic to DNg11 ({len(asc11_roots)}) 100 Hz",
        "ascending_relay", asc11_roots,
        "VNC->brain ascending (CV) partners of DNg11 with net-positive weight; "
        "the only route by which leg mechanosensory input could reach DNg11 "
        "in this brain model")
    asc12_roots, _ = net_positive_roots(
        LEG12_TYPES,
        lambda a: a["pre_super"].isin(["ascending", "sensory_ascending"]))
    add("asc_to_dng12", f"ascending neurons presynaptic to DNg12 ({len(asc12_roots)}) 100 Hz",
        "ascending_relay", asc12_roots,
        "VNC->brain ascending (CV) partners of DNg12 with net-positive weight "
        "(incl. AN_GNG_113/196/6); candidate leg-mechanosensory relay")
    add("angng6", "AN_GNG_6 (strongest ascending type onto DNg12) 100 Hz",
        "ascending_relay", type_roots_in630(ctx, "AN_GNG_6"),
        "2 neurons; 222 excitatory synapses onto DNg12 (a/b/c), the strongest "
        "ascending excitatory cell type in pin")
    pre11_roots, _ = net_positive_roots(["DNg11"])
    add("pre11_exc", f"all net-positive presynaptic neurons of DNg11 ({len(pre11_roots)}) 100 Hz",
        "presynaptic_pooled", pre11_roots,
        "every net-positive direct partner of DNg11 (readouts excluded); "
        "anatomical reachability test, not a sensory entry point")
    pre12_roots, _ = net_positive_roots(LEG12_TYPES)
    add("pre12_exc", f"all net-positive presynaptic neurons of DNg12 ({len(pre12_roots)}) 100 Hz",
        "presynaptic_pooled", pre12_roots,
        "every net-positive direct partner of DNg12 (leg/antennal readouts "
        "excluded, so aDN neurons cannot fire by direct drive here)")
    add("sad034_cb0368", "SAD034 + CB0368 (top central input to DNg11) 100 Hz",
        "presynaptic_top_type",
        type_roots_in630(ctx, "SAD034") + type_roots_in630(ctx, "CB0368"),
        "177 + 171 excitatory synapses onto DNg11; minimal anatomical drive")
    add("cb1582", "CB1582 (top central input to DNg12) 100 Hz",
        "presynaptic_top_type", type_roots_in630(ctx, "CB1582"),
        "471 excitatory synapses onto DNg12; minimal anatomical drive")
    add("dnge027", "DNge027 (top DN input to DNg12) 100 Hz",
        "presynaptic_top_type", type_roots_in630(ctx, "DNge027"),
        "2 neurons, 724 excitatory synapses onto DNg12; descending-to-descending "
        "brain collateral, anatomical drive only")
    add("cm01c", "cM01c (top single presynaptic neuron of DNg11) 100 Hz",
        "presynaptic_top_type", type_roots_in630(ctx, "cM01c"),
        "1 visual-centrifugal neuron, 127 excitatory synapses onto DNg11")
    ctx["drive_sets"] = sets
    return sets


def choose_shams(ctx: dict, sets: dict) -> dict:
    """Nested random same-size shams plus a weight-matched input sham."""
    ids, id2i = ctx["ids"], ctx["id2i"]
    n = ids.size
    readout_idx = {id2i[r["root_id"]] for r in ctx["readouts"]}
    drive_idx = {id2i[r] for s in sets.values() for r in s["roots"]}
    has_direct = np.zeros(n, dtype=bool)
    for frame in (ctx["pin"], ctx["pin_ant"]):
        has_direct[frame["Presynaptic_Index"].to_numpy()] = True
    pool = np.array([i for i in range(n)
                     if i not in readout_idx and i not in drive_idx
                     and not has_direct[i]], dtype=np.int64)
    sizes = sorted({
        4,
        len(ctx["leg_by_type"]["DNg12_a"]) and sum(len(ctx["leg_by_type"][t]) for t in LEG12_TYPES),
        len(sets["bm_to_dng12"]["roots"]),
        len(sets["pre12_exc"]["roots"]),
        len(sets["jo_all"]["roots"]),
    })
    if pool.size < max(sizes):
        raise SystemExit("not enough neurons left for the random shams; stop.")
    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    shams = {}
    for size in sizes:
        shams[f"sham_random_{size}"] = dict(
            indices=pool[:size], size=int(size), hz=100.0,
            note=(f"{size} random neurons with no direct edge to any leg/antennal "
                  f"readout and not in any drive set; exact size matches a real "
                  f"drive (nested with the other shams)"))

    # Weight-matched random input: real net-positive DNg12 partners matched to
    # CB1582 on count (4), total synapses and net sign.
    agg = presynaptic_agg(ctx, LEG12_TYPES)
    # Exclude readouts and the small top-type drives being tested; partners that
    # are also in the pooled/mass drives are allowed (they are real partners).
    tested_small = set()
    for key in ("sad034_cb0368", "cb1582", "dnge027", "cm01c", "angng6", "sad093"):
        tested_small.update(sets[key]["roots"])
    readout_set = set(ctx["leg_roots"]) | set(ctx["antennal_roots"]) | {MN9_ROOT}
    cand = agg[(agg["net_signed"] > 0)
               & ~agg.index.isin(list(tested_small | readout_set))]
    ref_roots = sets["cb1582"]["roots"]
    ref_syn = float(agg.loc[ref_roots, "synapses"].sum())
    ref_net = float(agg.loc[ref_roots, "net_signed"].sum())
    pool_roots = cand.index.to_numpy(dtype=np.int64)
    syn = cand["synapses"].to_numpy(dtype=np.float64)
    net = cand["net_signed"].to_numpy(dtype=np.float64)
    gen = np.random.default_rng(SEED + 1)
    best = None
    for _ in range(MATCHED_SEARCH):
        pick = gen.choice(pool_roots.size, size=MATCHED_SHAM_COUNT, replace=False)
        score = abs(syn[pick].sum() - ref_syn) + abs(net[pick].sum() - ref_net)
        if best is None or score < best[0]:
            best = (score, pick)
    pick = best[1]
    shams["sham_input_matched"] = dict(
        indices=np.array([id2i[int(pool_roots[i])] for i in pick], dtype=np.int64),
        size=MATCHED_SHAM_COUNT, hz=100.0,
        note=(f"{MATCHED_SHAM_COUNT} random real DNg12 presynaptic partners "
              f"({int(syn[pick].sum())} synapses, net {int(net[pick].sum())}) "
              f"matched on count and weight to CB1582 -> DNg12 "
              f"({int(ref_syn)} synapses, net {int(ref_net)}); same size and "
              f"same weight, random identity"))
    ctx["sham_sizes"] = sizes
    return shams


# ---------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------
def build_conditions(ctx: dict, sets: dict, shams: dict) -> list[dict]:
    conds = []

    def to_index(roots) -> np.ndarray:
        return np.array(sorted({ctx["id2i"][int(r)] for r in roots}), dtype=np.int64)

    def add(cid, kind, category, label, indices, hz, note):
        conds.append(dict(id=cid, kind=kind, category=category, label=label,
                          indices=np.asarray(indices, dtype=np.int64),
                          hz=float(hz), note=note))

    add("rest", "control", "control", "no stimulation", [], 0.0,
        "noise floor; the network starts at rest")
    add("direct_dng11_100", "control", "readout_check",
        "DNg11 driven directly at 100 Hz", to_index(ctx["leg_by_type"]["DNg11"]), 100.0,
        "the readout neurons themselves receive the Poisson drive")
    add("direct_dng11_150", "control", "readout_check",
        "DNg11 driven directly at 150 Hz", to_index(ctx["leg_by_type"]["DNg11"]), 150.0,
        "the readout neurons themselves receive the Poisson drive")
    all12 = [r for t in LEG12_TYPES for r in ctx["leg_by_type"][t]]
    add("direct_dng12_100", "control", "readout_check",
        "DNg12 (all subtypes) driven directly at 100 Hz", to_index(all12), 100.0,
        "the readout neurons themselves receive the Poisson drive")
    add("direct_dng12_150", "control", "readout_check",
        "DNg12 (all subtypes) driven directly at 150 Hz", to_index(all12), 150.0,
        "the readout neurons themselves receive the Poisson drive")

    order = ["sad093", "jo_all", "bm_inom_all", "bm_to_dng12",
             "asc_to_dng11", "asc_to_dng12", "angng6",
             "pre11_exc", "pre12_exc", "sad034_cb0368", "cb1582",
             "dnge027", "cm01c"]
    for name in order:
        s = sets[name]
        cid = {"jo_all": "jo_100", "sad093": "sad093_100"}.get(name, f"{name}_100")
        add(cid, "drive", s["category"], s["label"], to_index(s["roots"]), 100.0, s["note"])
    for name, sham in shams.items():
        add(name, "sham", "sham", sham["note"], sham["indices"], sham["hz"], sham["note"])
    return conds


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def readout_rows(ctx: dict, result: dict, cond: dict) -> list[dict]:
    rows = []
    drive = set(int(x) for x in cond["indices"])
    for spec in ctx["readouts"]:
        idx = ctx["id2i"][spec["root_id"]]
        times = result["readout_times"][idx]
        count = int(times.size)
        rows.append(dict(
            name=spec["name"], root_id=spec["root_id"], family=spec["family"],
            cell_type=spec["cell_type"], side=spec.get("side"),
            primary=bool(spec["primary"]),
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
    return dict(
        id=cond["id"], kind=cond["kind"], category=cond["category"],
        label=cond["label"], note=cond["note"],
        drive=dict(
            n_neurons=int(driven.size),
            rate_hz=float(cond["hz"]),
            root_ids=([int(ctx["ids"][i]) for i in driven] if driven.size else []),
            measured_mean_rate_hz=(
                round(float(counts[driven].mean() / DURATION_S), 2)
                if driven.size else 0.0),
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


# ---------------------------------------------------------------------------
# summary and verdict
# ---------------------------------------------------------------------------
def summarise(doc: dict) -> dict:
    conds = {c["id"]: c for c in doc["conditions"]}
    readouts = doc["readouts"]
    leg11 = [r["name"] for r in readouts if r["family"] == "leg11"]
    leg12 = [r["name"] for r in readouts if r["family"].startswith("leg12")]
    leg12_by_sub = {t: [r["name"] for r in readouts if r["cell_type"] == t]
                    for t in LEG12_TYPES}
    antennal = [r["name"] for r in readouts if r["family"] == "antennal" and r["primary"]]

    def row(cid, name):
        cond = conds.get(cid)
        return None if cond is None else next(
            (r for r in cond["readouts"] if r["name"] == name), None)

    def spikes(cid, name):
        r = row(cid, name)
        return None if r is None else int(r["spikes"])

    def fam_max(cid, names):
        vals = [spikes(cid, n) for n in names]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def fam_total(cid, names):
        vals = [spikes(cid, n) for n in names]
        return None if any(v is None for v in vals) else int(sum(vals))

    full = all(c in conds for c in ("rest", "direct_dng11_100", "direct_dng12_100"))

    # 1. Direct readout validation per family.
    direct = {}
    for fam, names, cid100, cid150 in (
            ("leg11", leg11, "direct_dng11_100", "direct_dng11_150"),
            ("leg12", leg12, "direct_dng12_100", "direct_dng12_150")):
        direct[fam] = dict(
            at_100={n: spikes(cid100, n) for n in names},
            at_150={n: spikes(cid150, n) for n in names},
            max_100=fam_max(cid100, names),
            max_150=fam_max(cid150, names),
            ok_100=bool(fam_max(cid100, names) is not None
                        and fam_max(cid100, names) >= MIN_SPIKES
                        and (fam_total(cid100, names) or 0) >= MIN_SPIKES),
        )

    # 2. Sham ceilings (global and nearest-size) per readout neuron.
    sham_conds = [c for c in doc["conditions"] if c["kind"] == "sham"]
    sham_sizes = sorted({c["drive"]["n_neurons"] for c in sham_conds
                         if c["id"].startswith("sham_random_")})
    sham_by_size = {c["drive"]["n_neurons"]: c["id"] for c in sham_conds
                    if c["id"].startswith("sham_random_")}

    def nearest_sham(name, n_neurons):
        if not sham_sizes:
            return (None, 0)
        size = min(sham_sizes, key=lambda s: (abs(s - n_neurons), s))
        value = spikes(sham_by_size[size], name) or 0
        matched = spikes("sham_input_matched", name) or 0
        if matched > value and n_neurons <= MATCHED_SHAM_COUNT * 2:
            return ("sham_input_matched", int(matched))
        return (sham_by_size[size], int(value))

    sham_ceiling = {}
    for spec in readouts:
        best_cid, best_val = None, -1
        for c in sham_conds:
            v = spikes(c["id"], spec["name"]) or 0
            if v > best_val:
                best_cid, best_val = c["id"], v
        sham_ceiling[spec["name"]] = dict(max_spikes=int(best_val), condition=best_cid,
                                          sham_input_matched_spikes=spikes("sham_input_matched", spec["name"]))

    # 3. Drivers (>= MIN_SPIKES) that beat their sham, per leg neuron.
    drivers = {n: [] for n in leg11 + leg12}
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        ant_fired = any((spikes(c["id"], n) or 0) >= MIN_SPIKES for n in antennal)
        for name in leg11 + leg12:
            spk = spikes(c["id"], name)
            if spk is None or spk < MIN_SPIKES:
                continue
            sham_cid, sham_val = nearest_sham(name, c["drive"]["n_neurons"])
            beats = spk > SPECIFIC_MARGIN * sham_val if sham_val else spk > 0
            r = row(c["id"], name) or {}
            drivers[name].append(dict(
                dn=name, condition=c["id"], category=c["category"],
                n_neurons=c["drive"]["n_neurons"], spikes=int(spk),
                rate_hz=r.get("rate_hz"), latency_ms=r.get("latency_ms"),
                best_sham=int(sham_val), best_sham_condition=sham_cid,
                beats_best_sham=bool(beats),
                antennal_fired=bool(ant_fired),
                specific=bool(beats and not ant_fired),
            ))
    for name in drivers:
        drivers[name].sort(key=lambda d: (-d["spikes"], d["n_neurons"]))

    # 4. Per-family verdicts.
    def family_verdict(fam, names):
        mine = [d for n in names for d in drivers[n]]
        mech = [d for d in mine if d["category"] in MECHANO_CATEGORIES]
        mech_specific = [d for d in mech if d["specific"]]
        anat = [d for d in mine if d["category"].startswith("presynaptic")]
        if not full:
            return dict(code="n/a", reason="partial run: direct/rest conditions missing",
                        mechano_drivers=mech, mechano_specific=mech_specific,
                        anatomy_drivers=anat)
        if not direct[fam]["ok_100"]:
            return dict(code="NO-GO",
                        reason=(f"{fam} readout does not fire under direct 100 Hz "
                                f"drive (max {direct[fam]['max_100']} spikes); "
                                "pathway results are not interpretable."),
                        mechano_drivers=mech, mechano_specific=mech_specific,
                        anatomy_drivers=anat)
        if mech_specific:
            best = {}
            for d in mech_specific:
                best.setdefault(d["dn"], d)
            txt = ", ".join(f"{d['dn']} {d['spikes']} spk ({d['condition']}, "
                            f"{d['rate_hz']:.0f} Hz, {d['latency_ms']} ms)"
                            for d in list(best.values())[:4])
            return dict(code="GO",
                        reason=(f"A mechanosensory/ascending drive fires {fam} "
                                f"specifically (beats nearest-size sham, no antennal "
                                f"DN fired): {txt}."),
                        mechano_drivers=mech, mechano_specific=mech_specific,
                        anatomy_drivers=anat)
        if mech:
            best = {}
            for d in mech:
                best.setdefault(d["dn"], d)
            txt = ", ".join(f"{d['dn']} {d['spikes']} spk ({d['condition']}, "
                            f"antennal_fired={d['antennal_fired']}, "
                            f"beats_sham={d['beats_best_sham']})"
                            for d in list(best.values())[:4])
            return dict(code="PARTIAL",
                        reason=(f"A mechanosensory/ascending drive reaches {fam} "
                                f"but is not specific (antennal co-fire or sham not "
                                f"beaten): {txt}."),
                        mechano_drivers=mech, mechano_specific=mech_specific,
                        anatomy_drivers=anat)
        if anat:
            best = {}
            for d in anat:
                best.setdefault(d["dn"], d)
            txt = ", ".join(f"{d['dn']} {d['spikes']} spk ({d['condition']}, "
                            f"{d['category']})" for d in list(best.values())[:4])
            return dict(code="PARTIAL",
                        reason=(f"{fam} exists and the direct readout works, and "
                                f"anatomical presynaptic drives fire it ({txt}), "
                                f"but no mechanosensory/ascending drive does."),
                        mechano_drivers=mech, mechano_specific=mech_specific,
                        anatomy_drivers=anat)
        return dict(code="NO-GO",
                    reason=(f"{fam} exists and the direct readout works, but no "
                            "tested mechanosensory, ascending or presynaptic "
                            "drive fired it above 3 spikes in 1 s."),
                    mechano_drivers=mech, mechano_specific=mech_specific,
                    anatomy_drivers=anat)

    verdicts = {
        "leg11_DNg11": family_verdict("leg11", leg11),
        "leg12_DNg12": family_verdict("leg12", leg12),
    }
    # Antennal reference check (SAD093 -> aDN), informational.
    sad = {n: spikes("sad093_100", n) for n in antennal}
    jo_ant = {n: spikes("jo_100", n) for n in antennal}
    verdicts["antennal_ref"] = dict(
        code=("GO" if any((v or 0) >= MIN_SPIKES for v in sad.values()) else "NO-GO"),
        reason=(f"SAD093 100 Hz -> aDN spikes {sad}; JO 100 Hz -> aDN spikes {jo_ant}. "
                "Reference for antennal-vs-leg specificity."),
        sad093_aDN_spikes=sad, jo_aDN_spikes=jo_ant,
    )
    # Wing (wPN1) from presence alone.
    wing = doc["presence"]["wing_command"]
    verdicts["wing_wPN1"] = dict(
        code="NO-GO" if wing["n_hits_wpn1"] == 0 and wing["n_in_630"] == 0 else "n/a",
        reason=("wPN1 (wing-grooming command pair) is absent from both official "
                "annotations (0 hits) and from the 630 model; wing grooming has "
                "no readout in this brain model and was not simulated."
                if wing["n_hits_wpn1"] == 0 else
                "wPN1 hits found in annotations; see presence.wing_command."),
        n_hits_wpn1=wing["n_hits_wpn1"], n_in_630=wing["n_in_630"],
    )
    # Overall.
    codes = [verdicts["leg11_DNg11"]["code"], verdicts["leg12_DNg12"]["code"]]
    if not full:
        overall = dict(code="n/a", reason="partial run (--only); rerun full for the verdict")
    elif "NO-GO" in codes and verdicts["leg11_DNg11"]["reason"].startswith("leg11 readout") \
            or "NO-GO" in codes and verdicts["leg12_DNg12"]["reason"].startswith("leg12 readout"):
        overall = dict(code="NO-GO", reason="a direct readout check failed; see leg verdicts")
    elif codes == ["GO", "GO"] and verdicts["wing_wPN1"]["code"] == "GO":
        overall = dict(code="GO", reason="leg and wing commands present and specifically driven")
    elif any(c in ("GO", "PARTIAL") for c in codes) and direct["leg11"]["ok_100"] \
            and direct["leg12"]["ok_100"]:
        overall = dict(
            code="PARTIAL" if verdicts["wing_wPN1"]["code"] == "NO-GO" or "PARTIAL" in codes else "GO",
            reason=(f"Leg verdicts: DNg11={codes[0]}, DNg12={codes[1]}; "
                    f"wing wPN1={verdicts['wing_wPN1']['code']} (absent from 630). "
                    "Overall is capped at PARTIAL while wing grooming has no "
                    "readout in this brain model."))
    else:
        overall = dict(code="NO-GO",
                       reason=f"Leg verdicts: DNg11={codes[0]}, DNg12={codes[1]}; "
                              "no tested drive fired the leg DNs specifically.")
    verdicts["overall"] = overall

    # 5. Subtype maxima (DNg12_e is the sensory/anatomical outlier candidate).
    subtype_max = {}
    for t, names in leg12_by_sub.items():
        subtype_max[t] = {
            n: fam_max(n, names) for n in
            [c["id"] for c in doc["conditions"] if c["kind"] == "drive"]
        }
        subtype_max[t]["n_neurons"] = len(names)

    return dict(
        direct_readout=direct,
        sham_sizes=sham_sizes,
        sham_ceiling=sham_ceiling,
        rest_max={n: spikes("rest", n) for n in leg11 + leg12 + antennal},
        drivers=drivers,
        leg12_subtype_max_by_drive=subtype_max,
        verdicts=verdicts,
        criteria=dict(
            response_min_spikes=MIN_SPIKES,
            specific_margin=SPECIFIC_MARGIN,
            sham_rule=("driver must beat the random sham of the nearest size on "
                       "the same DN (small drives also compared with the "
                       "weight-matched input sham) and must not fire a primary "
                       "antennal DN in the same condition"),
            mechano_categories=list(MECHANO_CATEGORIES),
        ),
    )


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def fam_stats(doc: dict, cond: dict, family: str) -> tuple[int, int]:
    rows = [r for r in cond["readouts"] if r["family"] == family]
    return (max((r["spikes"] for r in rows), default=0),
            sum(r["spikes"] for r in rows))


def print_report(doc: dict) -> None:
    p = doc["presence"]
    print(f"\npresence in 630: DNg11={p['leg_counts']['DNg11']}, " +
          ", ".join(f"{t}={p['leg_counts'][t]}" for t in LEG12_TYPES) +
          f"  (leg total {p['n_leg_in_630']}); wPN1 hits={p['wing_command']['n_hits_wpn1']}")
    inv = p["sensory_inventory"]
    print(f"sensory in 630: {inv['n_sensory_in_630']} (mechanosensory "
          f"{inv['n_mechanosensory_in_630']}, nerves {inv['sensory_nerves_783']}); "
          f"ascending CV neurons: {inv['n_ascending_cv_in_630']}")
    ti = doc["target_inputs"]
    for name in ("DNg11", "DNg12_all", "DNg12_e"):
        e = ti[name]
        sens = ", ".join(f"{s['cell_type']} {s['synapses']}" for s in e["sensory_by_cell_type"][:3]) or "none"
        print(f"  {name}: in_syn={e['in_synapses']} net={e['in_net_signed']:+d} "
              f"npre={e['n_presynaptic_neurons']} (net>0 {e['n_presynaptic_net_positive']}); "
              f"direct sensory: {sens}")
    print(f"\n{'condition':24s} {'drive_n':>7s} {'cat':20s} "
          f"{'DNg11 mx/tot':>12s} {'DNg12 mx/tot':>12s} {'aDN mx':>6s} {'MN9':>4s}")
    print("-" * 96)
    for c in doc["conditions"]:
        m11, t11 = fam_stats(doc, c, "leg11")
        rows12 = [r for r in c["readouts"] if r["family"].startswith("leg12")]
        m12 = max((r["spikes"] for r in rows12), default=0)
        t12 = sum(r["spikes"] for r in rows12)
        mant = max((r["spikes"] for r in c["readouts"] if r["family"] == "antennal"), default=0)
        mn9 = next((r["spikes"] for r in c["readouts"] if r["name"] == "MN9"), 0)
        print(f"{c['id'][:24]:24s} {c['drive']['n_neurons']:7d} {c['category'][:20]:20s} "
              f"{m11:5d}/{t11:<6d} {m12:5d}/{t12:<6d} {mant:6d} {mn9:4d}")
    print("\nresponding DNs (>=3 spikes, non-direct conditions):")
    any_hit = False
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        hits = [r for r in c["readouts"] if r["response"] and r["family"] != "feeding"]
        if hits:
            any_hit = True
            txt = ", ".join(f"{r['name']} {r['spikes']}spk/{r['rate_hz']:.0f}Hz/"
                            f"{r['latency_ms']}ms" for r in hits)
            print(f"  {c['id']}: {txt}")
    if not any_hit:
        print("  none (no drive condition fired any leg/antennal DN >=3 spikes)")
    s = doc["summary"]
    print("\ndirect readout check (max spikes): " +
          ", ".join(f"{fam}@100={v['max_100']} @150={v['max_150']}"
                    for fam, v in s["direct_readout"].items()))
    worst = max((v["max_spikes"] for v in s["sham_ceiling"].values()), default=0)
    print(f"worst sham spike count over all readouts: {worst}")
    for name, verdict in s["verdicts"].items():
        print(f"{name:16s} {verdict['code']:8s} {verdict['reason']}")


def print_list(doc_ctx: dict, conditions: list[dict], out_path: Path) -> None:
    p = doc_ctx["presence"]
    print(f"neurons: {doc_ctx['ids'].size:,}")
    print("presence in 630 (exact cell_type):")
    for t in LEG_TYPES:
        e = p["types"][t]
        print(f"  {t:8s} 783: {e['783']['n_in_630'] if e['783'] else '?'}/"
              f"{e['783']['n_annotated'] if e['783'] else '?'}  "
              f"630ann: {e['630ann']['n_in_630'] if e['630ann'] else '?'}/"
              f"{e['630ann']['n_annotated'] if e['630ann'] else '?'}  "
              f"union_in_630={len(e['union_in_630'])}")
    print(f"  wPN1: {p['wing_command']['n_hits_wpn1']} hits in either annotation "
          f"file; 'wing' in cell_type/hemibrain_type: "
          f"{p['wing_command']['n_hits_wing_in_cell_type_or_hemibrain']} "
          f"-> {'ABSENT from 630' if p['wing_command']['n_hits_wpn1'] == 0 else 'found'}")
    inv = p["sensory_inventory"]
    print(f"sensory nerves in 630: {inv['sensory_nerves_783']}; mechanosensory "
          f"by nerve: {inv['mechanosensory_by_nerve']}")
    print("conditions (1 trial x 1 s each):")
    for c in conditions:
        print(f"  {c['id']:24s} {c['kind']:7s} {c['category']:22s} "
              f"n={c['indices'].size:5d} {c['hz']:5.0f} Hz  {c['label']}")
    print(f"\nwould write {out_path}")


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
                        help="list presence, drive sets and conditions, then exit")
    args = parser.parse_args(argv)

    t_start = time.time()
    ctx = resolve(args)
    group_inputs(ctx)
    sets = build_drive_sets(ctx)
    shams = choose_shams(ctx, sets)
    conditions = build_conditions(ctx, sets, shams)
    print(f"neurons: {ctx['ids'].size:,}   leg DNs in 630: {len(ctx['leg_roots'])} "
          f"(DNg11 {len(ctx['leg_by_type']['DNg11'])}, DNg12 "
          f"{sum(len(ctx['leg_by_type'][t]) for t in LEG12_TYPES)})   "
          f"wPN1 hits: {ctx['presence']['wing_command']['n_hits_wpn1']}")

    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not args.only
        else DEFAULT_OUT.with_name(f"dn_leg_grooming_stimulation_{slug(args.only)}.json"))

    if args.list:
        print_list(ctx, conditions, out_path)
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
    print(f"synapses: {pre.size:,}   load {time.time() - t0:.1f}s")

    readout_idx = [ctx["id2i"][r["root_id"]] for r in ctx["readouts"]]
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
        rows12 = [r for r in entry["readouts"] if r["family"].startswith("leg12")]
        m11 = max((r["spikes"] for r in entry["readouts"] if r["family"] == "leg11"), default=0)
        m12 = max((r["spikes"] for r in rows12), default=0)
        hits = ", ".join(f"{r['name']} {r['spikes']}" for r in entry["readouts"]
                         if r["primary"] and r["spikes"] > 0) or "no primary DN fired"
        print(f"{time.time() - t0:.0f}s  DNg11max={m11} DNg12max={m12}  {hits[:160]}")

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(args.only),
        "only": args.only,
        "question": ("Do DNg11/DNg12 (leg grooming) and the wing-grooming command "
                     "neurons exist in the 630 brain model, what are their top "
                     "presynaptic inputs by cell type, and can a mechanosensory "
                     "(head/eye bristle, JO, ascending relay) drive fire them "
                     "specifically in 1 s?"),
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(ctx["model_dir"]),
            "connectivity": ec.CONNECTIVITY_FILE,
            "completeness": ec.COMPLETENESS_FILE,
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
            "sham_sizes": ctx["sham_sizes"],
        },
        "presence": ctx["presence"],
        "target_inputs": ctx["target_inputs"],
        "readouts": [dict(name=r["name"], root_id=r["root_id"], family=r["family"],
                          cell_type=r["cell_type"], side=r.get("side"),
                          primary=bool(r["primary"]), annotation=r["annotation"])
                     for r in ctx["readouts"]],
        "drive_sets": {
            name: dict(label=s["label"], category=s["category"], note=s["note"],
                       n_neurons=len(s["roots"]), root_ids=[int(r) for r in s["roots"]])
            for name, s in sets.items()
        },
        "shams": {
            name: dict(note=sh["note"], n_neurons=int(sh["indices"].size),
                       root_ids=[int(ctx["ids"][i]) for i in sh["indices"]])
            for name, sh in shams.items()
        },
        "conditions": entries,
        "limitations": [
            "Single trial per condition: the Poisson drive is fixed by the seed, "
            "so there is no trial-to-trial error bar.",
            "This is a brain (630) model: leg and wing primary mechanosensory "
            "afferents and the VNC command pair wPN1 are outside it, so absent "
            "means absent here, not absent in the fly. Ascending CV partners are "
            "the only leg-relay route available in the model.",
            "Driving a whole annotated population at a fixed rate is not the "
            "natural stimulus; mass drives (JO/BM_InOm) can saturate a pathway "
            "and are interpreted against size-matched shams.",
            "DNg12 is split into subtypes a-e in FlyWire; which subtype(s) the "
            "Guo et al. driver labels is not known here, so subtypes are reported "
            "separately and pooled only as an additional readout.",
            "The 630 connectome is a reconstruction; silence means silence in "
            "this model, not in the fly.",
        ],
    }
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdicts"]["overall"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print_report(doc)
    print(f"\nverdict: {doc['verdict']['code']} - {doc['verdict']['reason']}")
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
