#!/usr/bin/env python3
"""Olfaction stimulation test: do ORNs reach any descending neuron (DN)?

Question
--------
The Unity build already uses four neural decisions (taste/feeding via MN9,
antennal grooming via aDN1/aDN2, escape via the giant fibre, and bitter
rejection via MN9 suppression).  The next candidate action is approach to or
avoidance of an odour.  An earlier mass drive of all ORNs (2,221 neurons at
100 Hz in ``stimulate_steering_test.py``) gave oDN1_R only 2 spikes and MDN 0,
but the other DNs were not read.  That same run actually gave DNa02_L 68
spikes.  This script therefore reads *every* DN of the 630 model under
olfactory drive and asks:

  1. Does stimulating all ORNs at 100 Hz for 1 s fire any DN (>= 3 spikes),
     ordered by rate and latency?
  2. Is any response specific to one glomerulus (ORN cell type)?  The ten
     largest ORN cell types in the 630 model are retested one at a time.
  3. For every responding DN: does it beat a size-matched random sham and
     the no-drive floor, and does it fire under direct drive at 100 Hz
     (150 Hz follow-up only if 100 Hz is silent)?
  4. Which behaviour family does each responding DN belong to (steering,
     feeding, grooming, escape, other), and does any steering-family DN
     map onto approach/avoidance steering?

``TODOS los DNs del 630`` is operationalised as the union of the two official
annotation releases intersected with the 630 ids: ``super_class ==
descending`` in the 630-era release (supp1_v110.tsv, 1,299 neurons, a strict
superset of the 783 release's 1,086 descending neurons in 630).  MN9 (motor,
not a DN) is recorded as the feeding control.  Canonical family assignments
reuse ``analyze_dn_readout.TARGETS`` / ``GROOMING_RELATED`` and the MDN ids
of ``stimulate_mdn_test.MDN_READOUTS``; every other DN is family "other".

Method
------
Reuses the validated 1 s engine of ``neural/stimulate_dn_test.py``
(``simulate``: full 127,400-neuron LIF network, Poisson drive into v with
weight w_syn*250, dt 0.1 ms, 1 trial x 1 s per condition) and the ORN/sham
conventions of ``stimulate_taste_test.py`` / ``stimulate_mdn_test.py``.
Shams are nested random subsets (the group sham is a subset of the
all-ORN sham) drawn from neurons that are not DNs, not ORNs and not the
sugar GRNs, so a sham can never drive a DN directly.  Responder direct
drives are run in a second phase of the same invocation (top
``DIRECT_CAP`` responding DNs by spike count, individual drive), which is
why the condition list printed by ``--list`` is the fixed first phase.

Verdict rule
------------
  GO      : one glomerular group drives a steering-family DN (>= 3 spikes),
            beats the size-matched sham by > 25 %, is group-specific (no
            other group drives that DN comparably), fires no primary DN of
            another family, and the DN fires under direct drive.
  PARTIAL : olfactory drive reaches a DN specifically only as the all-ORN
            mass drive (not odour-specific), or a specific response exists
            in a non-steering / other family, or a steering hit is not
            clean (sham, cross-family or direct-drive caveat).
  NO-GO   : no DN responds specifically to any olfactory condition, despite
            the network being massively activated and direct drives firing.

No annotation assigns an attractive (approach) versus aversive (avoidance)
valence to any DN, so even a GO verdict means "olfactory access to
steering circuitry", not the sign of the turn.  That sign would remain an
authored convention and is stated in every output.

Usage
-----
    py -3 neural/stimulate_olfaction_test.py --list
    py -3 neural/stimulate_olfaction_test.py
    py -3 neural/stimulate_olfaction_test.py --only orn_da1_100,rest
    py -3 neural/stimulate_olfaction_test.py --from-json neural/data/dn_olfaction_stimulation.json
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
import analyze_dn_readout as adr  # noqa: E402  (canonical DN ids / families)
import extract_circuit as ec  # noqa: E402  (loader and model constants)
import stimulate_dn_test as sdt  # noqa: E402  (validated 1 s engine)
import stimulate_mdn_test as smt  # noqa: E402  (MDN root ids)

DEFAULT_MODEL_DIR = sdt.DEFAULT_MODEL_DIR
DEFAULT_ANNOTATIONS = sdt.DEFAULT_ANNOTATIONS
DEFAULT_ANNOTATIONS_630 = sdt.DEFAULT_ANNOTATIONS_630
DEFAULT_OUT = HERE / "data" / "dn_olfaction_stimulation.json"

DURATION_S = sdt.DURATION_S      # 1.0 s, one trial
DT_MS = sdt.DT_MS                # 0.1 ms
SEED = sdt.SEED                  # 20261210, shams and Poisson draws
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES  # >= 3 spikes in 1 s is a response
SPECIFIC_MARGIN = 1.25           # a driver must beat the sham by 25 %
N_GROUPS = 10                    # glomerular groups (largest ORN cell types)
DIRECT_CAP = 12                  # max individual responder direct drives
EXPECTED_ORN_N = 2221            # ORN population size in the 630 model

# Canonical readouts are derived from analyze_dn_readout.TARGETS (root ids,
# groups, notes) plus the MDN ids of stimulate_mdn_test.  Family names use
# the task vocabulary: steering / feeding / grooming / escape / other.
FAMILY_OF_GROUP = {"turning": "steering", "forward": "steering",
                   "escape": "escape", "grooming": "grooming",
                   "feeding": "feeding"}
NAME_OVERRIDES = {
    720575940644438551: "DNa01_R", 720575940618167579: "DNa01_alt_L",
    720575940626328707: "DNa01_alt_R", 720575940604737708: "DNa02_R",
    720575940629327659: "DNa02_L", 720575940620300308: "oDN1_R",
    720575940626730883: "oDN1_L", 720575940632499757: "GF_R",
    720575940622838154: "GF_L", 720575940660219265: "MN9_R",
    720575940645521262: "MN9_L", 720575940616185531: "aDN1_R",
    720575940624319124: "aDN1_L", 720575940629806974: "aDN2_R",
    720575940624220925: "aDN2_630only",
}
# Grouped direct-drive checks (100 Hz), targets by canonical name.
DIRECT_GROUPS = [
    dict(id="direct_gf_100", names=("GF_R", "GF_L")),
    dict(id="direct_adn_100", names=("aDN1_R", "aDN1_L", "aDN2_R", "aDN2_630only")),
    dict(id="direct_odn1_100", names=("oDN1_R", "oDN1_L")),
    dict(id="direct_dna02_100", names=("DNa02_R", "DNa02_L")),
    dict(id="direct_dna01_100", names=("DNa01_R", "DNa01_alt_L", "DNa01_alt_R")),
    dict(id="direct_mdn_100", names=tuple(r["name"] for r in smt.MDN_READOUTS)),
    dict(id="direct_mn9_100", names=("MN9_R",)),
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


def annotation_row(ann: pd.DataFrame | None, root_id: int) -> dict | None:
    if ann is None or int(root_id) not in ann.index:
        return None
    row = ann.loc[int(root_id)]
    return {c: text(row.get(c)) for c in
            ("super_class", "cell_class", "cell_sub_class", "cell_type",
             "hemibrain_type", "side", "top_nt")}


# ---------------------------------------------------------------------------
# resolution: DN universe, ORNs, groups, canonical families, shams
# ---------------------------------------------------------------------------
def build_canonical(ctx: dict) -> list[dict]:
    """Canonical DN/MN9 readouts from analyze_dn_readout + MDN ids."""
    id2i, dn_set = ctx["id2i"], ctx["dn_set"]
    out: list[dict] = []
    seen: set[int] = set()
    for t in adr.TARGETS:
        root = int(t["root_id"])
        if root not in id2i:
            continue  # 783-only neurons (DNa01_L, aDN2_L); reported in presence
        if t["is_dn"] and root not in dn_set:
            raise SystemExit(f"canonical DN {t['eon_type']} ({root}) is in 630 "
                             "but not in the descending union; the DN "
                             "definition must be fixed before simulating.")
        out.append(dict(
            name=NAME_OVERRIDES.get(root, f"{t['eon_type']}_{root}"),
            root_id=root, family=FAMILY_OF_GROUP[t["group"]],
            subfamily=t["group"], is_dn=bool(t["is_dn"]), primary=True,
            annotation=t.get("note", "")))
        seen.add(root)
    for spec in smt.MDN_READOUTS:
        root = int(spec["root_id"])
        if root in seen:
            continue
        out.append(dict(
            name=spec["name"], root_id=root, family="steering",
            subfamily="backward (MDN)", is_dn=True, primary=True,
            annotation="MDN / 630 DNpe078 (moonwalker descending neuron)"))
        seen.add(root)
    # Grooming-related DNs (secondary; not primary aDN readouts).
    for key, roots in adr.GROOMING_RELATED.items():
        for root in sorted(int(r) for r in roots):
            if root not in dn_set or root in seen:
                continue
            out.append(dict(
                name=f"rel_{key}_{root}", root_id=root, family="grooming",
                subfamily="grooming_related_secondary", is_dn=True,
                primary=False,
                annotation="grooming-related DN (Guo et al. 2022, via "
                           "analyze_dn_readout.GROOMING_RELATED); secondary"))
            seen.add(root)
    return out


def resolve(args: argparse.Namespace) -> dict:
    model_dir = Path(args.model_dir)
    required = [model_dir / ec.COMPLETENESS_FILE,
                model_dir / ec.CONNECTIVITY_FILE,
                model_dir / ec.SEZ_FILE,
                Path(args.annotations), Path(args.annotations_630)]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("missing required file(s):\n  " + "\n  ".join(missing))

    ids = ec.load_neuron_ids(model_dir)
    id2i = {int(v): i for i, v in enumerate(ids)}
    ann = load_annotation_table(Path(args.annotations))          # 783 release
    ann630 = load_annotation_table(Path(args.annotations_630))   # 630-era

    def descending(table: pd.DataFrame) -> set[int]:
        mask = table["super_class"].astype(str) == "descending"
        return {int(r) for r in table.index[mask] if int(r) in id2i}

    dn_783, dn_630 = descending(ann), descending(ann630)
    dn_roots = sorted(dn_783 | dn_630)
    ctx = dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann, ann630=ann630,
               dn_roots=dn_roots, dn_set=set(dn_roots),
               n_dn_783=len(dn_783), n_dn_630=len(dn_630),
               mn9_roots=[ec.MN9_ID, 720575940645521262])

    canonical = build_canonical(ctx)
    ctx["canonical"] = canonical
    canon_by_root = {c["root_id"]: c for c in canonical}
    ctx["canon_by_root"] = canon_by_root

    # --- ORN population and glomerular groups (top 10 cell types by size) --
    orn_mask = ann["cell_type"].astype(str).str.startswith("ORN")
    orn_roots = sorted(int(r) for r in ann.index[orn_mask] if int(r) in id2i)
    type_counts = (ann.loc[orn_roots, "cell_type"].astype(str)
                   .value_counts().to_dict())
    ranked_types = sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    groups = []
    for cell_type, n in ranked_types[:N_GROUPS]:
        roots = sorted(int(r) for r in ann.index[ann["cell_type"] == cell_type]
                       if int(r) in id2i)
        groups.append(dict(cell_type=cell_type, set_id=slug(cell_type),
                           roots=roots, n_neurons=n))
    ctx["orn_roots"], ctx["orn_type_counts"], ctx["orn_groups"] = \
        orn_roots, type_counts, groups

    # --- DN info table (every DN in the union, with both annotations) -------
    dn_info = []
    for root in dn_roots:
        a783, a630 = annotation_row(ann, root), annotation_row(ann630, root)
        canon = canon_by_root.get(root)
        ct = (a783 or {}).get("cell_type") or (a630 or {}).get("cell_type") or "DN"
        side = (a783 or {}).get("side") or (a630 or {}).get("side") or "?"
        dn_info.append(dict(
            root_id=root, idx=id2i[root],
            name=canon["name"] if canon else f"{ct}_{side}_{root}",
            canonical_name=canon["name"] if canon else None,
            family=canon["family"] if canon else "other",
            subfamily=canon["subfamily"] if canon else None,
            is_dn=True, primary=bool(canon and canon["primary"]),
            cell_type_783=(a783 or {}).get("cell_type") if a783 else None,
            hemibrain_type_783=(a783 or {}).get("hemibrain_type") if a783 else None,
            cell_type_630=(a630 or {}).get("cell_type") if a630 else None,
            side=side if side != "?" else None,
            top_nt=(a783 or {}).get("top_nt") if a783 else None,
            in_783_descending=root in dn_783, in_630_descending=root in dn_630))
    ctx["dn_info"] = dn_info
    ctx["dn_by_root"] = {d["root_id"]: d for d in dn_info}

    # --- direct ORN -> DN connectivity (descriptive, one parquet pass) -----
    dn_idx = [id2i[r] for r in dn_roots]
    pin = pq.read_table(
        model_dir / ec.CONNECTIVITY_FILE,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity",
                 "Excitatory"],
        filters=[("Postsynaptic_Index", "in", dn_idx)]).to_pandas()
    pin["root_id"] = ids[pin["Presynaptic_Index"].to_numpy()]
    pin["net"] = pin["Excitatory"] * pin["Connectivity"]
    orn_set, group_of = set(orn_roots), {}
    for g in groups:
        sub = pin[pin["root_id"].isin(g["roots"])]
        g["direct_synapses_to_dn_union"] = int(sub["Connectivity"].sum())
        g["direct_net_to_dn_union"] = int(sub["net"].sum())
        g["n_dn_targets"] = int(sub["Postsynaptic_Index"].nunique())
        for r in g["roots"]:
            group_of[r] = g["cell_type"]
    orn_pin = pin[pin["root_id"].isin(orn_set)]
    per_canon_orn = {}
    for c in canonical:
        if not c["is_dn"]:
            continue
        sub = orn_pin[orn_pin["Postsynaptic_Index"] == id2i[c["root_id"]]]
        per_canon_orn[c["name"]] = dict(
            synapses=int(sub["Connectivity"].sum()),
            net_signed=int(sub["net"].sum()),
            orn_neurons=int(sub["root_id"].nunique()))
    per_dn_orn = {}
    if len(orn_pin):
        grouped = (orn_pin.groupby("Postsynaptic_Index")
                   .agg(synapses=("Connectivity", "sum"),
                        net_signed=("net", "sum"),
                        orn_neurons=("root_id", "nunique")))
        for post_idx, row in grouped.iterrows():
            per_dn_orn[str(int(ids[int(post_idx)]))] = dict(
                synapses=int(row["synapses"]),
                net_signed=int(row["net_signed"]),
                orn_neurons=int(row["orn_neurons"]))
    ctx["orn_to_dn"] = dict(
        n_synapses=int(orn_pin["Connectivity"].sum()),
        net_signed=int(orn_pin["net"].sum()),
        n_orn_neurons_with_dn_edge=int(orn_pin["root_id"].nunique()),
        n_dn_with_orn_input=int(orn_pin["Postsynaptic_Index"].nunique()),
        per_dn=per_dn_orn,
        per_canonical_dn=per_canon_orn,
        note="direct ORN->DN synapses in the 630 connectome; ORNs mainly "
             "project to the antennal lobe, so most olfactory routes to a "
             "DN are polysynaptic")

    # --- nested shams: group sham is a subset of the all-ORN sham ----------
    excluded = {id2i[r] for r in dn_roots} | {id2i[r] for r in ctx["mn9_roots"]} \
        | {id2i[r] for r in orn_roots} | {id2i[int(r)] for r in ec.SUGAR_GRNS}
    pool = np.array([i for i in range(ids.size) if i not in excluded],
                    dtype=np.int64)
    max_group_n = max(g["n_neurons"] for g in groups)
    if pool.size < max(len(orn_roots), max_group_n):
        raise SystemExit("not enough neurons left for the random shams; stop.")
    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    ctx["shams"] = {
        "sham_orn_all": dict(indices=pool[:len(orn_roots)],
                             note=f"{len(orn_roots)} random neurons (size of "
                                  "the all-ORN population), excluding every "
                                  "DN, MN9, ORN and sugar GRN"),
        "sham_group": dict(indices=pool[:max_group_n],
                           note=f"{max_group_n} random neurons (size of the "
                                "largest glomerular group; nested subset of "
                                "sham_orn_all), same exclusions"),
    }
    ctx["max_group_n"] = max_group_n
    return ctx


# ---------------------------------------------------------------------------
# drive sets and conditions
# ---------------------------------------------------------------------------
def to_index(ctx: dict, roots) -> np.ndarray:
    return np.array(sorted({ctx["id2i"][int(r)] for r in roots}), dtype=np.int64)


def build_drive_sets(ctx: dict) -> dict:
    sets: dict[str, dict] = {}

    def add(name, label, category, roots, note, cell_types=None):
        roots = sorted({int(r) for r in roots if int(r) in ctx["id2i"]})
        if not roots:
            raise SystemExit(f"drive set {name!r} is empty after the 630 filter; stop.")
        sets[name] = dict(id=name, label=label, category=category, roots=roots,
                          note=note,
                          cell_types=sorted(cell_types) if cell_types else None)

    add("orn_all", f"all ORNs ({len(ctx['orn_roots'])}) 100 Hz",
        "olfactory_mass", ctx["orn_roots"],
        "every ORN cell_type neuron in the 630 model (supp1.tsv); mass "
        "olfactory drive, no single glomerulus",
        cell_types=sorted(ctx["orn_type_counts"]))
    for g in ctx["orn_groups"]:
        add(g["set_id"], f"{g['cell_type']} ORNs ({g['n_neurons']}) 100 Hz",
            "olfactory_glomerulus", g["roots"],
            f"single glomerulus / ORN cell type {g['cell_type']}; one of the "
            f"{N_GROUPS} largest ORN cell types (selected by size only, "
            "before any simulation)", cell_types=[g["cell_type"]])
    add("sugar_grn", "sugar GRNs (21) 100 Hz", "positive_control",
        list(ec.SUGAR_GRNS),
        "positive control / calibration: MN9 must fire, DNs are read too")
    add("sham_orn_all", ctx["shams"]["sham_orn_all"]["note"], "sham",
        [int(ctx["ids"][i]) for i in ctx["shams"]["sham_orn_all"]["indices"]],
        ctx["shams"]["sham_orn_all"]["note"])
    add("sham_group", ctx["shams"]["sham_group"]["note"], "sham",
        [int(ctx["ids"][i]) for i in ctx["shams"]["sham_group"]["indices"]],
        ctx["shams"]["sham_group"]["note"])
    return sets


def build_conditions(ctx: dict, sets: dict) -> list[dict]:
    conds: list[dict] = []

    def add(cid, kind, category, set_id, indices, hz, note, target_roots=None,
            label=None):
        conds.append(dict(id=cid, kind=kind, category=category, set_id=set_id,
                          label=label or (sets[set_id]["label"]
                                          if set_id in sets else cid),
                          indices=np.asarray(indices, dtype=np.int64),
                          hz=float(hz), note=note,
                          target_roots=list(target_roots or [])))

    add("rest", "control", "control", None, [], 0.0,
        "no stimulation; the network starts at rest (exact zero floor)")
    add("sugar_100", "control", "positive_control", "sugar_grn",
        to_index(ctx, sets["sugar_grn"]["roots"]), 100.0,
        sets["sugar_grn"]["note"])
    add("orn_all_100", "drive", "olfactory_mass", "orn_all",
        to_index(ctx, sets["orn_all"]["roots"]), 100.0, sets["orn_all"]["note"])
    for g in ctx["orn_groups"]:
        s = sets[g["set_id"]]
        add(f"{g['set_id']}_100", "drive", "olfactory_glomerulus", g["set_id"],
            to_index(ctx, s["roots"]), 100.0, s["note"])
    add("sham_orn_all_100", "sham", "sham", "sham_orn_all",
        ctx["shams"]["sham_orn_all"]["indices"], 100.0,
        ctx["shams"]["sham_orn_all"]["note"])
    add("sham_group_100", "sham", "sham", "sham_group",
        ctx["shams"]["sham_group"]["indices"], 100.0,
        ctx["shams"]["sham_group"]["note"])
    by_name = {c["name"]: c for c in ctx["canonical"]}
    for spec in DIRECT_GROUPS:
        present = [n for n in spec["names"] if n in by_name]
        roots = [by_name[n]["root_id"] for n in present]
        if not roots:
            raise SystemExit(f"direct group {spec['id']} has no targets in 630; stop.")
        add(spec["id"], "direct", "readout_check", None,
            to_index(ctx, roots), 100.0,
            "readout check: the DN(s) themselves receive the Poisson drive",
            target_roots=roots,
            label=f"{' + '.join(present)} driven directly 100 Hz")
    return conds


def direct_condition(ctx: dict, root_id: int, hz: float) -> dict:
    info = ctx["dn_by_root"].get(int(root_id))
    short = slug(info["name"]) if info else f"dn_{root_id}"
    short = short[:40].strip("_") or f"dn_{root_id}"
    return dict(id=f"direct_{short}_{int(hz)}", kind="direct",
                category="direct_responder", set_id=None,
                label=f"{info['name'] if info else root_id} driven directly "
                      f"at {hz:.0f} Hz",
                indices=to_index(ctx, [root_id]), hz=float(hz),
                note="responder follow-up: this DN alone receives the "
                     "Poisson drive (100 Hz; 150 Hz only if 100 Hz silent)",
                target_roots=[int(root_id)])


# ---------------------------------------------------------------------------
# running / reporting helpers
# ---------------------------------------------------------------------------
def spike_row(name, root_id, family, times, driven, extra=None) -> dict:
    count = int(times.size)
    row = dict(name=name, root_id=int(root_id), family=family,
               driven_directly=bool(driven), spikes=count,
               rate_hz=round(count / DURATION_S, 2),
               first_spike_s=float(times[0]) if count else None,
               latency_ms=round(float(times[0]) * 1000.0, 1) if count else None,
               last_spike_s=float(times[-1]) if count else None,
               response=count >= MIN_SPIKES)
    if extra:
        row.update(extra)
    return row


def condition_entry(ctx: dict, cond: dict, result: dict, wall_s: float) -> dict:
    counts = result["spike_counts"]
    times_by_idx = result["readout_times"]
    drive_set = set(int(x) for x in cond["indices"])
    canon_rows = []
    for c in ctx["canonical"]:
        idx = ctx["id2i"][c["root_id"]]
        canon_rows.append(spike_row(
            c["name"], c["root_id"], c["family"], times_by_idx[idx],
            idx in drive_set,
            dict(subfamily=c["subfamily"], is_dn=c["is_dn"],
                 primary=c["primary"])))
    dn_hits = []
    for d in ctx["dn_info"]:
        if counts[d["idx"]] <= 0:
            continue
        dn_hits.append(spike_row(
            d["name"], d["root_id"], d["family"], times_by_idx[d["idx"]],
            d["idx"] in drive_set,
            dict(cell_type_783=d["cell_type_783"],
                 cell_type_630=d["cell_type_630"], side=d["side"],
                 canonical_name=d["canonical_name"],
                 primary=d["primary"])))
    dn_hits.sort(key=lambda r: (-r["spikes"],
                                r["latency_ms"] if r["latency_ms"] is not None
                                else float("inf"), r["root_id"]))
    driven = cond["indices"]
    return dict(
        id=cond["id"], kind=cond["kind"], category=cond["category"],
        set_id=cond["set_id"], label=cond["label"], note=cond["note"],
        drive=dict(n_neurons=int(driven.size), rate_hz=float(cond["hz"]),
                   target_roots=cond["target_roots"],
                   root_ids=([int(ctx["ids"][i]) for i in driven]
                             if 0 < driven.size <= 200 else None),
                   measured_mean_rate_hz=(
                       round(float(counts[driven].mean() / DURATION_S), 2)
                       if driven.size else 0.0)),
        canonical_readouts=canon_rows,
        dn_hits=dn_hits,
        dn_summary=dict(
            n_dn_with_spikes=int(sum(1 for d in ctx["dn_info"]
                                     if counts[d["idx"]] > 0)),
            n_dn_response=int(sum(1 for d in ctx["dn_info"]
                                  if counts[d["idx"]] >= MIN_SPIKES)),
            max_dn_spikes=int(max((counts[d["idx"]] for d in ctx["dn_info"]),
                                  default=0))),
        network=dict(
            active_neurons=int((counts > 0).sum()),
            total_spikes=int(counts.sum()),
            peak_spikes_per_step=int(result["peak_per_step"]),
            driven_poisson_events=int(result["driven_spikes"]),
            top_active_types=sdt.top_active_types(ctx, counts)),
        wall_s=round(wall_s, 1))


# ---------------------------------------------------------------------------
# summary and verdict (pure function of the stored document)
# ---------------------------------------------------------------------------
def cond_lookup(doc: dict) -> dict:
    """condition id -> {root_id: row} over canonical rows + DN hits."""
    out = {}
    for c in doc["conditions"]:
        rows = {}
        for r in c.get("canonical_readouts", []):
            rows[int(r["root_id"])] = r
        for r in c.get("dn_hits", []):
            rows[int(r["root_id"])] = r
        out[c["id"]] = rows
    return out


def summarise(doc: dict) -> dict:
    by_id = {c["id"]: c for c in doc["conditions"]}
    lookup = cond_lookup(doc)
    dn_meta = {int(d["root_id"]): d for d in doc["presence"]["dns"]}
    canon = {int(r["root_id"]): r for r in doc["readouts"]}
    group_ids = [c["id"] for c in doc["conditions"]
                 if c["category"] == "olfactory_glomerulus"]
    olfactory_ids = [c["id"] for c in doc["conditions"]
                     if c["category"] in ("olfactory_mass",
                                          "olfactory_glomerulus")]

    def spikes(cid: str, root: int) -> int:
        row = lookup.get(cid, {}).get(int(root))
        return int(row["spikes"]) if row else 0

    def latency(cid: str, root: int):
        row = lookup.get(cid, {}).get(int(root))
        return row.get("latency_ms") if row else None

    def beats(value: int, ref: int, ref_condition: str | None = None) -> bool:
        # A missing sham condition (partial run) never counts as beaten.
        if ref_condition is not None and ref_condition not in by_id:
            return False
        return bool(value >= MIN_SPIKES and value > SPECIFIC_MARGIN * ref)

    core_ids = ["rest", "sugar_100", "orn_all_100", "sham_orn_all_100",
                "sham_group_100"] + [s["id"] for s in DIRECT_GROUPS]
    complete = (not doc.get("partial_run")
                and all(cid in by_id for cid in core_ids)
                and len(group_ids) == N_GROUPS)

    # Direct-drive validation per DN (grouped checks + responder directs).
    direct_by_root: dict[int, dict] = {}
    for c in doc["conditions"]:
        if c["kind"] != "direct":
            continue
        for root in c["drive"].get("target_roots") or []:
            row = lookup.get(c["id"], {}).get(int(root), {})
            cur = direct_by_root.get(int(root))
            entry = dict(condition=c["id"], hz=c["drive"]["rate_hz"],
                         spikes=int(row.get("spikes", 0)),
                         latency_ms=row.get("latency_ms"))
            if cur is None or entry["spikes"] > cur["spikes"]:
                direct_by_root[int(root)] = entry
    direct_groups = {}
    for s in DIRECT_GROUPS:
        if s["id"] in by_id:
            targets = [canon[[r for r in doc["readouts"]
                               if r["name"] == n][0]["root_id"]]["root_id"]
                       for n in s["names"]
                       if any(r["name"] == n for r in doc["readouts"])]
            direct_groups[s["id"]] = dict(
                spikes={str(r): spikes(s["id"], int(r)) for r in targets},
                any_response=any(spikes(s["id"], int(r)) >= MIN_SPIKES
                                 for r in targets))
    readout_ok = bool(direct_groups) and all(
        g["any_response"] for g in direct_groups.values()) \
        if len(direct_groups) == len(DIRECT_GROUPS) else None

    # DNs that reach >= 3 spikes under any olfactory condition.
    responders = sorted({int(r) for cid in olfactory_ids
                         for r, row in lookup.get(cid, {}).items()
                         if int(row.get("spikes", 0)) >= MIN_SPIKES
                         and int(r) in dn_meta})
    primary_roots = {root for root, c in canon.items() if c.get("primary")}

    def cross_primary_families(cid: str, root: int) -> list[str]:
        fam = dn_meta[root]["family"]
        out = sorted({canon[r]["family"] for r in primary_roots
                      if r != root and spikes(cid, r) >= MIN_SPIKES
                      and canon[r]["family"] != fam})
        return out

    dn_table, clean_hits = [], []
    for root in responders:
        meta = dn_meta[root]
        group_spikes = {cid: spikes(cid, root) for cid in group_ids}
        ranked = sorted(group_spikes.items(), key=lambda kv: (-kv[1], kv[0]))
        best_group, best_n = ranked[0] if ranked else (None, 0)
        second_n = ranked[1][1] if len(ranked) > 1 else 0
        group_specific = bool(best_group and best_n >= MIN_SPIKES
                              and (second_n < MIN_SPIKES
                                   or best_n >= 2 * second_n))
        sham_all = spikes("sham_orn_all_100", root)
        sham_grp = spikes("sham_group_100", root)
        direct = direct_by_root.get(root)
        row = dict(
            root_id=root, name=meta["name"], family=meta["family"],
            subfamily=meta.get("subfamily"),
            cell_type_783=meta.get("cell_type_783"),
            cell_type_630=meta.get("cell_type_630"), side=meta.get("side"),
            orn_direct_synapses=(doc["presence"]["orn_to_dn"]
                                 .get("per_dn", {}).get(str(root), {})
                                 .get("synapses", 0)),
            orn_all=dict(spikes=spikes("orn_all_100", root),
                         rate_hz=round(spikes("orn_all_100", root) / DURATION_S, 2),
                         latency_ms=latency("orn_all_100", root),
                         beats_sham_orn_all=beats(
                             spikes("orn_all_100", root), sham_all,
                             "sham_orn_all_100")),
            best_group=(dict(condition=best_group, spikes=best_n,
                             latency_ms=latency(best_group, root))
                        if best_group else None),
            second_group_spikes=second_n, group_specific=group_specific,
            sham_orn_all_spikes=sham_all, sham_group_spikes=sham_grp,
            rest_spikes=spikes("rest", root), sugar_100_spikes=spikes("sugar_100", root),
            direct=direct,
            direct_ok=bool(direct and direct["spikes"] >= MIN_SPIKES),
            cross_primary_families_best_group=(
                cross_primary_families(best_group, root) if best_group else []),
            cross_primary_families_orn_all=(
                cross_primary_families("orn_all_100", root)
                if "orn_all_100" in by_id else []))
        dn_table.append(row)
        # Clean hits: per (condition) at this DN, sham-beating and >= 3.
        for cid in olfactory_ids:
            n = spikes(cid, root)
            ref = sham_all if cid == "orn_all_100" else sham_grp
            ref_cid = "sham_orn_all_100" if cid == "orn_all_100" else "sham_group_100"
            if not beats(n, ref, ref_cid):
                continue
            hit = dict(root_id=root, name=meta["name"], family=meta["family"],
                       condition=cid, category=by_id[cid]["category"],
                       n_neurons=by_id[cid]["drive"]["n_neurons"],
                       spikes=n, rate_hz=round(n / DURATION_S, 2),
                       latency_ms=latency(cid, root),
                       sham_spikes=ref, sham_condition=(
                           "sham_orn_all_100" if cid == "orn_all_100"
                           else "sham_group_100"),
                       direct_ok=row["direct_ok"],
                       cross_primary_families=cross_primary_families(cid, root),
                       group_specific=group_specific if cid != "orn_all_100" else None)
            clean_hits.append(hit)
    dn_table.sort(key=lambda r: (-max(r["orn_all"]["spikes"],
                                      (r["best_group"] or {}).get("spikes", 0)),
                                 r["root_id"]))
    clean_hits.sort(key=lambda h: (h["n_neurons"], -h["spikes"], h["root_id"]))

    def is_clean_steering_group(h) -> bool:
        return (h["family"] == "steering" and h["category"] == "olfactory_glomerulus"
                and h["direct_ok"] and h["group_specific"]
                and not h["cross_primary_families"])

    def is_clean_steering_mass(h) -> bool:
        return (h["family"] == "steering" and h["category"] == "olfactory_mass"
                and h["direct_ok"] and not h["cross_primary_families"])

    go_hits = [h for h in clean_hits if is_clean_steering_group(h)]
    mass_hits = [h for h in clean_hits if is_clean_steering_mass(h)]
    steering_hits = [h for h in clean_hits if h["family"] == "steering"]
    minimal_all = clean_hits[0] if clean_hits else None
    minimal_steering = (steering_hits[0] if steering_hits else None)
    minimal_go = go_hits[0] if go_hits else None

    def fmt_hits(hits, k=3) -> str:
        seen, parts = set(), []
        for h in hits:
            if h["root_id"] in seen:
                continue
            seen.add(h["root_id"])
            parts.append(f"{h['name']} {h['spikes']} spk/{h['rate_hz']:.0f} Hz "
                         f"lat {h['latency_ms']} ms ({h['condition']}, "
                         f"n={h['n_neurons']})")
            if len(parts) >= k:
                break
        return "; ".join(parts) or "none"

    if not complete:
        code, reason = "PARTIAL-RUN", (
            "Partial run (--only or missing core conditions); this file does "
            "not support a GO / PARTIAL / NO-GO verdict. Rerun without --only.")
    elif readout_ok is False and not clean_hits:
        code, reason = "NO-GO", (
            "Direct-drive readout validation failed and no DN responded "
            "specifically; no olfactory result is interpretable.")
    elif go_hits:
        code, reason = "GO", (
            f"A single glomerulus drives a steering DN cleanly: "
            f"{fmt_hits(go_hits)}. Minimal working population: "
            f"{minimal_go['condition']} (n={minimal_go['n_neurons']}). "
            "This shows olfactory access to steering circuitry; it does not "
            "by itself assign approach versus avoidance valence.")
    elif mass_hits:
        code, reason = "PARTIAL", (
            f"The all-ORN mass drive reaches a steering DN specifically "
            f"({fmt_hits(mass_hits)} vs the size-matched sham), but no "
            "single glomerulus reproduces it cleanly, so the response is "
            "not odour-specific in this test.")
    elif clean_hits:
        code, reason = "PARTIAL", (
            f"Olfactory drive reaches DNs specifically ({fmt_hits(clean_hits)}), "
            "but no steering-family DN meets the clean single-glomerulus "
            "criterion (family, sham, group-specificity, cross-family or "
            "direct-drive caveat). See dn_table.")
    elif responders:
        code, reason = "PARTIAL", (
            f"{len(responders)} DN(s) reach >= {MIN_SPIKES} spikes under "
            "olfactory drive, but none beats its size-matched sham by "
            f"> {SPECIFIC_MARGIN:.2f}x: the response is mass-activation "
            "reachability, not an olfactory command. Top responder: "
            f"{dn_table[0]['name']} "
            f"({max(dn_table[0]['orn_all']['spikes'], (dn_table[0]['best_group'] or {}).get('spikes', 0))} spk).")
    else:
        code, reason = "NO-GO", (
            "No DN reached >= 3 spikes under the all-ORN drive or any of "
            "the 10 glomerular groups, while the network was massively "
            "activated and the direct-drive readouts fire. ORNs do not "
            "engage descending neurons within 1 s in this model.")

    # Network-level reachability context (mass activation is not a command).
    def active(cid):
        c = by_id.get(cid)
        return None if c is None else c["network"]["active_neurons"]

    return dict(
        complete_run=complete, readout_validation=dict(
            direct_groups=direct_groups, readout_ok=readout_ok),
        n_dn_total=len(dn_meta), n_responders=len(responders),
        dn_table=dn_table, clean_hits=clean_hits,
        clean_steering_group_hits=go_hits,
        clean_steering_mass_hits=mass_hits,
        minimal_population=dict(
            any_family=minimal_all, steering=minimal_steering, go=minimal_go,
            criterion="smallest driven population (n_neurons, then most "
                      "spikes) among sham-beating >=3-spike olfactory hits"),
        network_context=dict(
            rest_active=active("rest"), orn_all_active=active("orn_all_100"),
            sham_orn_all_active=active("sham_orn_all_100"),
            sugar_100_active=active("sugar_100")),
        approach_avoidance_mapping=(
            "No DN in this readout carries a validated attractive "
            "(approach) versus aversive (avoidance) valence in the official "
            "annotations. A steering-family hit proves olfactory access to "
            "steering circuitry; which way the fly should turn aims remains "
            "an authored sign convention, not a neural result."),
        verdict=dict(code=code, reason=reason, criteria=dict(
            response_min_spikes=MIN_SPIKES, specific_margin=SPECIFIC_MARGIN,
            go="single glomerulus drives a steering DN vs size-matched "
               "sham, group-specific, no other primary family firing, "
               "direct drive fires",
            partial="specific response only as all-ORN mass drive, only "
                    "in a non-steering/other family, or a steering hit "
                    "that is not clean",
            no_go="no specific DN response despite mass network "
                  "activation and valid direct readouts",
            sham_rule="orn_all vs sham_orn_all (same neuron count); each "
                      "glomerulus vs sham_group (largest-group size, "
                      "nested subset of the all-ORN sham); sham pools "
                      "exclude all DNs, MN9, ORNs and sugar GRNs")),
    )


def print_table(doc: dict) -> None:
    print(f"\n{'condition':28s} {'n':>5s} {'Hz':>4s} {'active':>7s} "
          f"{'DN>0':>5s} {'DN>=3':>6s}  top DN hit")
    print("-" * 104)
    for c in doc["conditions"]:
        hits = [h for h in c.get("dn_hits", []) if h["spikes"] >= MIN_SPIKES]
        top = (f"{hits[0]['name']} {hits[0]['spikes']} spk "
               f"lat {hits[0]['latency_ms']} ms" if hits else "-")
        print(f"{c['id'][:28]:28s} {c['drive']['n_neurons']:5d} "
              f"{c['drive']['rate_hz']:4.0f} {c['network']['active_neurons']:7d} "
              f"{c['dn_summary']['n_dn_with_spikes']:5d} "
              f"{c['dn_summary']['n_dn_response']:6d}  {top}")
    s = doc["summary"]
    print(f"\nDN responders (>=3 spikes under olfactory drive): "
          f"{s['n_responders']} of {s['n_dn_total']}")
    print(f"{'DN':24s} {'family':9s} {'ORNall':>7s} {'lat':>7s} "
          f"{'best group':>18s} {'grpSpk':>7s} {'lat':>7s} {'shamAll':>8s} "
          f"{'shamGrp':>8s} {'direct':>7s}  grp-spec")
    print("-" * 124)
    for r in s["dn_table"]:
        bg = r["best_group"] or {}
        print(f"{r['name'][:24]:24s} {r['family'][:9]:9s} "
              f"{r['orn_all']['spikes']:7d} "
              f"{str(r['orn_all']['latency_ms']):>7s} "
              f"{str(bg.get('condition'))[:18]:>18s} "
              f"{bg.get('spikes', 0):7d} {str(bg.get('latency_ms')):>7s} "
              f"{r['sham_orn_all_spikes']:8d} {r['sham_group_spikes']:8d} "
              f"{(r['direct'] or {}).get('spikes', '-'):>7}  "
              f"{'yes' if r['group_specific'] else 'no'}")
    print("\nclean hits (beat size-matched sham): "
          f"{len(s['clean_hits'])}")
    for h in s["clean_hits"][:15]:
        print(f"  {h['name']:24s} {h['family']:9s} {h['condition']:22s} "
              f"n={h['n_neurons']:4d} {h['spikes']:4d} spk lat {h['latency_ms']} ms "
              f"sham={h['sham_spikes']} direct_ok={h['direct_ok']} "
              f"cross={h['cross_primary_families']}")
    print(f"\nminimal population: {s['minimal_population']}")
    v = doc["verdict"]
    print(f"\nverdict: {v['code']} - {v['reason']}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run_conditions(ctx, pre, post, weight, conditions, entries) -> None:
    readout_idx = [d["idx"] for d in ctx["dn_info"]] \
        + [ctx["id2i"][r] for r in ctx["mn9_roots"]
           if ctx["id2i"][r] not in {d["idx"] for d in ctx["dn_info"]}]
    for cond in conditions:
        t0 = time.time()
        print(f"[{cond['id']}] n={cond['indices'].size} @ {cond['hz']:.0f} Hz ...",
              end=" ", flush=True)
        result = sdt.simulate(
            pre, post, weight, ctx["ids"].size, cond["indices"], cond["hz"],
            readout_idx, duration_s=DURATION_S, dt_ms=DT_MS, seed=SEED)
        entry = condition_entry(ctx, cond, result, time.time() - t0)
        entries.append(entry)
        hits = [h for h in entry["dn_hits"] if h["spikes"] >= MIN_SPIKES]
        top = (f"{hits[0]['name']} {hits[0]['spikes']} spk" if hits
               else "no DN >=3")
        print(f"{time.time() - t0:.0f}s  {top}  "
              f"({entry['network']['active_neurons']} active, "
              f"{entry['dn_summary']['n_dn_response']} DN>=3)", flush=True)


def responder_direct_conditions(ctx: dict, entries: list[dict]) -> list[dict]:
    """Phase 2: individual direct drives for the top responding DNs.

    Selection (fixed rule, cap DIRECT_CAP total): the top half by best
    all-ORN-mass response plus the top half by best single-glomerulus
    response, excluding DNs already covered by a grouped direct check.
    Ranking by the mass drive alone would fill the cap with the strongest
    mass-activated DNs and never reach a group-specific responder.
    """
    covered = set()
    for c in entries:
        if c["kind"] == "direct":
            covered.update(int(r) for r in c["drive"]["target_roots"])
    best_mass: dict[int, int] = {}
    best_group: dict[int, int] = {}
    for c in entries:
        if c["category"] == "olfactory_mass":
            target = best_mass
        elif c["category"] == "olfactory_glomerulus":
            target = best_group
        else:
            continue
        for h in c["dn_hits"]:
            if h["spikes"] >= MIN_SPIKES and int(h["root_id"]) in ctx["dn_by_root"]:
                root = int(h["root_id"])
                target[root] = max(target.get(root, 0), int(h["spikes"]))
    half = DIRECT_CAP // 2
    selected: list[int] = []
    for ranking in (best_mass, best_group):
        ranked = sorted(ranking.items(), key=lambda kv: (-kv[1], kv[0]))
        for root, _ in ranked:
            if root in covered or root in selected:
                continue
            selected.append(root)
            if sum(1 for r in selected
                   if r in ranking) >= half and ranking is best_mass:
                break
        # second ranking fills the remaining slots up to the cap
    selected = selected[:DIRECT_CAP]
    return [direct_condition(ctx, r, 100.0) for r in selected]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--annotations-630", default=str(DEFAULT_ANNOTATIONS_630))
    parser.add_argument("--out", default=None)
    parser.add_argument("--only", default=None,
                        help="comma-separated id/category prefixes; run only "
                             "matching phase-1 conditions (partial run, no "
                             "phase-2 responder directs)")
    parser.add_argument("--list", action="store_true",
                        help="list phase-1 conditions and exit")
    parser.add_argument("--from-json", default=None,
                        help="recompute summary and verdict from an existing "
                             "result file without simulating")
    args = parser.parse_args(argv)

    if args.from_json:
        src = Path(args.from_json)
        doc = json.loads(src.read_text(encoding="utf-8"))
        doc["summary"] = summarise(doc)
        doc["verdict"] = doc["summary"]["verdict"]
        doc["summary_recomputed_utc"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        out = Path(args.out) if args.out else src
        out.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print_table(doc)
        print(f"\nRecomputed {out}")
        return 0

    t_start = time.time()
    ctx = resolve(args)
    print(f"neurons: {ctx['ids'].size:,}   DNs (630 union): "
          f"{len(ctx['dn_roots'])} (783-only subset "
          f"{ctx['n_dn_783']}, 630-era {ctx['n_dn_630']})   "
          f"ORNs: {len(ctx['orn_roots'])} in {len(ctx['orn_type_counts'])} cell types")
    print(f"ORN->DN direct synapses: {ctx['orn_to_dn']['n_synapses']} "
          f"from {ctx['orn_to_dn']['n_orn_neurons_with_dn_edge']} ORNs onto "
          f"{ctx['orn_to_dn']['n_dn_with_orn_input']} DNs")
    for g in ctx["orn_groups"]:
        print(f"  group {g['set_id']:14s} {g['cell_type']:10s} "
              f"n={g['n_neurons']:3d}  ORN->DN synapses "
              f"{g['direct_synapses_to_dn_union']} onto {g['n_dn_targets']} DNs")

    sets = build_drive_sets(ctx)
    conditions = build_conditions(ctx, sets)
    tokens = ([p.strip() for p in args.only.split(",") if p.strip()]
              if args.only else None)
    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not tokens
        else DEFAULT_OUT.with_name(
            f"dn_olfaction_stimulation_{slug('_'.join(tokens))}.json"))

    if args.list:
        for c in conditions:
            print(f"{c['id']:24s} {c['kind']:7s} {c['category']:22s} "
                  f"n={c['indices'].size:5d} {c['hz']:5.0f} Hz  {c['label']}")
        print(f"\nphase 2 (not listed): individual direct drives at 100 Hz "
              f"(150 Hz follow-up if silent) for the top {DIRECT_CAP} DNs "
              "responding to olfactory drive")
        print(f"would write {out_path}")
        return 0

    if tokens:
        conditions = [c for c in conditions
                      if any(c["id"].startswith(t) or c["category"].startswith(t)
                             for t in tokens)]
        if not conditions:
            print(f"no condition matches --only {args.only}", file=sys.stderr)
            return 2
        print(f"--only {args.only}: {len(conditions)} conditions")

    t0 = time.time()
    pre, post, exc, con = ec.load_edges(ctx["model_dir"])
    weight = (con * exc).astype(np.float32) * np.float32(ec.W_SYN_MV)
    print(f"synapses: {pre.size:,}   load {time.time() - t0:.1f}s")

    entries: list[dict] = []
    run_conditions(ctx, pre, post, weight, conditions, entries)

    phase2_note = "skipped (--only partial run)"
    if not tokens:
        phase2 = responder_direct_conditions(ctx, entries)
        phase2_note = (f"{len(phase2)} individual responder direct drives "
                       f"at 100 Hz (cap {DIRECT_CAP})"
                       if phase2 else
                       "none: no DN reached >=3 spikes under olfactory drive, "
                       "or every responder already covered by a grouped "
                       "direct check")
        if phase2:
            print(f"\nphase 2: {len(phase2)} responder direct drives")
            run_conditions(ctx, pre, post, weight, phase2, entries)
            # 150 Hz follow-up for responders silent at 100 Hz.
            follow = []
            for c in entries:
                if c["category"] == "direct_responder" and c["drive"]["rate_hz"] == 100.0:
                    root = c["drive"]["target_roots"][0]
                    row = next((h for h in c["dn_hits"] if h["root_id"] == root), None)
                    spk = row["spikes"] if row else 0
                    # canonical_readouts also carry the row if silent
                    if spk < MIN_SPIKES:
                        spk = next((r["spikes"] for r in c["canonical_readouts"]
                                    if r["root_id"] == root), spk)
                    if spk < MIN_SPIKES:
                        follow.append(direct_condition(ctx, root, 150.0))
            if follow:
                print(f"phase 2 follow-up: {len(follow)} drives at 150 Hz")
                run_conditions(ctx, pre, post, weight, follow, entries)

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(tokens),
        "only": args.only,
        "question": ("Does stimulating the ORN population (all 2,221 ORNs, "
                     "then single glomeruli) drive any of the 630 model's "
                     "descending neurons, specifically enough to support an "
                     "approach/avoidance action?"),
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(ctx["model_dir"]),
            "connectivity": ec.CONNECTIVITY_FILE,
            "annotations_783": str(Path(args.annotations)),
            "annotations_630": str(Path(args.annotations_630)),
            "engine": "stimulate_dn_test.simulate() (reused unchanged): "
                      "full 127,400-neuron network, Poisson drive into v "
                      "with weight w_syn*250, dt 0.1 ms",
            "note": "1 trial x 1 s per condition. Readouts: every DN of "
                    "the 630 union plus MN9_R/MN9_L (motor controls).",
        },
        "parameters": {
            "duration_s": DURATION_S, "dt_ms": DT_MS, "seed": SEED,
            "v_rest_mv": ec.V_REST_MV, "v_threshold_mv": ec.V_THRESH_MV,
            "tau_membrane_ms": ec.T_MEMBRANE_MS, "tau_synapse_ms": ec.TAU_MS,
            "t_refractory_ms": ec.T_REFRACTORY_MS,
            "synaptic_delay_ms": ec.T_DELAY_MS,
            "w_syn_mv": ec.W_SYN_MV,
            "poisson_weight_mv": ec.W_SYN_MV * ec.F_POI,
            "response_min_spikes": MIN_SPIKES,
            "specific_margin": SPECIFIC_MARGIN,
            "n_glomerular_groups": N_GROUPS,
            "direct_cap": DIRECT_CAP,
            "phase2": phase2_note,
        },
        "presence": {
            "dn_definition": ("union of super_class == descending in "
                              "supp1_v110.tsv (630-era) and supp1.tsv (783), "
                              "intersected with the 630 ids"),
            "n_dn_630_union": len(ctx["dn_roots"]),
            "n_dn_630era_descending": ctx["n_dn_630"],
            "n_dn_783_descending_in_630": ctx["n_dn_783"],
            "n_canonical_targets_absent_from_630": sum(
                1 for t in adr.TARGETS if int(t["root_id"]) not in ctx["id2i"]),
            "dns": [dict(root_id=d["root_id"], idx=d["idx"], name=d["name"],
                         canonical_name=d["canonical_name"],
                         family=d["family"], subfamily=d["subfamily"],
                         primary=d["primary"],
                         cell_type_783=d["cell_type_783"],
                         hemibrain_type_783=d["hemibrain_type_783"],
                         cell_type_630=d["cell_type_630"], side=d["side"],
                         top_nt=d["top_nt"],
                         in_783_descending=d["in_783_descending"],
                         in_630_descending=d["in_630_descending"])
                  for d in ctx["dn_info"]],
            "orn": {
                "n_all": len(ctx["orn_roots"]),
                "expected_n": EXPECTED_ORN_N,
                "n_cell_types": len(ctx["orn_type_counts"]),
                "cell_types_by_count": dict(sorted(
                    ctx["orn_type_counts"].items(),
                    key=lambda kv: (-kv[1], kv[0]))),
                "groups_selected": [
                    dict(set_id=g["set_id"], cell_type=g["cell_type"],
                         n_neurons=g["n_neurons"],
                         direct_synapses_to_dn_union=
                         g["direct_synapses_to_dn_union"],
                         direct_net_to_dn_union=g["direct_net_to_dn_union"],
                         n_dn_targets=g["n_dn_targets"])
                    for g in ctx["orn_groups"]],
                "selection_rule": (f"the {N_GROUPS} largest ORN cell types "
                                   "by neuron count in 630 (ties by name), "
                                   "fixed before any simulation"),
            },
            "orn_to_dn": ctx["orn_to_dn"],
        },
        "readouts": [dict(name=c["name"], root_id=c["root_id"],
                          family=c["family"], subfamily=c["subfamily"],
                          is_dn=c["is_dn"], primary=c["primary"],
                          annotation=c["annotation"])
                     for c in ctx["canonical"]],
        "drive_sets": {
            name: dict(label=s["label"], category=s["category"],
                       cell_types=s["cell_types"], n_neurons=len(s["roots"]),
                       note=s["note"],
                       root_ids=s["roots"] if len(s["roots"]) <= 200 else None)
            for name, s in sets.items()
        },
        "conditions": entries,
        "limitations": [
            "Single trial per condition: the Poisson drive is fixed by the "
            "seed, so there is no trial-to-trial error bar. A DN at "
            "2 spikes vs 3 spikes is not a reliable boundary.",
            "Driving a whole ORN population at a fixed 100 Hz is not an "
            "odour. There is no receptor tuning, concentration, adaptation "
            "or sniffing dynamics in this model; a glomerular group is a "
            "proxy for 'one odour channel', not a named chemical.",
            "The all-ORN drive massively activates the network (see "
            "network_context); DN spikes under it prove reachability, "
            "which is why the sham comparison, not spike count alone, "
            "carries the verdict.",
            "Family labels cover the canonical DNs of "
            "analyze_dn_readout (turning/forward/backward steering, GF "
            "escape, aDN grooming, MN9 feeding). Every other DN is "
            "'other': absence of a label is not proof of no function.",
            "No DN here has a validated approach vs avoidance valence in "
            "the annotations, so even a GO result does not neurally "
            "determine the sign of a turn.",
            "Silence means silence in this 630 reconstruction within 1 s, "
            "not in the fly; polysynaptic olfactory routes through the "
            "antennal lobe and lateral horn are only as complete as the "
            "connectome.",
        ],
    }
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdict"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print_table(doc)
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
