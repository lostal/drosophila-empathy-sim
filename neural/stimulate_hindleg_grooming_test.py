#!/usr/bin/env python3
"""Hindleg (posterior) grooming command test in the FlyWire 630 model.

Question
--------
Antennal grooming is already neurally driven in this model
(SAD093 -> aDN1/aDN2), and foreleg grooming has DNg11/DNg12 in the 630.
Does a hindleg/posterior grooming command exist in the 630 brain model,
what are its strongest presynaptic inputs grouped by cell type, and can a
mechanosensory or ascending-relay input drive it at 100 Hz in 1 s?

Literature anchors (searched for below, not assumed present):
  * MGT ("Mago-no-Te", Yoshikawa et al. 2024, Curr Biol): a pair of
    cholinergic command-like neurons with somata in the dorsal T3
    segment of the VNC; activation elicits thoracic grooming by the
    hind legs (body sweeps commanded by MGT itself; hind-leg rubbing
    additionally requires leg-thorax contact).  Identified in the
    FANC VNC connectome (segment ids 648518346503614625 /
    648518346514264286, a different id namespace from FlyWire).
  * LegPNs (Guo et al. 2026, iScience): six segmentally repeated
    command-like interneurons (T1/T2/T3, left/right) in the VNC leg
    neuropils; T3-LegPN is the hind-leg homologue.  In MANC they are
    ascending (AN05B100, 5B hemilineage) neurons projecting to the
    SEZ, but their somata and local sensorimotor circuit are in the
    VNC.  No FlyWire (supp1) cell type maps to them.
  * 13A/13B hemilineages (eLife 2026): GABAergic VNC inhibitory
    interneurons that disrupt leg coordination during grooming when
    manipulated.  They are premotor VNC interneurons, not brain DNs.
  * wPN1 (2022): VNC pair commanding wing grooming with the hind
    legs; already shown absent from the 630 in
    neural/stimulate_leg_grooming_test.py and re-checked here.
  * DNg13: the neighbouring DNg type after DNg11/DNg12.  It IS in
    the 630, but it is a steering DN (Namiki et al. 2018; Cell 2024),
    with no fluorescence response during grooming in VNC imaging
    (2018).  It is therefore checked and explicitly rejected as a
    hindleg candidate, and kept only as a labelled neighbour readout.

Step 1 of the plan (presence) is decisive in this model: every
literature hindleg/posterior candidate above is a VNC neuron and has
zero hits in both official FlyWire annotation releases (783 and
630-era), so there is no hindleg readout to stimulate.  Following the
same convention as the wing verdict in stimulate_leg_grooming_test.py,
that is reported as NO-GO (absent), not simulated.  No spikes are
invented and DNg13 is not relabelled as a grooming neuron.

Method
------
Presence search: every text column of both annotation releases is
searched (case-insensitive substring) for hindleg terms (hindleg,
hind leg, posterior grooming, hindgroom, rear leg, hind, abdomen,
grooming, MGT, LegPN/LegPL/LegPC, AN05B100, UMGT, wPN1, 13A, DNhs),
plus exact cell_type checks.  Hits are intersected with the 127,400
ids of the 630 model.

Reference panel: because the hindleg target is absent, steps 2-5 are
run for the grooming DNs that do exist in the 630, in the same
session, to show that a null hindleg result is anatomical (no such
readout in a brain model) rather than a broken simulation:
  * antennal: SAD093 100 Hz (known aDN1/aDN2 driver), JO (all JO*)
    100 Hz mass drive.
  * foreleg: AN_GNG_6 100 Hz and the net-positive ascending neurons
    presynaptic to DNg12, 100 Hz (the specific drives of
    stimulate_leg_grooming_test.py).
  * controls: rest, direct drives of DNg11 / DNg12 / DNg13 at 100 Hz
    (readout checks; DNg13 labelled neighbour, not grooming), and
    nested random shams at the exact sizes of SAD093 (1), AN_GNG_6
    (2) and JO, with no direct edge to any readout.
Presynaptic inputs of the reference DNs are grouped by cell type
(sensory / ascending / central) exactly as in the leg test.  For the
hindleg target itself there is nothing to group: that absence is
recorded in target_inputs.hindleg.

Simulation reuses the validated 1 s engine of
neural/stimulate_dn_test.py (stimulate_dn_test.simulate): full
127,400-neuron LIF network, Poisson drive into v with weight
w_syn*250 (model.py poi()), dt 0.1 ms, exactly 1 trial x 1 s per
condition, seed 20261210.

Verdict
-------
hindleg NO-GO : no hindleg/posterior grooming command type exists in
                the 630 (literature candidates are VNC neurons with
                0 annotation hits in either release).  Not simulated.
hindleg GO    : (only if a candidate were present) a mechanosensory
                or ascending drive fires it >= 3 spikes, beats its
                size-matched sham, and fires no primary antennal DN.
hindleg PARTIAL: candidate present and directly driveable, and some
                drive fires it, but nonspecifically.
Antennal/foreleg entries are informational references only; they do
not change the hindleg verdict.

Usage
-----
    py -3 neural/stimulate_hindleg_grooming_test.py --list
    py -3 neural/stimulate_hindleg_grooming_test.py
    py -3 neural/stimulate_hindleg_grooming_test.py --only sad093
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
DEFAULT_OUT = HERE / "data" / "dn_hindleg_grooming_stimulation.json"

DURATION_S = sdt.DURATION_S      # 1.0 s, one trial
DT_MS = sdt.DT_MS                # 0.1 ms
SEED = sdt.SEED                  # 20261210
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES  # >= 3 spikes in 1 s is a response
SPECIFIC_MARGIN = 1.25           # a driver must beat its sham by 25 %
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
FORELEG_TYPES = ["DNg11", "DNg12_a", "DNg12_b", "DNg12_c", "DNg12_d", "DNg12_e"]
LEG12_TYPES = [t for t in FORELEG_TYPES if t.startswith("DNg12")]
# Neighbouring DNg type present in 630 but known as steering, not grooming.
NEIGHBOUR_TYPE = "DNg13"
# Exact cell types checked in both annotation releases.
EXACT_TYPES = FORELEG_TYPES + [NEIGHBOUR_TYPE, "DNg62", "DNge078",
                               "13A", "MGT", "LegPN", "AN05B100", "wPN1",
                               "SIP013a", "CB3513a"]
# Substring needles searched in every text column of both releases.
# (key, needle, purpose).  "posterior" bare is included only as context:
# in supp1 it occurs exclusively in hemilineage / morphology names.
SEARCH_NEEDLES = [
    ("hindleg", "hindleg", "hindleg as one word"),
    ("hind_leg", "hind leg", "hind leg as two words"),
    ("hind_leg_dash", "hind-leg", "hind-leg dashed"),
    ("posterior_grooming", "posterior grooming", "posterior grooming phrase"),
    ("hindgroom", "hindgroom", "hindgroom compound"),
    ("hind_groom", "hind_groom", "hind_groom underscored"),
    ("rear_leg", "rear leg", "rear leg synonyms"),
    ("rear_leg_dash", "rear-leg", "rear-leg dashed"),
    ("hind", "hind", "any 'hind' substring"),
    ("abdomen", "abdomen", "abdominal/posterior body part"),
    ("grooming", "grooming", "any grooming annotation (JO subclass)"),
    ("mgt", "MGT", "Mago-no-Te command pair (VNC, FANC ids)"),
    ("legpn", "LegPN", "LegPN command-like interneurons (VNC)"),
    ("legpl", "LegPL", "LegPL premotor neurons (VNC)"),
    ("legpc", "LegPC", "LegPC commissural premotor neurons (VNC)"),
    ("an05b100", "AN05B100", "MANC type name of LegPNs (ascending)"),
    ("umgt", "UMGT", "UMGT1 upstream inhibitory neurons of MGT (VNC)"),
    ("wpn1", "wPN1", "wing grooming VNC pair using hind legs"),
    ("13a", "13A", "13A hemilineage (VNC) / substring false positives"),
    ("dnhs", "DNhs", "DNhs-type hindleg DN names (if any)"),
    ("posterior_bare", "posterior", "context: bare posterior (hemilineage names)"),
]
ANNOTATION_TEXT_COLUMNS = [
    "super_class", "cell_class", "cell_sub_class", "supertype", "cell_type",
    "hemibrain_type", "morphology_group", "ito_lee_hemilineage",
    "hartenstein_hemilineage", "top_nt", "known_nt", "side", "nerve",
    "flow", "status", "matching_notes", "synonyms",
]
CONNECTIVITY_COLUMNS = [
    "Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory",
]
LITERATURE = {
    "MGT": ("Yoshikawa, Tang & Simpson 2024, Curr Biol: cholinergic "
            "command-like pair, soma in dorsal T3 VNC, FANC segment ids "
            "648518346503614625 (L) / 648518346514264286 (R); commands "
            "thoracic body sweeps, hind-leg rubbing follows by contact."),
    "LegPN": ("Guo et al. 2026, iScience: six segmentally repeated "
              "command-like VNC interneurons (T1/T2/T3 x L/R); T3-LegPN "
              "is the hind-leg homologue; MANC type AN05B100 (ascending, "
              "5B hemilineage), brain projection to SEZ only."),
    "13A": ("13A/13B hemilineage GABAergic VNC premotor interneurons "
            "(eLife 2026): manipulation disrupts leg coordination in "
            "grooming; VNC local interneurons, not brain DNs."),
    "wPN1": ("VNC pair commanding wing grooming with both hind legs "
             "(2022); already absent from 630 (leg grooming test)."),
    "DNg13": ("Steering DN, one per hemisphere (Namiki et al. 2018; "
              "Cell 2024 ipsiversive steering); no grooming response in "
              "VNC imaging (2018). Present in 630 but NOT a grooming DN."),
}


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
    columns = ["root_id"] + [c for c in ANNOTATION_TEXT_COLUMNS
                             if c in header.columns]
    df = pd.read_csv(path, sep="\t", low_memory=False, usecols=columns)
    df = df.drop_duplicates("root_id").set_index("root_id")
    for column in ANNOTATION_TEXT_COLUMNS:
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


def search_release(table: pd.DataFrame, id2i: dict) -> dict:
    """Substring search of every text column for every hindleg needle."""
    lowered = {c: table[c].astype(str).str.lower()
               for c in ANNOTATION_TEXT_COLUMNS}
    out = {}
    for key, needle, _purpose in SEARCH_NEEDLES:
        needle_low = needle.lower()
        by_column = []
        all_roots: set[int] = set()
        for column in ANNOTATION_TEXT_COLUMNS:
            mask = lowered[column].str.contains(needle_low, regex=False, na=False)
            n = int(mask.sum())
            if not n:
                continue
            roots = [int(r) for r in table.index[mask]]
            all_roots.update(roots)
            examples = []
            for pos in table.index[mask][:3]:
                examples.append(dict(
                    root_id=int(pos),
                    cell_type=text(table.at[pos, "cell_type"]),
                    in_630=int(pos) in id2i,
                ))
            by_column.append(dict(
                column=column, n_hits=n,
                n_in_630=sum(1 for r in roots if r in id2i),
                examples=examples,
            ))
        out[key] = dict(
            needle=needle,
            n_roots=int(len(all_roots)),
            n_in_630=int(sum(1 for r in all_roots if r in id2i)),
            by_column=by_column,
        )
    return out


# ---------------------------------------------------------------------------
# resolution: presence search, readouts, incoming connectivity
# ---------------------------------------------------------------------------
def resolve(args: argparse.Namespace) -> dict:
    """Search hindleg candidates, locate every readout, load their inputs."""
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

    # --- step 1a: substring search over all text columns, both releases ---
    search = {
        "783": search_release(ann, id2i),
        "630ann": search_release(ann630, id2i) if ann630 is not None else None,
    }

    # --- step 1b: exact cell_type presence, both releases ---
    presence_types = {}
    for cell_type in EXACT_TYPES:
        entry = {}
        for label, table in (("783", ann), ("630ann", ann630)):
            if table is None:
                entry[label] = None
                continue
            roots = [int(r) for r in
                     table.index[table["cell_type"].astype(str) == cell_type]]
            entry[label] = dict(
                n_annotated=len(roots),
                n_in_630=sum(1 for r in roots if r in id2i),
                roots_in_630=sorted(r for r in roots if r in id2i),
            )
        entry["union_in_630"] = type_roots_in630(ctx, cell_type)
        presence_types[cell_type] = entry

    # Full 13a root list from the cell_type column itself (substring there).
    ct13 = ann[ann["cell_type"].astype(str).str.contains("13a", case=False, na=False)]
    hits_13a_by_celltype = [
        dict(root_id=int(r), in_630=int(r) in id2i,
             cell_type=text(ann.at[r, "cell_type"]),
             super_class=text(ann.at[r, "super_class"]),
             hemibrain_type=text(ann.at[r, "hemibrain_type"]))
        for r in ct13.index
    ]

    # --- grooming subclass inventory (783 cell_sub_class == grooming) ---
    if "cell_sub_class" in ann.columns:
        groom = ann[ann["cell_sub_class"].astype(str) == "grooming"]
        groom_groups = []
        for keys, grp in groom.groupby(
                ["super_class", "cell_class", "cell_type"], dropna=False):
            groom_groups.append(dict(
                super_class=text(keys[0]), cell_class=text(keys[1]),
                cell_type=text(keys[2]), n=int(len(grp)),
                n_in_630=int(sum(1 for r in grp.index if int(r) in id2i)),
            ))
        grooming_subclass = dict(
            n_annotated=int(len(groom)),
            n_in_630=int(sum(1 for r in groom.index if int(r) in id2i)),
            by_group=sorted(groom_groups, key=lambda g: -g["n"]),
            note=("All 'grooming' subclass neurons in the 783 annotations are "
                  "JO antennal mechanosensory neurons (nerve AN). No DN and "
                  "no leg type carries a grooming subclass."),
        )
    else:
        grooming_subclass = dict(n_annotated=0, n_in_630=0, by_group=[])

    # --- sensory inventory of the 630 (which nerves exist at all?) ---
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
        n_ascending_cv_in_630=int(
            ((ann630["super_class"].astype(str) == "ascending")
             & (ann630["nerve"].astype(str) == "CV")
             & ann630.index.isin(ids)).sum()) if ann630 is not None else None,
        note=("The 630 model is a brain model: its annotated sensory nerves "
              "are head nerves (AN, MxLbN, ON, aPhN, PhN, OCN, NCC). There "
              "is no leg or wing primary afferent and no VNC interneuron "
              "(MGT, LegPN, 13A) in it; leg mechanosensory input could only "
              "reach brain DNs through ascending (CV) relay neurons."),
    )

    # --- step 1c: candidate evaluation (accept / reject, with reasons) ---
    def needle_counts(key: str) -> dict:
        out = {}
        for label in ("783", "630ann"):
            block = search.get(label) or {}
            entry = block.get(key) or {}
            out[label] = dict(n_roots=int(entry.get("n_roots", 0)),
                              n_in_630=int(entry.get("n_in_630", 0)))
        return out

    def exact_in630(cell_type: str) -> int:
        return int(len(presence_types.get(cell_type, {}).get("union_in_630", [])))

    candidates = []
    candidate_eval = [
        dict(
            name="MGT (Mago-no-Te pair)",
            literature=LITERATURE["MGT"],
            search_terms=dict(mgt=needle_counts("mgt")),
            exact_cell_type_in_630=exact_in630("MGT"),
            accepted=False,
            reason=("0 hits for 'MGT' in every text column of both releases; "
                    "the pair is a VNC (T3 soma, FANC) neuron pair, outside "
                    "the 630 brain model. No FlyWire root ids exist for it."),
        ),
        dict(
            name="LegPN T3 (hind-leg homologue) / AN05B100",
            literature=LITERATURE["LegPN"],
            search_terms=dict(legpn=needle_counts("legpn"),
                              legpl=needle_counts("legpl"),
                              legpc=needle_counts("legpc"),
                              an05b100=needle_counts("an05b100")),
            exact_cell_type_in_630=exact_in630("LegPN") + exact_in630("AN05B100"),
            accepted=False,
            reason=("0 hits for LegPN/LegPL/LegPC/AN05B100 in both releases. "
                    "LegPNs are VNC segmental interneurons; their SEZ brain "
                    "projection has no supp1 cell-type mapping to a FlyWire "
                    "root in the 630, so no identifiable readout exists here."),
        ),
        dict(
            name="13A hemilineage interneurons",
            literature=LITERATURE["13A"],
            search_terms=dict(substring_13a=needle_counts("13a")),
            exact_cell_type_in_630=exact_in630("13A"),
            substring_hits_cell_type=hits_13a_by_celltype,
            accepted=False,
            reason=("Exact cell_type '13A': 0 rows in both releases. The "
                    "substring hits are SIP013a / CB3513a (central neurons "
                    "whose names contain '013a'/'3513a'), not 13A hemilineage "
                    "neurons and not DNs. True 13A neurons are VNC GABAergic "
                    "premotor interneurons, outside the 630 brain model."),
        ),
        dict(
            name="wPN1 (wing grooming, hind legs)",
            literature=LITERATURE["wPN1"],
            search_terms=dict(wpn1=needle_counts("wpn1")),
            exact_cell_type_in_630=exact_in630("wPN1"),
            accepted=False,
            reason=("0 hits in both releases (replicating the leg grooming "
                    "test): VNC pair, absent from the 630 brain model."),
        ),
        dict(
            name="hindleg / posterior grooming text terms",
            literature=("No type name in supp1 encodes hindleg or posterior "
                        "grooming function."),
            search_terms={k: needle_counts(k) for k in
                          ("hindleg", "hind_leg", "hind_leg_dash",
                           "posterior_grooming", "hindgroom", "hind_groom",
                           "rear_leg", "rear_leg_dash", "hind", "abdomen",
                           "dnhs", "posterior_bare")},
            exact_cell_type_in_630=0,
            accepted=False,
            reason=("All hindleg phrases and 'hind'/'abdomen': 0 hits in both "
                    "releases. Bare 'posterior' hits are exclusively "
                    "hemilineage/morphology names (e.g. VPNp_posterior). "
                    "'grooming' hits are only the JO antennal sensory "
                    "subclass (see grooming_subclass)."),
        ),
        dict(
            name="DNg13 (neighbouring DNg type)",
            literature=LITERATURE["DNg13"],
            search_terms={},
            exact_cell_type_in_630=exact_in630(NEIGHBOUR_TYPE),
            union_roots_in_630=presence_types[NEIGHBOUR_TYPE]["union_in_630"],
            accepted=False,
            reason=("Present in the 630 (union roots) but rejected: DNg13 is "
                    "a steering DN, numbering neighbour of DNg11/DNg12 only. "
                    "It is kept as a labelled neighbour readout (family "
                    "neighbour_steering), never as a hindleg candidate."),
        ),
    ]
    # A candidate would need an accepted entry; none qualifies.
    candidates = [c for c in candidate_eval if c["accepted"]]

    # --- readouts: antennal + foreleg references, DNg13 neighbour, MN9 ---
    foreleg_by_type: dict[str, list[int]] = {}
    foreleg_readouts = []
    for cell_type in FORELEG_TYPES:
        roots = type_roots_in630(ctx, cell_type)
        foreleg_by_type[cell_type] = roots
        for k, root_id in enumerate(roots, start=1):
            meta = annotation_row(ann, root_id) or annotation_row(ann630, root_id) or {}
            side = meta.get("side") or "?"
            foreleg_readouts.append(dict(
                name=f"{cell_type}_{side}_{k}",
                root_id=root_id,
                family=("leg11" if cell_type == "DNg11" else f"leg12_{cell_type[-1]}"),
                cell_type=cell_type,
                side=side,
                primary=True,
                annotation=f"630 {cell_type}, {side}",
            ))
    antennal_readouts = [
        dict(r, family="antennal",
             cell_type=("DNg62" if r["name"].startswith("aDN1") else "DNge078"),
             primary=r["name"] != "aDN2_630only")
        for r in ANTENNAL_SPECS
    ]
    neighbour_readouts = []
    for k, root_id in enumerate(type_roots_in630(ctx, NEIGHBOUR_TYPE), start=1):
        meta = annotation_row(ann, root_id) or annotation_row(ann630, root_id) or {}
        side = meta.get("side") or "?"
        neighbour_readouts.append(dict(
            name=f"DNg13_{side}_{k}",
            root_id=root_id,
            family="neighbour_steering",
            cell_type=NEIGHBOUR_TYPE,
            side=side,
            primary=False,
            annotation=("630 DNg13, %s; steering DN (rejected hindleg "
                        "candidate), neighbour readout only" % side),
        ))
    readouts = foreleg_readouts + antennal_readouts + neighbour_readouts + [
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
    ctx["foreleg_by_type"] = foreleg_by_type
    ctx["foreleg_roots"] = [r["root_id"] for r in foreleg_readouts]
    ctx["neighbour_roots"] = [r["root_id"] for r in neighbour_readouts]
    ctx["antennal_roots"] = [r["root_id"] for r in antennal_readouts]
    ctx["hindleg_candidates"] = candidates

    presence = dict(
        types=presence_types,
        search=search,
        candidate_eval=candidate_eval,
        hindleg_candidates_in_630=candidates,
        n_hindleg_candidates_in_630=0 if not candidates else len(candidates),
        hindleg_present=bool(candidates),
        grooming_subclass=grooming_subclass,
        sensory_inventory=sensory_inventory,
        foreleg_counts={t: len(foreleg_by_type[t]) for t in FORELEG_TYPES},
        n_foreleg_in_630=len(foreleg_readouts),
        n_neighbour_dng13_in_630=len(neighbour_readouts),
        literature=LITERATURE,
        stop_reason=(
            "No hindleg/posterior grooming command neuron exists as an "
            "identifiable readout in the 630 brain model: the literature "
            "candidates (MGT pair, T3-LegPN, 13A premotor interneurons, "
            "wPN1) are VNC neurons with 0 hits in both FlyWire annotation "
            "releases, and DNg13 -- the only neighbouring DNg type present "
            "in the 630 -- is a steering DN. Per the plan, this is reported "
            "and the hindleg stimulation steps stop here; the conditions "
            "below are the antennal/foreleg reference panel only."
            if not candidates else ""),
    )
    ctx["presence"] = presence

    # --- incoming connectivity to every readout (shams + reference inputs) ---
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

    def meta_of(root_id: int, field: str):
        """783 annotation first, 630-era fallback (matches earlier tests)."""
        for table in (ann, ann630):
            if table is not None and int(root_id) in table.index:
                value = text(table.at[int(root_id), field])
                if value is not None:
                    return value
        return None

    pin = load_incoming([r["root_id"] for r in readouts])
    for field, column in (("cell_type", "pre_type"), ("super_class", "pre_super"),
                          ("cell_class", "pre_class"), ("cell_sub_class", "pre_sub"),
                          ("nerve", "pre_nerve"), ("side", "pre_side")):
        lookup = {int(r): meta_of(int(r), field) for r in pin["pre_root"].unique()}
        pin[column] = pin["pre_root"].map(lookup)
    ctx["pin"] = pin
    ctx["meta_of"] = meta_of

    # SAD093 direct edges: antennal DNs (known) vs foreleg / neighbour DNs.
    ctx["sad093_edges"] = {
        fam: int(pin[(pin["pre_root"] == SAD093)
                     & (pin["post_root"].isin(roots))]["Connectivity"].sum())
        for fam, roots in (("antennal", ctx["antennal_roots"]),
                           ("foreleg", ctx["foreleg_roots"]),
                           ("neighbour_dng13", ctx["neighbour_roots"]))
    }
    return ctx


# ---------------------------------------------------------------------------
# presynaptic grouping (step 2: for the hindleg target if present; the
# reference families are grouped here so the panel drives are anatomical)
# ---------------------------------------------------------------------------
def group_inputs(ctx: dict) -> dict:
    pin = ctx["pin"]
    families = {
        "DNg11": [r["root_id"] for r in ctx["readouts"] if r["family"] == "leg11"],
        "DNg12_all": [r["root_id"] for r in ctx["readouts"]
                      if r["family"].startswith("leg12")],
        "antennal_aDN": list(ctx["antennal_roots"]),
        "neighbour_DNg13": list(ctx["neighbour_roots"]),
    }
    out: dict = {
        "hindleg": dict(
            present=bool(ctx["hindleg_candidates"]),
            n_post=len(ctx["hindleg_candidates"]),
            note=("No hindleg DN exists in the 630 (see presence."
                  "candidate_eval): there are no presynaptic inputs to "
                  "group for a hindleg target in this brain model. The "
                  "families below are the antennal/foreleg references."),
            sad093_synapses=ctx.get("sad093_edges", {}),
        ),
    }
    for name, roots in families.items():
        sub = pin[pin["post_root"].isin(roots)]
        entry = dict(
            n_post=int(len(roots)),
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
    out["hindleg"]["sad093_synapses_to_reference"] = ctx.get("sad093_edges", {})
    ctx["target_inputs"] = out
    return out


# ---------------------------------------------------------------------------
# drive sets and shams (reference panel; no hindleg drive set can exist)
# ---------------------------------------------------------------------------
def presynaptic_agg(ctx: dict, post_roots: list[int]) -> pd.DataFrame:
    """Per-neuron presynaptic aggregate onto a readout family."""
    sub = ctx["pin"][ctx["pin"]["post_root"].isin(post_roots)]
    return (sub.groupby("pre_root")
            .agg(synapses=("Connectivity", "sum"), net_signed=("net", "sum"),
                 pre_super=("pre_super", "first"), pre_class=("pre_class", "first"),
                 pre_type=("pre_type", "first")))


def build_drive_sets(ctx: dict) -> dict:
    readout_set = {r["root_id"] for r in ctx["readouts"]}
    sets: dict[str, dict] = {}

    def add(name, label, category, roots, note):
        roots = sorted({int(r) for r in roots if int(r) in ctx["id2i"]})
        if not roots:
            raise SystemExit(f"drive set {name!r} is empty after the 630 filter; stop.")
        sets[name] = dict(id=name, label=label, category=category,
                          roots=roots, note=note)

    add("sad093", "SAD093 (antennal grooming driver) 100 Hz", "antennal_ref",
        [SAD093], "the one SAD093 neuron; known aDN1/aDN2 driver (reference)")
    add("jo_all", "all JO neurons (JO*) 100 Hz", "sensory_mechano",
        prefix_roots_in630(ctx, "JO"),
        "antennal mechanosensory mass drive, includes the JO-FV grooming "
        "subgroup from the 783 annotations; antennal reference/comparator")
    add("angng6", "AN_GNG_6 (ascending type onto DNg12) 100 Hz",
        "ascending_relay", type_roots_in630(ctx, "AN_GNG_6"),
        "ascending neurons presynaptic to DNg12; the specific foreleg drive "
        "of stimulate_leg_grooming_test.py (reference)")
    dng12_roots = [r["root_id"] for r in ctx["readouts"]
                   if r["family"].startswith("leg12")]
    agg = presynaptic_agg(ctx, dng12_roots)
    asc12 = [int(r) for r in agg.index[
        (agg["net_signed"] > 0)
        & agg["pre_super"].isin(["ascending", "sensory_ascending"])]
        if int(r) not in readout_set]
    add("asc_to_dng12", f"ascending neurons presynaptic to DNg12 ({len(asc12)}) 100 Hz",
        "ascending_relay", asc12,
        "VNC->brain ascending (CV) partners of DNg12 with net-positive "
        "weight; foreleg reference drive (co-fires antennal DNs in the "
        "leg test, hence not specific there)")
    ctx["drive_sets"] = sets
    return sets


def choose_shams(ctx: dict, sets: dict) -> dict:
    """Nested random same-size shams with no direct edge to any readout."""
    ids, id2i = ctx["ids"], ctx["id2i"]
    n = ids.size
    readout_idx = {id2i[r["root_id"]] for r in ctx["readouts"]}
    drive_idx = {id2i[r] for s in sets.values() for r in s["roots"]}
    has_direct = np.zeros(n, dtype=bool)
    has_direct[ctx["pin"]["Presynaptic_Index"].to_numpy()] = True
    pool = np.array([i for i in range(n)
                     if i not in readout_idx and i not in drive_idx
                     and not has_direct[i]], dtype=np.int64)
    sizes = sorted({1, len(sets["angng6"]["roots"]), len(sets["jo_all"]["roots"])})
    if pool.size < max(sizes):
        raise SystemExit("not enough neurons left for the random shams; stop.")
    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    shams = {}
    for size in sizes:
        shams[f"sham_random_{size}"] = dict(
            indices=pool[:size], size=int(size), hz=100.0,
            note=(f"{size} random neurons with no direct edge to any "
                  f"antennal/foreleg/neighbour readout and not in any drive "
                  f"set; exact size matches a real drive (nested)"))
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
    add("sad093_100", "drive", "antennal_ref", sets["sad093"]["label"],
        to_index(sets["sad093"]["roots"]), 100.0, sets["sad093"]["note"])
    add("jo_100", "drive", "sensory_mechano", sets["jo_all"]["label"],
        to_index(sets["jo_all"]["roots"]), 100.0, sets["jo_all"]["note"])
    add("angng6_100", "drive", "ascending_relay", sets["angng6"]["label"],
        to_index(sets["angng6"]["roots"]), 100.0, sets["angng6"]["note"])
    add("asc_dng12_100", "drive", "ascending_relay", sets["asc_to_dng12"]["label"],
        to_index(sets["asc_to_dng12"]["roots"]), 100.0, sets["asc_to_dng12"]["note"])
    add("direct_dng11_100", "control", "readout_check",
        "DNg11 driven directly at 100 Hz",
        to_index(ctx["foreleg_by_type"]["DNg11"]), 100.0,
        "foreleg reference readout check (not a hindleg drive)")
    all12 = [r for t in LEG12_TYPES for r in ctx["foreleg_by_type"][t]]
    add("direct_dng12_100", "control", "readout_check",
        "DNg12 (all subtypes) driven directly at 100 Hz", to_index(all12), 100.0,
        "foreleg reference readout check (not a hindleg drive)")
    add("direct_dng13_100", "control", "neighbour_check",
        "DNg13 driven directly at 100 Hz (steering neighbour)",
        to_index(ctx["neighbour_roots"]), 100.0,
        "neighbour check only: DNg13 is a steering DN present in the 630; "
        "firing here proves its readout works and says nothing about grooming")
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
    antennal = [r["name"] for r in readouts if r["family"] == "antennal" and r["primary"]]
    antennal_all = [r["name"] for r in readouts if r["family"] == "antennal"]
    foreleg = [r["name"] for r in readouts
               if r["family"] == "leg11" or r["family"].startswith("leg12")]
    neighbour = [r["name"] for r in readouts if r["family"] == "neighbour_steering"]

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

    full = all(c in conds for c in ("rest", "sad093_100", "direct_dng11_100",
                                    "direct_dng12_100"))

    # Direct readout checks (reference families + neighbour).
    direct = {}
    for fam, names, cid in (("leg11", [n for n in foreleg
                                       if n.startswith("DNg11")], "direct_dng11_100"),
                            ("leg12", [n for n in foreleg
                                       if n.startswith("DNg12")], "direct_dng12_100"),
                            ("neighbour_dng13", neighbour, "direct_dng13_100")):
        direct[fam] = dict(
            at_100={n: spikes(cid, n) for n in names},
            max_100=fam_max(cid, names),
            ok_100=bool(fam_max(cid, names) is not None
                        and fam_max(cid, names) >= MIN_SPIKES
                        and (fam_total(cid, names) or 0) >= MIN_SPIKES),
        )

    # Sham ceilings per readout + nearest-size sham per drive size.
    sham_conds = [c for c in doc["conditions"] if c["kind"] == "sham"]
    sham_sizes = sorted({c["drive"]["n_neurons"] for c in sham_conds})
    sham_by_size = {c["drive"]["n_neurons"]: c["id"] for c in sham_conds}

    def nearest_sham_spikes(name, n_neurons):
        if not sham_sizes:
            return (None, 0)
        size = min(sham_sizes, key=lambda s: (abs(s - n_neurons), s))
        return (sham_by_size[size], int(spikes(sham_by_size[size], name) or 0))

    sham_ceiling = {}
    for spec in readouts:
        best_cid, best_val = None, -1
        for c in sham_conds:
            v = spikes(c["id"], spec["name"]) or 0
            if v > best_val:
                best_cid, best_val = c["id"], v
        sham_ceiling[spec["name"]] = dict(
            max_spikes=int(best_val) if best_val >= 0 else 0,
            condition=best_cid)

    # Reference drivers: which antennal/foreleg DNs each drive condition fires.
    reference_drivers = []
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        ant_fired = any((spikes(c["id"], n) or 0) >= MIN_SPIKES for n in antennal)
        for name in set(antennal_all) | set(foreleg):
            spk = spikes(c["id"], name)
            if spk is None or spk < MIN_SPIKES:
                continue
            sham_cid, sham_val = nearest_sham_spikes(name, c["drive"]["n_neurons"])
            beats = spk > SPECIFIC_MARGIN * sham_val if sham_val else spk > 0
            r = row(c["id"], name) or {}
            reference_drivers.append(dict(
                dn=name, condition=c["id"], category=c["category"],
                family=next(rf["family"] for rf in readouts if rf["name"] == name),
                n_neurons=c["drive"]["n_neurons"], spikes=int(spk),
                rate_hz=r.get("rate_hz"), latency_ms=r.get("latency_ms"),
                best_sham=int(sham_val), best_sham_condition=sham_cid,
                beats_best_sham=bool(beats),
                antennal_fired=bool(ant_fired),
                specific=bool(beats and not ant_fired),
            ))
    reference_drivers.sort(key=lambda d: (-d["spikes"], d["n_neurons"]))

    # Antennal reference: SAD093 -> aDN vs size-1 sham.
    sad = {n: spikes("sad093_100", n) for n in antennal_all}
    sad_best_name = max(sad, key=lambda n: sad[n] or 0) if sad else None
    _cid, sad_sham = nearest_sham_spikes(sad_best_name, 1) if sad_best_name else (None, 0)
    if not full:
        antennal_verdict = dict(code="n/a", reason="partial run; reference panel incomplete",
                                sad093_aDN_spikes=sad)
    elif (sad_best_name and (sad[sad_best_name] or 0) >= MIN_SPIKES
          and sad_sham < MIN_SPIKES):
        antennal_verdict = dict(
            code="GO",
            reason=(f"SAD093 100 Hz fires {sad_best_name} "
                    f"({sad[sad_best_name]} spikes) over the size-1 sham "
                    f"({sad_sham} spikes): antennal pathway alive in this session."),
            sad093_aDN_spikes=sad, sham1_spikes=int(sad_sham))
    else:
        antennal_verdict = dict(
            code="NO-GO",
            reason=f"SAD093 100 Hz did not drive aDN >=3 spikes ({sad}); sham {sad_sham}.",
            sad093_aDN_spikes=sad, sham1_spikes=int(sad_sham))

    # Foreleg reference: specific (no antennal co-fire, beats sham) vs any fire.
    fore_mech = [d for d in reference_drivers
                 if d["family"] == "leg11" or d["family"].startswith("leg12")]
    fore_specific = [d for d in fore_mech if d["specific"]]
    if not full:
        foreleg_verdict = dict(code="n/a", reason="partial run; reference panel incomplete",
                               drivers=fore_mech)
    elif not (direct["leg11"]["ok_100"] and direct["leg12"]["ok_100"]):
        foreleg_verdict = dict(
            code="NO-GO",
            reason=(f"Foreleg direct readout check failed (DNg11 max "
                    f"{direct['leg11']['max_100']}, DNg12 max "
                    f"{direct['leg12']['max_100']}); reference not interpretable."),
            drivers=fore_mech)
    elif fore_specific:
        txt = ", ".join(f"{d['dn']} {d['spikes']} spk ({d['condition']}, "
                        f"{d['rate_hz']:.0f} Hz, {d['latency_ms']} ms)"
                        for d in fore_specific[:4])
        foreleg_verdict = dict(
            code="GO",
            reason=(f"A foreleg drive fires DNg11/DNg12 specifically (beats "
                    f"nearest-size sham, no antennal DN fired): {txt}."),
            drivers=fore_mech, specific_drivers=fore_specific)
    elif fore_mech:
        txt = ", ".join(f"{d['dn']} {d['spikes']} spk ({d['condition']}, "
                        f"antennal_fired={d['antennal_fired']}, "
                        f"beats_sham={d['beats_best_sham']})" for d in fore_mech[:4])
        foreleg_verdict = dict(
            code="PARTIAL",
            reason=f"Foreleg drives fire DNg11/DNg12 but nonspecifically: {txt}.",
            drivers=fore_mech, specific_drivers=fore_specific)
    else:
        foreleg_verdict = dict(
            code="NO-GO",
            reason="No reference drive fired DNg11/DNg12 >=3 spikes in 1 s.",
            drivers=fore_mech)

    # Hindleg verdict: presence alone (the stop rule of step 1).
    presence = doc["presence"]
    if presence["hindleg_present"]:
        hindleg_verdict = dict(
            code="n/a",
            reason="Hindleg candidate(s) present in 630; see candidate_eval "
                   "(this script version reports presence and stops).")
    else:
        hindleg_verdict = dict(
            code="NO-GO",
            reason=("Absent from the 630 brain model: MGT, LegPN/AN05B100, "
                    "13A and wPN1 are VNC neurons with 0 hits in both "
                    "FlyWire annotation releases (783 and 630-era), no "
                    "hindleg/posterior text term exists in supp1, and the "
                    "only neighbouring DNg type in the 630 (DNg13) is a "
                    "steering DN. There is no hindleg readout to drive, so "
                    "hindleg grooming cannot be tested in this model -- "
                    "reported, not simulated."),
            n_candidates_in_630=0,
            search_summary={
                k: {rel: doc["presence"]["search"][rel][k]["n_in_630"]
                    for rel in ("783", "630ann")
                    if doc["presence"]["search"].get(rel)}
                for k in ("hindleg", "hind", "posterior_grooming", "grooming",
                          "mgt", "legpn", "an05b100", "wpn1", "13a")
            })

    neighbour_verdict = dict(
        code="REJECTED",
        reason=(f"DNg13 present in 630 (direct 100 Hz max "
                f"{direct['neighbour_dng13']['max_100']} spikes) but it is a "
                "steering DN (Cell 2024), not a grooming command; excluded "
                "from the hindleg verdict and from integration."),
        direct_max_100=direct["neighbour_dng13"]["max_100"])

    overall = dict(code=hindleg_verdict["code"], reason=hindleg_verdict["reason"])

    return dict(
        direct_readout=direct,
        sham_sizes=sham_sizes,
        sham_ceiling=sham_ceiling,
        rest_max={n: spikes("rest", n) for n in antennal_all + foreleg + neighbour},
        reference_drivers=reference_drivers,
        verdicts={
            "hindleg": hindleg_verdict,
            "antennal_ref": antennal_verdict,
            "foreleg_ref": foreleg_verdict,
            "neighbour_dng13": neighbour_verdict,
            "overall": overall,
        },
        criteria=dict(
            response_min_spikes=MIN_SPIKES,
            specific_margin=SPECIFIC_MARGIN,
            sham_rule=("reference driver must beat the random sham of the "
                       "nearest size on the same DN and (for specificity) "
                       "must not fire a primary antennal DN in the same "
                       "condition"),
            hindleg_rule=("hindleg verdict is presence-based: GO/PARTIAL "
                          "require an identifiable hindleg DN in the 630; "
                          "absent (VNC literature candidates, 0 annotation "
                          "hits) is NO-GO without simulation"),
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
    print(f"\nhindleg candidates in 630: {p['n_hindleg_candidates_in_630']} "
          f"-> {'present' if p['hindleg_present'] else 'ABSENT (VNC; NO-GO, not simulated)'}")
    for ev in p["candidate_eval"]:
        terms = ev.get("search_terms", {})
        in630 = {k: v.get("783", {}).get("n_in_630") for k, v in terms.items()
                 if isinstance(v, dict)}
        print(f"  {ev['name']}: exact_in630={ev.get('exact_cell_type_in_630')} "
              f"search_in630={in630} accepted={ev['accepted']}")
    gs = p["grooming_subclass"]
    print(f"grooming subclass (783): {gs['n_annotated']} annotated, "
          f"{gs['n_in_630']} in 630 (all JO antennal: "
          f"{[(g['cell_type'], g['n']) for g in gs['by_group'][:4]]})")
    inv = p["sensory_inventory"]
    print(f"sensory in 630: {inv['n_sensory_in_630']} (mechanosensory "
          f"{inv['n_mechanosensory_in_630']}, nerves {inv['sensory_nerves_783']}); "
          f"ascending CV neurons: {inv['n_ascending_cv_in_630']}")
    ti = doc["target_inputs"]
    print(f"hindleg inputs: present={ti['hindleg']['present']} (nothing to group); "
          f"SAD093 synapses to reference DNs: {ti['hindleg']['sad093_synapses']}")
    print(f"\n{'condition':24s} {'drive_n':>7s} {'cat':18s} "
          f"{'aDN mx':>6s} {'DNg11 mx/tot':>12s} {'DNg12 mx/tot':>12s} {'DNg13mx':>7s} {'MN9':>4s}")
    print("-" * 98)
    for c in doc["conditions"]:
        mant = max((r["spikes"] for r in c["readouts"] if r["family"] == "antennal"), default=0)
        m11, t11 = fam_stats(doc, c, "leg11")
        rows12 = [r for r in c["readouts"] if r["family"].startswith("leg12")]
        m12 = max((r["spikes"] for r in rows12), default=0)
        t12 = sum(r["spikes"] for r in rows12)
        m13 = max((r["spikes"] for r in c["readouts"]
                   if r["family"] == "neighbour_steering"), default=0)
        mn9 = next((r["spikes"] for r in c["readouts"] if r["name"] == "MN9"), 0)
        print(f"{c['id'][:24]:24s} {c['drive']['n_neurons']:7d} {c['category'][:18]:18s} "
              f"{mant:6d} {m11:5d}/{t11:<6d} {m12:5d}/{t12:<6d} {m13:7d} {mn9:4d}")
    print("\nresponding reference DNs (>=3 spikes, drive conditions):")
    any_hit = False
    for c in doc["conditions"]:
        if c["kind"] != "drive":
            continue
        hits = [r for r in c["readouts"] if r["response"] and r["family"] != "feeding"]
        if hits:
            any_hit = True
            txt = ", ".join(f"{r['name']} {r['spikes']}spk/{r['rate_hz']:.0f}Hz/"
                            f"{r['latency_ms']}ms" for r in hits[:12])
            print(f"  {c['id']}: {txt}" + (" ..." if len(hits) > 12 else ""))
    if not any_hit:
        print("  none (no drive condition fired any reference DN >=3 spikes)")
    s = doc["summary"]
    print("\ndirect readout check (max spikes): " +
          ", ".join(f"{fam}@100={v['max_100']}" for fam, v in s["direct_readout"].items()))
    worst = max((v["max_spikes"] for v in s["sham_ceiling"].values()), default=0)
    print(f"worst sham spike count over all readouts: {worst}")
    for name, verdict in s["verdicts"].items():
        print(f"{name:18s} {verdict['code']:8s} {verdict['reason']}")


def print_list(ctx: dict, conditions: list[dict], out_path: Path) -> None:
    p = ctx["presence"]
    print(f"neurons: {ctx['ids'].size:,}")
    print("hindleg presence search (in-630 roots per needle, 783 / 630ann):")
    for key, needle, _purpose in SEARCH_NEEDLES:
        a = (p["search"]["783"].get(key) or {}).get("n_in_630", 0)
        b = ((p["search"].get("630ann") or {}).get(key) or {}).get("n_in_630", 0)
        print(f"  {key:20s} {needle!r:22s} {a:6d} / {b:6d}")
    print("candidate evaluation:")
    for ev in p["candidate_eval"]:
        print(f"  {ev['name']}: accepted={ev['accepted']} "
              f"exact_in630={ev.get('exact_cell_type_in_630')} -- {ev['reason'][:110]}")
    print(f"hindleg candidates in 630: {p['n_hindleg_candidates_in_630']} "
          f"-> hindleg verdict NO-GO (absent, VNC), reference panel only")
    print(f"foreleg in 630: DNg11={p['foreleg_counts']['DNg11']}, "
          + ", ".join(f"{t}={p['foreleg_counts'][t]}" for t in LEG12_TYPES)
          + f"; DNg13 neighbour={p['n_neighbour_dng13_in_630']}")
    gs = p["grooming_subclass"]
    print(f"grooming subclass: {gs['n_in_630']}/{gs['n_annotated']} in 630 "
          f"(JO antennal only)")
    print("conditions (1 trial x 1 s each; reference panel, no hindleg drive):")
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
                        help="list presence search, drive sets and conditions, then exit")
    args = parser.parse_args(argv)

    t_start = time.time()
    ctx = resolve(args)
    group_inputs(ctx)
    sets = build_drive_sets(ctx)
    shams = choose_shams(ctx, sets)
    conditions = build_conditions(ctx, sets, shams)
    print(f"neurons: {ctx['ids'].size:,}   hindleg candidates in 630: "
          f"{ctx['presence']['n_hindleg_candidates_in_630']}   "
          f"foreleg DNs in 630: {len(ctx['foreleg_roots'])}   "
          f"DNg13 neighbour: {len(ctx['neighbour_roots'])}")

    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not args.only
        else DEFAULT_OUT.with_name(f"dn_hindleg_grooming_stimulation_{slug(args.only)}.json"))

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
        mant = max((r["spikes"] for r in entry["readouts"] if r["family"] == "antennal"), default=0)
        m11 = max((r["spikes"] for r in entry["readouts"] if r["family"] == "leg11"), default=0)
        m12 = max((r["spikes"] for r in entry["readouts"]
                   if r["family"].startswith("leg12")), default=0)
        m13 = max((r["spikes"] for r in entry["readouts"]
                   if r["family"] == "neighbour_steering"), default=0)
        hits = ", ".join(f"{r['name']} {r['spikes']}" for r in entry["readouts"]
                         if r["primary"] and r["spikes"] > 0) or "no primary DN fired"
        print(f"{time.time() - t0:.0f}s  aDNmax={mant} DNg11max={m11} "
              f"DNg12max={m12} DNg13max={m13}  {hits[:160]}")

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(args.only),
        "only": args.only,
        "question": ("Does a hindleg/posterior grooming command neuron exist "
                     "in the 630 brain model, what are its top presynaptic "
                     "inputs by cell type, and can a mechanosensory or "
                     "ascending drive fire it specifically in 1 s?"),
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
                     "poi(). Hindleg target absent: conditions are the "
                     "antennal/foreleg reference panel only."),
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
            "Hindleg verdict is presence-based: the literature hindleg "
            "commands (MGT, T3-LegPN) and the 13A premotor interneurons are "
            "VNC neurons. Absent from the 630 brain model means untestable "
            "here, not absent in the fly. The 630 has no leg afferents, no "
            "VNC local circuits and no leg motor neurons.",
            "LegPNs do project to the brain SEZ as ascending neurons, but "
            "supp1 (783/630) contains no LegPN/AN05B100 type mapping to a "
            "FlyWire root, so no specific ascending fragment can be named "
            "as T3-LegPN from the annotations alone; guessing one would be "
            "fabrication and was not done.",
            "DNg13 is present in the 630 and is read out as a neighbour, "
            "but it is a steering DN (Cell 2024). Its presence must not be "
            "read as a hindleg grooming readout.",
            "Single trial per condition: the Poisson drive is fixed by the "
            "seed, so there is no trial-to-trial error bar.",
            "The reference panel reuses drives validated in "
            "stimulate_dn_test.py / stimulate_leg_grooming_test.py; mass "
            "drives (JO) can saturate a pathway and are interpreted against "
            "size-matched shams.",
            "The 630 connectome is a reconstruction; silence of a reference "
            "DN in 1 s means silence in this model, not in the fly.",
        ],
    }
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdicts"]["overall"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print_report(doc)
    print(f"\nverdict hindleg: {doc['verdict']['code']} - {doc['verdict']['reason']}")
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
