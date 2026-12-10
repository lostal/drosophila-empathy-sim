#!/usr/bin/env python3
"""Halting test: do the Sapkal et al. (2024) walk-OFF / brake neurons suppress
the forward-walking descending neurons oDN1 and DNa01/DNa02 in the Shiu et al.
(2024) FlyWire 630 LIF model?

Background
----------
Sapkal et al. (2024, Nature 634, 191-200) identified three halting neuron types:
Foxglove (FG) and Bluebell (BB), GABAergic "walk-OFF" neurons that inhibit
walking-promotion DNs in the SEZ (FG -> oDN1 in particular), and Brake (BRK),
excitatory ascending VNC->SEZ neurons that recruit inhibitory SEZ neurons and
act in the VNC ("brake" mechanism, not walk-OFF).

The common names are NOT cell_type strings in either FlyWire annotation release
(this script re-checks every column of supp1.tsv and supp1_v110.tsv at runtime
and records the counts; expect zero hits).  The FlyWire types are mapped through
FlyBase/VFB:
  FG  = CB0890     (FBbt:00051882, "FlyWire CB0890 mapped to foxglove in
                    Shiu et al. 2024 supplement"; GABA)
  BB  = DNg60      (783 name; 630-era name DNge195, same roots; GABA)
  BRK = AN19A018   (FBbt:00053379 adult brake neuron is a subtype of AN19A018
                    per the Sapkal supplement body ids; only the right
                    AN19A018 neuron is in the 630 brain model, so this is a
                    proxy set, not a confirmed BRK set)

Method
------
Forward drive: SAD084 (2 cholinergic central neurons) at 100 Hz, the annotated
input that in neural/stimulate_steering_test.py drove oDN1_R/oDN1_L to
62/48 Hz (DNa02 24/30 Hz) in 1 s.  Walk-OFF populations are co-driven at
100 Hz for the same 1 s (1 trial x 1 s per condition, full 127,400-neuron
network, dt = 0.1 ms).  The LIF loop is the validated loop of
neural/stimulate_dn_test.py simulate(), generalised to several drive
populations; each population has its own fixed-seed Poisson stream, so the
forward drive train is identical in every condition and only the co-drive
changes.  A direct-DN regime (oDN1/DNa driven directly at 100 Hz, with and
without FG) is included because the direct Poisson weight (w_syn*250 =
68.75 mV into v) largely swamps synaptic inhibition -- a null result there
tests the drive regime, not the pathway.

Controls: forward drive alone ("without walk-OFF"), forward + random 2-neuron
sham (same size as FG/BB, no direct edge to any readout), forward + LT51
(strong generic inhibitory input to oDN1, size not matched), walk-OFF alone,
and direct DN drive (readout validation).

Verdict rule
------------
Suppression = pooled oDN1_R+oDN1_L spikes vs the forward-only baseline.
GO: FG or BB (the pair) suppresses pooled oDN1 by >= 50 % vs baseline and by
>= 40 % vs the sham co-drive, while DNa02 keeps >= 50 % of its baseline
(oDN1-preferring), and the sham does not suppress.  PARTIAL: >= 50 % oDN1
suppression only broadly (DNa02 equally suppressed), only for FG+BB combined,
or a weak 25-50 % suppression.  NO-GO: no FG/BB/FG+BB condition reaches
50 % oDN1 suppression, the sham suppresses as much as the walk-OFF sets, or
the direct readout validation fails.

Usage
-----
    py -3 neural/stimulate_halting_test.py --list
    py -3 neural/stimulate_halting_test.py
    py -3 neural/stimulate_halting_test.py --only fwd_fg
    py -3 neural/stimulate_halting_test.py --from-json neural/data/dn_halting_stimulation.json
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
import stimulate_dn_test as sdt  # noqa: E402  (validated engine constants/helpers)

DEFAULT_MODEL_DIR = sdt.DEFAULT_MODEL_DIR
DEFAULT_ANNOTATIONS = sdt.DEFAULT_ANNOTATIONS
DEFAULT_ANNOTATIONS_630 = sdt.DEFAULT_ANNOTATIONS_630
DEFAULT_OUT = HERE / "data" / "dn_halting_stimulation.json"

DURATION_S = sdt.DURATION_S
DT_MS = sdt.DT_MS
SEED = sdt.SEED
MIN_SPIKES = sdt.RESPONSE_MIN_SPIKES

FORWARD_HZ = 100.0
HALTOFF_HZ = 100.0
DIRECT_HZ = 100.0

# Per-population Poisson seeds.  The forward population (sad084) and the direct
# population use SEED itself, so the forward-only baseline reproduces the
# SAD084 condition of stimulate_steering_test.py exactly.
POP_SEED_OFFSET = dict(
    sad084=0, direct_dn=0, fg=101, bb=102, brk_proxy=103, sham2=104,
    lt51=105, fg_l=106, fg_r=107, bb_l=108, bb_r=109,
)

SUPPRESS_GO_PCT = 50.0       # pooled oDN1 suppression needed for a hit
SUPPRESS_WEAK_PCT = 25.0     # below this there is no usable effect
SHAM_BEAT_PCT = 40.0         # suppression vs the sham co-drive
SPECIFIC_RETAIN_PCT = 50.0   # DNa02 retention needed for "oDN1-preferring"

# ---------------------------------------------------------------------------
# Readouts (root ids from stimulate_steering_test.py / analyze_dn_readout.py).
# oDN1 = 783 DNg97 / 630 DNge159.  MN9 is added as a feeding specificity readout.
# ---------------------------------------------------------------------------
TARGETS = [
    dict(name="DNa01_R", root_id=720575940644438551, family="turning", primary=True,
         annotation="783 DNa01, right (left absent from 630)"),
    dict(name="DNa02_R", root_id=720575940604737708, family="turning", primary=True,
         annotation="783 DNa02, right"),
    dict(name="DNa02_L", root_id=720575940629327659, family="turning", primary=True,
         annotation="783 DNa02, left"),
    dict(name="oDN1_R", root_id=720575940620300308, family="forward", primary=True,
         annotation="oDN1 = 783 DNg97 / 630 DNge159, right"),
    dict(name="oDN1_L", root_id=720575940626730883, family="forward", primary=True,
         annotation="oDN1 = 783 DNg97 / 630 DNge159, left"),
    dict(name="DNa01_alt_L", root_id=720575940618167579, family="turning", primary=False,
         annotation="783 DNae001 / 630 DNae003, left; secondary DNa01 naming"),
    dict(name="DNa01_alt_R", root_id=720575940626328707, family="turning", primary=False,
         annotation="783 DNae001 / 630 DNae003, right; secondary DNa01 naming"),
]
SPECIFICITY = [
    dict(name="GF_R", root_id=720575940632499757, family="escape", primary=False,
         annotation="783/630 DNp01 (giant fibre), right"),
    dict(name="GF_L", root_id=720575940622838154, family="escape", primary=False,
         annotation="783/630 DNp01 (giant fibre), left"),
    dict(name="aDN1_R", root_id=720575940616185531, family="grooming", primary=False,
         annotation="783 DNg62 / 630 DNge197, right"),
    dict(name="aDN1_L", root_id=720575940624319124, family="grooming", primary=False,
         annotation="783 DNg62 / 630 DNge197, left"),
    dict(name="aDN2_R", root_id=720575940629806974, family="grooming", primary=False,
         annotation="783 DNge078, right"),
    dict(name="MN9", root_id=720575940660219265, family="feeding", primary=False,
         annotation="CB0701 right MN9; positive control readout"),
]
READOUTS = TARGETS + SPECIFICITY
PRIMARY = [t["name"] for t in TARGETS if t["primary"]]

DIRECT_ROOTS = [720575940644438551, 720575940604737708, 720575940629327659,
                720575940620300308, 720575940626730883]

# Sapkal et al. (2024) halting types mapped to FlyWire annotation types.
WALKOFF_DEFS = [
    dict(key="fg", common_name="Foxglove (FG)", cell_type_783="CB0890",
         cell_type_630era="CB0890", mechanism="walk-OFF, GABAergic",
         source=("FlyBase FBbt:00051882: FlyWire CB0890 mapped to foxglove in "
                 "Shiu et al. (2024) supplement; Sapkal et al. (2024) FG neuron, "
                 "one per hemisphere, GABAergic.")),
    dict(key="bb", common_name="Bluebell (BB)", cell_type_783="DNg60",
         cell_type_630era="DNge195", mechanism="walk-OFF, GABAergic",
         source=("Sapkal et al. (2024) BB neuron (Sterne et al. 2021 SEZ neuron); "
                 "783 cell_type DNg60, 630-era cell_type DNge195, same root ids, GABAergic.")),
    dict(key="brk_proxy", common_name="Brake (BRK) proxy",
         cell_type_783="AN19A018", cell_type_630era=None,
         mechanism="brake (excitatory ascending VNC->SEZ); NOT walk-OFF",
         source=("FlyBase FBbt:00053379 adult brake neuron: subtype of AN19A018 "
                 "based on Sapkal supplement body ids. BRK somata sit in VNC leg "
                 "neuromeres (outside this brain-only 630 reconstruction); the "
                 "single right AN19A018 neuron in the 630 is a proxy, not a "
                 "confirmed BRK set.")),
]
LITERAL_TERMS = ["foxglove", "bluebell", "brake", "walk"]


# ---------------------------------------------------------------------------
# Annotation search (step 1)
# ---------------------------------------------------------------------------
def literal_search(path: Path, terms: list[str]) -> dict:
    """Count case-insensitive substring hits of each term in every column."""
    df = pd.read_csv(path, sep="\t", low_memory=False, dtype=str)
    out = {}
    for term in terms:
        hits = 0
        cols = []
        for col in df.columns:
            n = int(df[col].fillna("").str.contains(term, case=False, regex=False).sum())
            if n:
                hits += n
                cols.append(col)
        out[term] = dict(hits=hits, columns=cols)
    return out


def type_rows(ann: pd.DataFrame, cell_type: str) -> pd.DataFrame:
    if cell_type is None:
        return ann.iloc[0:0]
    return ann[ann["cell_type"] == cell_type]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def resolve(args: argparse.Namespace) -> dict:
    model_dir = Path(args.model_dir)
    required = [model_dir / ec.COMPLETENESS_FILE, model_dir / ec.CONNECTIVITY_FILE,
                model_dir / ec.SEZ_FILE, Path(args.annotations)]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("missing required file(s):\n  " + "\n  ".join(missing))

    ids = ec.load_neuron_ids(model_dir)
    id2i = {int(v): i for i, v in enumerate(ids)}
    s630 = set(id2i)
    ann = sdt.load_annotations(Path(args.annotations))
    ann_nt = pd.read_csv(Path(args.annotations), sep="\t", low_memory=False,
                         usecols=["root_id", "top_nt"]).drop_duplicates("root_id").set_index("root_id")["top_nt"]

    missing_readouts = [r["name"] for r in READOUTS if r["root_id"] not in id2i]
    if missing_readouts:
        raise SystemExit(f"readout neurons missing from 630: {missing_readouts}; stop.")

    # Step 1: literal common-name search in both annotation releases.
    search = dict(
        annotations_783=str(Path(args.annotations)),
        annotations_630era=str(Path(args.annotations_630))
        if Path(args.annotations_630).exists() else None,
        literal_hits_783=literal_search(Path(args.annotations), LITERAL_TERMS),
        literal_hits_630era=(literal_search(Path(args.annotations_630), LITERAL_TERMS)
                             if Path(args.annotations_630).exists() else None),
    )
    ann630 = None
    if Path(args.annotations_630).exists():
        ann630 = pd.read_csv(Path(args.annotations_630), sep="\t", low_memory=False,
                             usecols=["root_id", "cell_type"]).drop_duplicates("root_id").set_index("root_id")["cell_type"]

    # Mapped walk-OFF populations from the 783 annotation.
    mapped = []
    for d in WALKOFF_DEFS:
        rows = type_rows(ann, d["cell_type_783"])
        roots = sorted(int(r) for r in rows.index if int(r) in s630)
        era_names = {}
        if ann630 is not None:
            for r in roots:
                v = ann630.get(r)
                era_names[str(r)] = None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)
        mapped.append(dict(
            key=d["key"], common_name=d["common_name"], mechanism=d["mechanism"],
            cell_type_783=d["cell_type_783"], cell_type_630era=d["cell_type_630era"],
            source=d["source"], n_annotated_783=int(len(rows)), n_in_630=len(roots),
            root_ids=roots,
            rows=[dict(root_id=int(r), side=None if pd.isna(rows.at[r, "side"]) else str(rows.at[r, "side"]),
                       super_class=str(rows.at[r, "super_class"]),
                       top_nt=(None if r not in ann_nt.index or pd.isna(ann_nt.at[r]) else str(ann_nt.at[r])),
                       cell_type_630era=era_names.get(str(int(r))))
                  for r in roots],
        ))
    fg = next(m for m in mapped if m["key"] == "fg")
    bb = next(m for m in mapped if m["key"] == "bb")
    if not fg["root_ids"] and not bb["root_ids"]:
        search["mapped"] = mapped
        return dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann, ann_nt=ann_nt,
                    search=search, mapped=mapped, pin=None, no_go_empty=True)

    # Connectivity into every readout (for input tables and the sham pool).
    readout_idx = [id2i[r["root_id"]] for r in READOUTS]
    pin = pq.read_table(
        model_dir / ec.CONNECTIVITY_FILE,
        columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"],
        filters=[("Postsynaptic_Index", "in", readout_idx)],
    ).to_pandas()
    pin["net"] = pin["Excitatory"] * pin["Connectivity"]
    pin["root_id"] = ids[pin["Presynaptic_Index"].to_numpy()]

    return dict(model_dir=model_dir, ids=ids, id2i=id2i, ann=ann, ann_nt=ann_nt,
                search=search, mapped=mapped, pin=pin, no_go_empty=False)


def roots_of_type(ctx: dict, cell_type: str) -> list[int]:
    ann = ctx["ann"]
    mask = ann["cell_type"] == cell_type
    return sorted(int(r) for r in ann.index[mask] if int(r) in ctx["id2i"])


def sides_of(ctx: dict, roots: list[int]) -> dict:
    ann = ctx["ann"]
    return {r: (None if r not in ann.index or pd.isna(ann.at[r, "side"]) else str(ann.at[r, "side"]))
            for r in roots}


def input_from_roots(ctx: dict, roots: list[int]) -> dict:
    """Signed synapses that a root set delivers to each readout."""
    pin = ctx["pin"]
    sub = pin[np.isin(pin["root_id"], np.asarray(roots, dtype=np.int64))]
    out = {}
    for r in READOUTS:
        rows = sub[sub["Postsynaptic_Index"] == ctx["id2i"][r["root_id"]]]
        out[r["name"]] = dict(
            synapses=int(rows["Connectivity"].sum()),
            net_signed=int(rows["net"].sum()),
            presynaptic_neurons=int(rows["Presynaptic_Index"].nunique()),
        )
    return out


def build_populations(ctx: dict) -> dict:
    ann, id2i, ids = ctx["ann"], ctx["id2i"], ctx["ids"]
    pops: dict[str, dict] = {}

    def add(key, label, cell_types, roots, note):
        roots = sorted({int(r) for r in roots if int(r) in id2i})
        if not roots:
            raise SystemExit(f"population {key!r} is empty in the 630 model; stop.")
        pops[key] = dict(
            key=key, label=label, cell_types=list(cell_types), root_ids=roots,
            indices=np.array(sorted(id2i[r] for r in roots), dtype=np.int64),
            sides=sides_of(ctx, roots), note=note,
        )
        return pops[key]

    add("sad084", "SAD084 forward drive", ["SAD084"], roots_of_type(ctx, "SAD084"),
        "forward drive: 100 Hz in stimulate_steering_test.py gave oDN1_R 62 Hz, "
        "oDN1_L 48 Hz, DNa02_R 24 Hz, DNa02_L 30 Hz (1 trial x 1 s)")
    add("lt51", "LT51 generic inhibitory input", ["LT51"], roots_of_type(ctx, "LT51"),
        "generic strong inhibitory comparator: net-inhibitory onto every steering "
        "DN (oDN1_R net -341 synapses); neuron count not matched to FG/BB")

    by_key = {m["key"]: m for m in ctx["mapped"]}
    fg_roots = by_key["fg"]["root_ids"]
    bb_roots = by_key["bb"]["root_ids"]
    brk_roots = by_key["brk_proxy"]["root_ids"]
    add("fg", "Foxglove CB0890 (both)", ["CB0890"], fg_roots,
        "Sapkal FG = FlyWire CB0890, GABAergic walk-OFF pair")
    add("bb", "Bluebell DNg60 (both)", ["DNg60"], bb_roots,
        "Sapkal BB = FlyWire DNg60 (630-era DNge195), GABAergic walk-OFF pair")
    if brk_roots:
        add("brk_proxy", "AN19A018 (BRK proxy, right only)", ["AN19A018"], brk_roots,
            "only the right AN19A018 neuron is in the 630 brain model; BRK subtype "
            "not confirmed for this root, VNC somata are outside the reconstruction")
    for key, roots in (("fg", fg_roots), ("bb", bb_roots)):
        side_map = sides_of(ctx, roots)
        for side in ("left", "right"):
            sub = [r for r in roots if side_map.get(r) == side]
            if sub:
                add(f"{key}_{side[0]}", f"{pops[key]['label']} {side} only",
                    pops[key]["cell_types"], sub,
                    f"single-neuron {side} member of {pops[key]['label']} (minimal population test)")

    add("direct_dn", "oDN1+DNa02+DNa01 direct", ["direct targets"],
        [r for r in DIRECT_ROOTS if r in id2i],
        "readout validation: the DNs themselves receive Poisson drive at 100 Hz")

    # Same-size sham: 2 random neurons, no direct edge to any readout.
    pin = ctx["pin"]
    readout_set = {ctx["id2i"][r["root_id"]] for r in READOUTS}
    has_direct = np.zeros(ids.size, dtype=bool)
    has_direct[np.unique(pin["Presynaptic_Index"].to_numpy())] = True
    drive_set = {int(i) for p in pops.values() for i in p["indices"]}
    pool = np.array([i for i in range(ids.size)
                     if i not in readout_set and i not in drive_set and not has_direct[i]],
                    dtype=np.int64)
    if pool.size < 2:
        raise SystemExit("not enough neurons left for the sham; stop.")
    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    sham_idx = np.sort(pool[:2])
    sham_roots = [int(ids[i]) for i in sham_idx]
    sham_types = [None if r not in ann.index or pd.isna(ann.at[r, "cell_type"])
                  else str(ann.at[r, "cell_type"]) for r in sham_roots]
    add("sham2", "random sham (2 neurons)", sham_types, sham_roots,
        "same size as FG/BB (n=2), random identity, no direct edge to any readout")
    pops["sham2"]["indices"] = sham_idx.astype(np.int64)
    return pops


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------
def drive(pop_key: str, hz: float) -> dict:
    return dict(pop=pop_key, hz=float(hz), seed=SEED + POP_SEED_OFFSET[pop_key])


def build_conditions(pops: dict) -> list[dict]:
    fwd = lambda: drive("sad084", FORWARD_HZ)  # noqa: E731
    halt = lambda k: drive(k, HALTOFF_HZ)      # noqa: E731
    conds = [
        dict(id="rest", kind="control", category="control",
             label="no stimulation", drives=[], note="noise floor of the model"),
        dict(id="fwd_sad084", kind="control", category="control",
             label="SAD084 forward 100 Hz (baseline, no walk-OFF)", drives=[fwd()],
             note="forward-only baseline; every suppression is measured against this"),
        dict(id="fwd_sham2", kind="sham", category="sham",
             label="SAD084 100 Hz + random sham 2 x 100 Hz", drives=[fwd(), halt("sham2")],
             note="same-size sham co-drive (n=2, no direct edge to any readout)"),
        dict(id="direct_dn100", kind="control", category="direct",
             label="oDN1+DNa02+DNa01 direct 100 Hz",
             drives=[drive("direct_dn", DIRECT_HZ)],
             note="readout validation: the DNs themselves spike under direct drive"),
    ]
    halting = [
        ("fwd_fg", "fg", "SAD084 100 Hz + Foxglove CB0890 100 Hz (walk-OFF)"),
        ("fwd_bb", "bb", "SAD084 100 Hz + Bluebell DNg60 100 Hz (walk-OFF)"),
        ("fwd_fg_bb", None, "SAD084 100 Hz + Foxglove + Bluebell 100 Hz (walk-OFF)"),
    ]
    for cid, key, label in halting:
        ds = [fwd(), halt("fg"), halt("bb")] if key is None else [fwd(), halt(key)]
        conds.append(dict(id=cid, kind="halting", category="halting", label=label,
                          drives=ds, note="forward drive kept identical; only the walk-OFF co-drive is added"))
    if "brk_proxy" in pops:
        conds.append(dict(
            id="fwd_brk", kind="halting", category="halting",
            label="SAD084 100 Hz + AN19A018 100 Hz (BRK proxy)",
            drives=[fwd(), halt("brk_proxy")],
            note="Brake proxy only: n=1 in the 630 and zero direct synapses onto "
                 "oDN1/DNa in this reconstruction (see connectivity table)"))
    conds.append(dict(
        id="fwd_lt51", kind="generic", category="generic_inhibitor",
        label="SAD084 100 Hz + LT51 100 Hz (generic inhibitor)",
        drives=[fwd(), halt("lt51")],
        note="generic-inhibition comparator: a strong known inhibitory input to "
             "oDN1; if this suppresses like FG/BB the effect is not identity-specific"))
    for cid, key in (("fwd_fg_l", "fg_l"), ("fwd_fg_r", "fg_r"),
                     ("fwd_bb_l", "bb_l"), ("fwd_bb_r", "bb_r")):
        if key in pops:
            conds.append(dict(
                id=cid, kind="halting_minimal", category="halting_minimal",
                label=f"SAD084 100 Hz + {pops[key]['label']} 100 Hz", drives=[fwd(), halt(key)],
                note="single-neuron minimal-population test"))
    if "fg" in pops:
        conds.append(dict(id="fg_only", kind="alone", category="alone",
                          label="Foxglove CB0890 100 Hz alone", drives=[halt("fg")],
                          note="walk-OFF alone must not excite oDN1/DNa"))
    if "bb" in pops:
        conds.append(dict(id="bb_only", kind="alone", category="alone",
                          label="Bluebell DNg60 100 Hz alone", drives=[halt("bb")],
                          note="walk-OFF alone must not excite oDN1/DNa"))
    if "fg" in pops:
        conds.append(dict(
            id="direct_dn_fg", kind="direct_halting", category="direct",
            label="oDN1+DNa direct 100 Hz + Foxglove 100 Hz",
            drives=[drive("direct_dn", DIRECT_HZ), halt("fg")],
            note="literal direct-drive regime: tests whether synaptic inhibition can "
                 "compete with the 68.75 mV Poisson drive into v (expected: mostly no)"))
    return conds


# ---------------------------------------------------------------------------
# Simulation: stimulate_dn_test.simulate loop, generalised to N drive pops.
# ---------------------------------------------------------------------------
def build_csr(pre: np.ndarray, post: np.ndarray, weight: np.ndarray, n: int) -> dict:
    order = np.argsort(pre, kind="stable")
    return dict(
        post_sorted=post[order].astype(np.int64),
        weight_sorted=weight[order].astype(np.float32),
        offsets=np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=n)))),
    )


def simulate_multi(n: int, csr: dict, drives: list[dict], readout_idx: list[int],
                   duration_s: float = DURATION_S, dt_ms: float = DT_MS) -> dict:
    steps = int(round(duration_s * 1000.0 / dt_ms))
    delay_steps = max(1, int(round(ec.T_DELAY_MS / dt_ms)))
    refractory_steps = max(1, int(round(ec.T_REFRACTORY_MS / dt_ms)))
    post_sorted, weight_sorted, offsets = csr["post_sorted"], csr["weight_sorted"], csr["offsets"]

    driven_idx = [np.sort(np.asarray(d["indices"], dtype=np.int64)) for d in drives]
    union = (np.unique(np.concatenate(driven_idx)) if driven_idx
             else np.zeros(0, dtype=np.int64))
    rngs = [np.random.default_rng(d["seed"]) for d in drives]

    v = np.full(n, ec.V_REST_MV, dtype=np.float32)
    g = np.zeros(n, dtype=np.float32)
    refractory = np.zeros(n, dtype=np.int16)
    refractory_length = np.full(n, refractory_steps, dtype=np.int16)
    refractory_length[union] = 0  # model.py poi(): driven neurons have no refractory period
    delay_buffer = np.zeros((delay_steps + 1, n), dtype=np.float32)

    decay_g = np.float32(np.exp(-dt_ms / ec.TAU_MS))
    decay_v = np.float32(np.exp(-dt_ms / ec.T_MEMBRANE_MS))
    input_weight = np.float32(ec.W_SYN_MV * ec.F_POI)
    pop_p = [d["hz"] * dt_ms / 1000.0 for d in drives]

    spike_counts = np.zeros(n, dtype=np.int64)
    readout_times = {int(r): [] for r in readout_idx}
    peak_per_step = 0
    driven_events = [0] * len(drives)

    for step in range(steps):
        slot = step % (delay_steps + 1)
        g += delay_buffer[slot]
        delay_buffer[slot] = 0.0

        active = refractory <= 0
        g[active] *= decay_g
        v[active] = ec.V_REST_MV + g[active] + (v[active] - ec.V_REST_MV - g[active]) * decay_v

        for k, idx in enumerate(driven_idx):
            if idx.size == 0 or pop_p[k] <= 0:
                continue
            events = rngs[k].poisson(pop_p[k], size=idx.size)
            if events.any():
                v[idx] += events.astype(np.float32) * input_weight
                driven_events[k] += int(events.sum())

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
        "driven_events": driven_events,
    }


# ---------------------------------------------------------------------------
# Reporting / verdict
# ---------------------------------------------------------------------------
def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_").lower()


def readout_rows(ctx: dict, result: dict, driven_union: set) -> list[dict]:
    rows = []
    for spec in READOUTS:
        idx = ctx["id2i"][spec["root_id"]]
        times = result["readout_times"][idx]
        count = int(times.size)
        rows.append(dict(
            name=spec["name"], family=spec["family"], primary=bool(spec["primary"]),
            root_id=spec["root_id"], driven_directly=bool(idx in driven_union),
            spikes=count, rate_hz=round(count / DURATION_S, 2),
            first_spike_s=float(times[0]) if count else None,
            latency_ms=round(float(times[0]) * 1000.0, 1) if count else None,
            last_spike_s=float(times[-1]) if count else None,
            response=count >= MIN_SPIKES,
        ))
    return rows


def condition_entry(ctx: dict, pops: dict, cond: dict, result: dict, wall_s: float) -> dict:
    counts = result["spike_counts"]
    driven_union = set()
    drive_entries = []
    for k, d in enumerate(cond["drives"]):
        pop = pops[d["pop"]]
        driven_union.update(int(i) for i in pop["indices"])
        drive_entries.append(dict(
            pop=d["pop"], label=pop["label"], cell_types=pop["cell_types"],
            n_neurons=int(pop["indices"].size), rate_hz=float(d["hz"]),
            root_ids=pop["root_ids"] if len(pop["root_ids"]) <= 200 else None,
            measured_mean_rate_hz=round(float(counts[pop["indices"]].mean() / DURATION_S), 2),
            driven_poisson_events=int(result["driven_events"][k]),
            input_to_targets=input_from_roots(ctx, pop["root_ids"]),
        ))
    return dict(
        id=cond["id"], kind=cond["kind"], category=cond["category"], label=cond["label"],
        note=cond["note"],
        drives=drive_entries,
        readouts=readout_rows(ctx, result, driven_union),
        network=dict(
            active_neurons=int((counts > 0).sum()),
            total_spikes=int(counts.sum()),
            peak_spikes_per_step=int(result["peak_per_step"]),
            top_active_types=sdt.top_active_types(ctx, counts),
        ),
        wall_s=round(wall_s, 1),
    )


def pct_drop(base: float, cond: float):
    if base is None or base <= 0:
        return None
    return round(100.0 * (base - cond) / base, 1)


def summarise(doc: dict) -> dict:
    by_id = {c["id"]: c for c in doc["conditions"]}

    def spikes(cid: str, name: str) -> int:
        if cid not in by_id:
            return 0
        return next(r["spikes"] for r in by_id[cid]["readouts"] if r["name"] == name)

    def row(cid: str, name: str):
        return next((r for r in by_id[cid]["readouts"] if r["name"] == name), None)

    def pooled(cid: str, names) -> int:
        return sum(spikes(cid, n) for n in names)

    base_id, sham_id = "fwd_sad084", "fwd_sham2"
    odn = ("oDN1_R", "oDN1_L")
    dna02 = ("DNa02_R", "DNa02_L")
    base_odn, base_dna02 = pooled(base_id, odn), pooled(base_id, dna02)
    base_mean_odn = base_odn / 2.0
    base_dna01 = spikes(base_id, "DNa01_R")
    sham_odn = pooled(sham_id, odn)
    sham_supp = pct_drop(base_odn, sham_odn)
    direct_spikes = {n: spikes("direct_dn100", n) for n in PRIMARY}
    direct_ok = bool(direct_spikes) and all(v >= MIN_SPIKES for v in direct_spikes.values())
    baseline_ok = "fwd_sad084" in by_id and 40.0 <= base_mean_odn / DURATION_S <= 100.0

    per_pop = {}
    for cid, key, label in (
            ("fwd_fg", "fg", "Foxglove CB0890"), ("fwd_bb", "bb", "Bluebell DNg60"),
            ("fwd_fg_bb", "fg_bb", "Foxglove + Bluebell"), ("fwd_brk", "brk_proxy", "BRK proxy AN19A018"),
            ("fwd_lt51", "lt51", "LT51 generic inhibitor"),
            ("fwd_fg_l", "fg_l", "Foxglove left only"), ("fwd_fg_r", "fg_r", "Foxglove right only"),
            ("fwd_bb_l", "bb_l", "Bluebell left only"), ("fwd_bb_r", "bb_r", "Bluebell right only")):
        if cid not in by_id:
            continue
        c_odn, c_dna02 = pooled(cid, odn), pooled(cid, dna02)
        supp_odn = pct_drop(base_odn, c_odn)
        supp_vs_sham = pct_drop(sham_odn, c_odn) if sham_odn > 0 else None
        per_pop[key] = dict(
            condition=cid, label=label,
            odn1=dict(spikes=c_odn, rate_hz=round(c_odn / (2 * DURATION_S), 2),
                      baseline_spikes=base_odn, suppression_pct=supp_odn,
                      suppression_vs_sham_pct=supp_vs_sham),
            dna02=dict(spikes=c_dna02, suppression_pct=pct_drop(base_dna02, c_dna02),
                       retained=bool(base_dna02 > 0 and c_dna02 >= 0.5 * base_dna02)),
            dna01_r_spikes=spikes(cid, "DNa01_R"),
            latency_ms={n: (row(cid, n) or {}).get("latency_ms") for n in PRIMARY},
            last_spike_s={n: (row(cid, n) or {}).get("last_spike_s") for n in PRIMARY},
            suppresses_odn1_50=bool(supp_odn is not None and supp_odn >= SUPPRESS_GO_PCT
                                    and (supp_vs_sham is None or supp_vs_sham >= SHAM_BEAT_PCT)),
            broad=bool(pct_drop(base_dna02, c_dna02) is not None
                       and pct_drop(base_dna02, c_dna02) >= SUPPRESS_GO_PCT),
        )

    alone = {}
    for cid, key in (("fg_only", "fg"), ("bb_only", "bb")):
        if cid in by_id:
            alone[key] = dict(condition=cid, odn1_spikes=pooled(cid, odn),
                              dna02_spikes=pooled(cid, dna02))

    direct_fg = None
    if "direct_dn_fg" in by_id:
        direct_fg = dict(
            odn1_spikes=pooled("direct_dn_fg", odn),
            odn1_suppression_vs_direct_pct=pct_drop(pooled("direct_dn100", odn),
                                                    pooled("direct_dn_fg", odn)),
            dna02_spikes=pooled("direct_dn_fg", dna02))

    # Minimal population: smallest n reaching the 50 % oDN1 criterion.
    pop_n = {}
    for c in doc["conditions"]:
        for d in c.get("drives", []):
            pop_n[d["pop"]] = d["n_neurons"]
    minimal = None
    cands = []
    for key, info in per_pop.items():
        if key in ("brk_proxy", "lt51") or not info["suppresses_odn1_50"]:
            continue
        if key == "fg_bb":
            n = pop_n.get("fg", 0) + pop_n.get("bb", 0)
        else:
            n = pop_n.get(key, 0)
        cands.append((n, -(info["odn1"]["suppression_pct"] or 0), key, info["condition"]))
    if cands:
        cands.sort()
        minimal = dict(population=cands[0][2], condition=cands[0][3], n_neurons=cands[0][0],
                       odn1_suppression_pct=per_pop[cands[0][2]]["odn1"]["suppression_pct"])

    fg = per_pop.get("fg", {})
    bb = per_pop.get("bb", {})
    fgbb = per_pop.get("fg_bb", {})
    best_supp = max([p["odn1"]["suppression_pct"] or 0 for p in (fg, bb, fgbb) if p], default=0)
    generic = bool(sham_supp is not None and best_supp >= SUPPRESS_GO_PCT
                   and sham_supp >= best_supp - 10.0)
    preferential = [k for k, p in (("fg", fg), ("bb", bb))
                    if p.get("suppresses_odn1_50") and not p.get("broad")]
    any50 = [k for k, p in (("fg", fg), ("bb", bb), ("fg_bb", fgbb))
             if p.get("suppresses_odn1_50")]

    if not direct_ok:
        code, reason = "NO-GO", (
            "Direct DN drive validation failed (spikes %s); the readout or the "
            "drive is broken, so no halting result is interpretable." % direct_spikes)
    elif not baseline_ok:
        code, reason = "NO-GO", (
            f"Forward-only baseline is unusable: pooled oDN1 mean "
            f"{base_mean_odn / DURATION_S:.1f} Hz is outside the required 40-100 Hz "
            f"range (SAD084 gave {base_odn} pooled spikes, DNa02 {base_dna02}, "
            f"DNa01_R {base_dna01}). Halting cannot be measured on this baseline.")
    elif preferential and not generic:
        code, reason = "GO", (
            f"{', '.join(per_pop[k]['label'] for k in preferential)} suppress(es) pooled "
            f"oDN1 by >= {SUPPRESS_GO_PCT:.0f} % vs the forward-only baseline and vs the "
            f"same-size sham (sham suppression {sham_supp} %), while DNa02 largely "
            "keeps its baseline rate. Minimal effective population: "
            f"{minimal['population'] if minimal else 'n/a'} "
            f"(n={minimal['n_neurons'] if minimal else '?'}, {minimal['condition'] if minimal else '?'}).")
    elif any50:
        code, reason = "PARTIAL", (
            f"oDN1 suppression >= {SUPPRESS_GO_PCT:.0f} % occurs "
            f"({', '.join(per_pop[k]['label'] for k in any50)}), but it is broad "
            "(DNa02 suppressed as well), only present for FG+BB combined, or the "
            f"same-size sham suppresses almost as much (sham {sham_supp} %). "
            "Halting is possible in this model but not population-specific.")
    elif best_supp >= SUPPRESS_WEAK_PCT:
        code, reason = "PARTIAL", (
            f"Best walk-OFF oDN1 suppression is weak ({best_supp:.1f} % pooled, "
            f"FG {fg.get('odn1', {}).get('suppression_pct')}, "
            f"BB {bb.get('odn1', {}).get('suppression_pct')} %); below the "
            f"{SUPPRESS_GO_PCT:.0f} % criterion but above noise/sham ({sham_supp} %).")
    else:
        code, reason = "NO-GO", (
            "No FG/BB/FG+BB co-drive reached 50 % pooled-oDN1 suppression "
            f"(best {best_supp:.1f} %, sham {sham_supp} %); the walk-OFF populations "
            "present in the 630 do not functionally halt oDN1 under a forward drive "
            "in this model. See the connectivity table: direct signed synapses "
            "alone do not guarantee a rate suppression at 100 Hz population drive.")

    return dict(
        verdict=dict(code=code, reason=reason, criteria=dict(
            suppress_go_pct=SUPPRESS_GO_PCT, suppress_weak_pct=SUPPRESS_WEAK_PCT,
            sham_beat_pct=SHAM_BEAT_PCT, specific_retain_pct=SPECIFIC_RETAIN_PCT,
            baseline_ok=bool(baseline_ok), direct_ok=bool(direct_ok),
            generic_sham_flag=generic)),
        baseline=dict(condition=base_id, odn1_pooled_spikes=base_odn,
                      odn1_mean_rate_hz=round(base_mean_odn / DURATION_S, 2),
                      dna02_pooled_spikes=base_dna02, dna01_r_spikes=base_dna01,
                      spikes={n: spikes(base_id, n) for n in PRIMARY}),
        sham=dict(condition=sham_id, odn1_pooled_spikes=sham_odn,
                  odn1_suppression_pct=sham_supp),
        direct_validation=dict(spikes=direct_spikes, ok=bool(direct_ok)),
        per_population=per_pop,
        alone=alone,
        direct_plus_fg=direct_fg,
        minimal_population=minimal,
    )


def print_table(doc: dict) -> None:
    by_id = {c["id"]: c for c in doc["conditions"]}
    base = {(r["name"]): r["spikes"] for r in by_id["fwd_sad084"]["readouts"]} if "fwd_sad084" in by_id else {}
    print(f"\n{'condition':16s} {'pool':22s} oDN1_R oDN1_L DNa02_R DNa02_L DNa01_R  "
          f"{'oDN1sup%':>8s} {'DNa02sup%':>9s}  GF/aDN/MN9 spk (max)")
    print("-" * 104)
    for c in doc["conditions"]:
        r = {x["name"]: x for x in c["readouts"]}
        def f(n):
            return r[n]["spikes"]
        odn_supp = pct_drop(base.get("oDN1_R", 0) + base.get("oDN1_L", 0),
                            f("oDN1_R") + f("oDN1_L"))
        dna_supp = pct_drop(base.get("DNa02_R", 0) + base.get("DNa02_L", 0),
                            f("DNa02_R") + f("DNa02_L"))
        others = max(r[n]["spikes"] for n in ("GF_R", "GF_L", "aDN1_R", "aDN1_L", "aDN2_R", "MN9"))
        print(f"{c['id'][:16]:16s} {c['kind'][:22]:22s} {f('oDN1_R'):6d} {f('oDN1_L'):6d} "
              f"{f('DNa02_R'):7d} {f('DNa02_L'):7d} {f('DNa01_R'):7d} "
              f"{(odn_supp if odn_supp is not None else float('nan')):8.1f} "
              f"{(dna_supp if dna_supp is not None else float('nan')):9.1f}  {others}")
        lat = ", ".join(f"{n}:{r[n]['latency_ms'] if r[n]['latency_ms'] is not None else '-'}"
                        for n in PRIMARY)
        if any(r[n]["spikes"] for n in PRIMARY):
            print(f"{'':16s} first-spike ms  {lat}")
    print("\nper-population pooled-oDN1 suppression (vs fwd_sad084 baseline)")
    print("-" * 104)
    for key, info in doc["summary"]["per_population"].items():
        print(f"{key:10s} {info['condition']:14s} oDN1 {info['odn1']['spikes']:4d} spk "
              f"supp {info['odn1']['suppression_pct']} % (vs sham "
              f"{info['odn1']['suppression_vs_sham_pct']} %)  DNa02 supp "
              f"{info['dna02']['suppression_pct']} %  broad={info['broad']}")


# ---------------------------------------------------------------------------
# Main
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
    parser.add_argument("--list", action="store_true", help="list conditions and exit")
    parser.add_argument("--from-json", default=None,
                        help="recompute summary/verdict from an existing result file")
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
    search = ctx["search"]
    print("step 1 - literal common-name search (all annotation columns):")
    for term in LITERAL_TERMS:
        h783 = search["literal_hits_783"][term]["hits"]
        h630 = (search["literal_hits_630era"][term]["hits"]
                if search["literal_hits_630era"] else None)
        print(f"  {term:10s} 783 hits={h783}  630-era hits={h630}")
    print("step 1 - mapped FlyWire types (FlyBase/VFB, see JSON 'search'):")
    for m in ctx["mapped"]:
        print(f"  {m['common_name']:22s} {m['cell_type_783']:10s} "
              f"in 630: n={m['n_in_630']} roots={m['root_ids']}")

    if ctx.get("no_go_empty"):
        doc = dict(
            schema=1, generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            search={**search, "mapped": ctx["mapped"]},
            verdict=dict(code="NO-GO", reason=(
                "Neither Foxglove (CB0890) nor Bluebell (DNg60) has any neuron in "
                "the 630 model; the literal names are also absent from both "
                "annotation releases. No walk-OFF stimulation is possible.")),
            conditions=[],
        )
        doc["summary"] = dict(verdict=doc["verdict"])
        out_path = Path(args.out) if args.out else DEFAULT_OUT
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nverdict: NO-GO - {doc['verdict']['reason']}")
        print(f"\nWrote {out_path}")
        return 0

    pops = build_populations(ctx)
    conditions = build_conditions(pops)
    out_path = Path(args.out) if args.out else (
        DEFAULT_OUT if not args.only
        else DEFAULT_OUT.with_name(f"dn_halting_stimulation_{slug(args.only)}.json"))

    walkoff_conn = {}
    for m in ctx["mapped"]:
        entry = pops.get(m["key"])
        walkoff_conn[m["key"]] = dict(
            common_name=m["common_name"], mechanism=m["mechanism"],
            cell_type_783=m["cell_type_783"], cell_type_630era=m["cell_type_630era"],
            n_in_630=m["n_in_630"], root_ids=m["root_ids"],
            input_to_targets=(input_from_roots(ctx, entry["root_ids"]) if entry else {}),
        )

    if args.list:
        for c in conditions:
            ds = ", ".join(f"{d['pop']}@{d['hz']:.0f}Hz(n={pops[d['pop']]['indices'].size})"
                           for d in c["drives"]) or "no drive"
            print(f"{c['id']:16s} {c['kind']:16s} {c['category']:18s} {ds}  {c['label']}")
        print("\nwalk-OFF connectivity into oDN1/DNa (signed synapses):")
        for key, w in walkoff_conn.items():
            parts = []
            for n in PRIMARY:
                t = w["input_to_targets"].get(n, {})
                if t.get("synapses"):
                    parts.append(f"{n} {t['net_signed']:+d}")
            print(f"  {key:10s} n={w['n_in_630']}  {', '.join(parts) or 'no direct synapses'}")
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
    csr = build_csr(pre, post, weight, ctx["ids"].size)
    print(f"neurons: {ctx['ids'].size:,}  synapses: {pre.size:,}  load {time.time() - t0:.1f}s")

    readout_idx = [ctx["id2i"][r["root_id"]] for r in READOUTS]
    entries = []
    for cond in conditions:
        t0 = time.time()
        drives = [dict(pop=d["pop"], hz=d["hz"], seed=d["seed"],
                       indices=pops[d["pop"]]["indices"]) for d in cond["drives"]]
        label = ", ".join(f"{d['pop']}@{d['hz']:.0f}Hz" for d in drives) or "rest"
        print(f"[{cond['id']}] {label} ...", end=" ", flush=True)
        result = simulate_multi(ctx["ids"].size, csr, drives, readout_idx)
        entry = condition_entry(ctx, pops, cond, result, time.time() - t0)
        entries.append(entry)
        r = {x["name"]: x for x in entry["readouts"]}
        hits = ", ".join(f"{n} {r[n]['spikes']}" for n in PRIMARY if r[n]["spikes"]) or "silent"
        print(f"{time.time() - t0:.0f}s  {hits} ({entry['network']['active_neurons']} active)")

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partial_run": bool(args.only),
        "only": args.only,
        "search": {**search, "mapped": ctx["mapped"],
                   "note": ("Literal names foxglove/bluebell/brake/walk were searched "
                            "in every column of both annotation releases. The mapped "
                            "FlyWire types come from FlyBase/VFB (see per-type source). "
                            "FG=CB0890 (FBbt:00051882), BB=DNg60=DNge195 (630-era), "
                            "BRK proxy=AN19A018 (FBbt:00053379 subtype).")},
        "source": {
            "model": "Shiu et al. (2024) FlyWire 630 LIF model",
            "model_dir": str(ctx["model_dir"]),
            "connectivity": ec.CONNECTIVITY_FILE,
            "annotations_783": str(Path(args.annotations)),
            "annotations_630era": str(Path(args.annotations_630)),
            "engine": ("stimulate_dn_test.py LIF loop generalised to multiple drive "
                       "populations (simulate_multi here); per-population fixed-seed "
                       "Poisson streams, forward train identical across conditions"),
            "note": "1 trial x 1 s per condition, full 127,400-neuron network.",
        },
        "parameters": {
            "duration_s": DURATION_S, "dt_ms": DT_MS, "seed": SEED,
            "forward_hz": FORWARD_HZ, "haltoff_hz": HALTOFF_HZ, "direct_hz": DIRECT_HZ,
            "v_rest_mv": ec.V_REST_MV, "v_threshold_mv": ec.V_THRESH_MV,
            "tau_membrane_ms": ec.T_MEMBRANE_MS, "tau_synapse_ms": ec.TAU_MS,
            "t_refractory_ms": ec.T_REFRACTORY_MS, "synaptic_delay_ms": ec.T_DELAY_MS,
            "w_syn_mv": ec.W_SYN_MV, "poisson_weight_mv": ec.W_SYN_MV * ec.F_POI,
            "response_min_spikes": MIN_SPIKES,
            "pop_seed_offsets": POP_SEED_OFFSET,
        },
        "readouts": [dict(name=r["name"], root_id=r["root_id"], family=r["family"],
                          primary=bool(r["primary"]), annotation=r["annotation"])
                     for r in READOUTS],
        "forward_drive": dict(
            pop="sad084", cell_type="SAD084", n_neurons=int(pops["sad084"]["indices"].size),
            root_ids=pops["sad084"]["root_ids"],
            note=("Chosen from stimulate_steering_test.py results: SAD084 100 Hz alone "
                  "gave oDN1_R 62, oDN1_L 48, DNa02_R 24, DNa02_L 30 spikes in 1 s "
                  "(dn_steering_stimulation.json). The forward-only baseline in this "
                  "run (fwd_sad084) must reproduce that, because sad084 uses seed "
                  "SEED with the same per-step call pattern.")),
        "walkoff_populations": walkoff_conn,
        "populations": {
            k: dict(label=p["label"], cell_types=p["cell_types"],
                    n_neurons=len(p["root_ids"]), root_ids=p["root_ids"],
                    sides=p["sides"], note=p["note"])
            for k, p in pops.items()
        },
        "conditions": entries,
        "limitations": [
            "Single trial per condition: Poisson trains are seed-fixed, so there is "
            "no trial-to-trial error bar; suppression percentages are point estimates.",
            "Driving a whole type at a fixed 100 Hz is not the natural stimulus; a "
            "2-neuron GABAergic pair at 100 Hz each is the Sapkal optogenetic regime "
            "approximated in this model's Poisson terms.",
            "BRK is only a proxy (AN19A018 right neuron, n=1): the six BRK somata are "
            "in the VNC, outside this brain-only reconstruction, and the 630 neuron "
            "has no confirmed BRK identity and no direct synapses onto oDN1/DNa.",
            "Specificity readouts GF/aDN/MN9 are silent under the forward drive, so "
            "'not inhibiting everything' can only be checked as 'not exciting them' "
            "plus DNa02 retention; a full specificity test would need baseline "
            "activity in those families too.",
            "The direct-DN regime injects 68.75 mV Poisson events into v, which "
            "largely overrides synaptic (g-mediated) inhibition; direct_dn_fg is "
            "expected to show little suppression for drive-regime reasons.",
            "Silence or suppression here means this 630 reconstruction, not the fly. "
            "Sapkal et al. also model FG/BB acting on BDN2, which is not a readout here.",
        ],
    }
    doc["summary"] = summarise(doc)
    doc["verdict"] = doc["summary"]["verdict"]
    if args.only:
        doc["verdict"] = dict(doc["verdict"])
        doc["verdict"]["reason"] = (f"PARTIAL RUN (--only {args.only}); this verdict only "
                                    f"covers the conditions that ran. " + doc["verdict"]["reason"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    print_table(doc)
    v = doc["verdict"]
    print(f"\nverdict: {v['code']} - {v['reason']}")
    print(f"\nWrote {out_path}  ({time.time() - t_start:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
