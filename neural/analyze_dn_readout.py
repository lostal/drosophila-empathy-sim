#!/usr/bin/env python3
"""Analyse the viability of the Eon-style descending-neuron (DN) readout in the
Shiu et al. (2024) FlyWire 630 leaky integrate-and-fire model.

The script does not run the 127,400-neuron model.  It uses existing traces:
  * results/mn9_10s/mn9_10s_100Hz.parquet   (1 trial x 10 s, all spikes)
  * results/example/sugarR_100Hz.parquet    (30 trials x 1 s, all spikes)

It answers four questions:
  1. Are the target DNs present in the 630 model?
  2. Do they appear in the 10 s sugar trace?
  3. Do they show structured activity, or are they silent?
  4. What would be needed to drive the giant fibre (GF) escape pathway?

Annotations are the official FlyWire 783 release from the FlyConnectome group
(Schlegel et al. 2024; Berg et al. 2026).  The 630 release (v1.1.0) is used only
as a cross-check for the model-era cell-type names.  The unreliable
erojasoficial-byte/fly-brain TSV is not used.

Download the annotations (31.7 MB, v3.2.0):
  curl -L -o supp1.tsv https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv

Download the 630-era cross-check (21.7 MB, v1.1.0):
  curl -L -o supp1_v110.tsv https://raw.githubusercontent.com/flyconnectome/flywire_annotations/df6bb136f5b3d91c3992df4e8de2642329e2a384/supplemental_files/Supplemental_file1_annotations.tsv

Examples:
  py -3 neural/analyze_dn_readout.py
  py -3 neural/analyze_dn_readout.py --subcircuit
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Defaults (this lab machine).  Override with the CLI flags.
# ---------------------------------------------------------------------------
DEFAULT_MODEL_DIR = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\shiu\Drosophila_brain_model"
)
DEFAULT_ANNOTATIONS = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\flywire_annotations\supp1.tsv"
)
DEFAULT_ANNOTATIONS_630 = Path(
    r"C:\Users\alvar\AppData\Local\Temp\opencode\flywire_annotations\supp1_v110.tsv"
)
DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "dn_readout.json"

ANNOTATION_783_URL = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/"
    "supplemental_files/Supplemental_file1_neuron_annotations.tsv"
)
ANNOTATION_630_URL = (
    "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/"
    "df6bb136f5b3d91c3992df4e8de2642329e2a384/"
    "supplemental_files/Supplemental_file1_annotations.tsv"
)

TRACE_DURATION_S = 10.0
EXAMPLE_TRIALS = 30
EXAMPLE_TRIAL_S = 1.0
SUBCIRCUIT_SEED = 20261209

# 21 labellar sugar GRNs used by the Shiu et al. example (right hemisphere).
SUGAR_GRNS = [
    720575940624963786,
    720575940630233916,
    720575940637568838,
    720575940638202345,
    720575940617000768,
    720575940630797113,
    720575940632889389,
    720575940621754367,
    720575940621502051,
    720575940640649691,
    720575940639332736,
    720575940616885538,
    720575940639198653,
    720575940620900446,
    720575940617937543,
    720575940632425919,
    720575940633143833,
    720575940612670570,
    720575940628853239,
    720575940629176663,
    720575940611875570,
]

# ---------------------------------------------------------------------------
# Targets.  "eon_type" is the name used by the Eon Systems mapping.  The
# FlyWire 783 cell_type and the 630-era cell_type are kept explicitly because
# several DNs were renamed between releases.
#
# DNa01 is ambiguous: the 783 cell_type DNa01 pair is mirrored by hemibrain
# VES006, while the 783 DNae001 pair matches hemibrain DNa01.  Both candidate
# pairs are included and the ambiguity is recorded in the notes.
# ---------------------------------------------------------------------------
TARGETS = [
    # --- DNa01: FlyWire 783 cell_type DNa01 (hemibrain VES006) -------------
    dict(eon_type="DNa01", group="turning", role="turn", is_dn=True,
         root_id=720575940644438551,
         flywire_type_783="DNa01", flywire_type_630="DNa01",
         note="FlyWire DNa01 (hemibrain VES006); 3 spikes in 30x1 s, 0 in 10 s"),
    dict(eon_type="DNa01", group="turning", role="turn", is_dn=True,
         root_id=720575940627787609,
         flywire_type_783="DNa01", flywire_type_630=None,
         note="783-only DNa01; absent from the 630 model"),
    # --- DNa01: hemibrain DNa01 match (FlyWire DNae001 / DNae003) ----------
    dict(eon_type="DNa01", group="turning", role="turn", is_dn=True,
         root_id=720575940618167579,
         flywire_type_783="DNae001", flywire_type_630="DNae003",
         note="hemibrain DNa01 match (FlyWire DNae001; 630 DNae003)"),
    dict(eon_type="DNa01", group="turning", role="turn", is_dn=True,
         root_id=720575940626328707,
         flywire_type_783="DNae001", flywire_type_630="DNae003",
         note="hemibrain DNa01 match (FlyWire DNae001; 630 DNae003)"),
    # --- DNa02 -------------------------------------------------------------
    dict(eon_type="DNa02", group="turning", role="turn", is_dn=True,
         root_id=720575940604737708,
         flywire_type_783="DNa02", flywire_type_630=None,
         note="right DNa02; 630 cell_type empty, hemibrain match DNa02"),
    dict(eon_type="DNa02", group="turning", role="turn", is_dn=True,
         root_id=720575940629327659,
         flywire_type_783="DNa02", flywire_type_630=None,
         note="left DNa02; 630 cell_type empty, hemibrain match DNa02"),
    # --- oDN1 = DNg97 (630 DNge159) ---------------------------------------
    dict(eon_type="oDN1", group="forward", role="forward walking", is_dn=True,
         root_id=720575940620300308,
         flywire_type_783="DNg97", flywire_type_630="DNge159",
         note="oDN1 = DNg97 (FlyBase FBbt:20007470); 630 name DNge159"),
    dict(eon_type="oDN1", group="forward", role="forward walking", is_dn=True,
         root_id=720575940626730883,
         flywire_type_783="DNg97", flywire_type_630="DNge159",
         note="oDN1 = DNg97 (FlyBase FBbt:20007470); 630 name DNge159"),
    # --- GF = DNp01 --------------------------------------------------------
    dict(eon_type="GF", group="escape", role="escape (giant fibre)", is_dn=True,
         root_id=720575940632499757,
         flywire_type_783="DNp01", flywire_type_630="DNp01",
         note="GF = DNp01 (hemibrain Giant Fiber); not in the Unity subcircuit"),
    dict(eon_type="GF", group="escape", role="escape (giant fibre)", is_dn=True,
         root_id=720575940622838154,
         flywire_type_783="DNp01", flywire_type_630="DNp01",
         note="GF = DNp01 (hemibrain Giant Fiber); not in the Unity subcircuit"),
    # --- MN9: positive control, not a DN ----------------------------------
    dict(eon_type="MN9", group="feeding", role="feeding (positive control)",
         is_dn=False, root_id=720575940660219265,
         flywire_type_783="CB0701", flywire_type_630="CB0701",
         note="right MN9 / CB0701; model readout neuron"),
    dict(eon_type="MN9", group="feeding", role="feeding (positive control)",
         is_dn=False, root_id=720575940645521262,
         flywire_type_783=None, flywire_type_630="CB0701",
         note="left MN9 in 630; 783 uses root 720575940618238523 (not in 630)"),
    # --- aDN1 = DNg62 (630 DNge197) ---------------------------------------
    dict(eon_type="aDN1", group="grooming", role="antennal grooming", is_dn=True,
         root_id=720575940616185531,
         flywire_type_783="DNg62", flywire_type_630="DNge197",
         note="aDN1 = DNg62 (Hampel/Seeds); 630 name DNge197"),
    dict(eon_type="aDN1", group="grooming", role="antennal grooming", is_dn=True,
         root_id=720575940624319124,
         flywire_type_783="DNg62", flywire_type_630="DNge197",
         note="aDN1 = DNg62 (Hampel/Seeds); 630 name DNge197"),
    # --- aDN2 = DNge078 ----------------------------------------------------
    dict(eon_type="aDN2", group="grooming", role="antennal grooming", is_dn=True,
         root_id=720575940636308075,
         flywire_type_783="DNge078", flywire_type_630=None,
         note="783-only left aDN2; absent from the 630 model"),
    dict(eon_type="aDN2", group="grooming", role="antennal grooming", is_dn=True,
         root_id=720575940629806974,
         flywire_type_783="DNge078", flywire_type_630="DNge078",
         note="right aDN2"),
]

# Grooming-related DNs that are not the canonical aDN1/aDN2 pair (Guo et al.
# 2022).  They are summarised, not listed row by row, to keep the table short.
GROOMING_RELATED = {
    "DNg11": [
        720575940609366648, 720575940631090402, 720575940618827910,
        720575940621817326, 720575940625573653, 720575940644740256,
    ],
    "DNg12_a": [
        720575940625872688, 720575940615958203, 720575940631987364,
        720575940624394498, 720575940642926702, 720575940619751872,
        720575940611939290, 720575940617074393,
    ],
    "DNg12_b": [
        720575940626834698, 720575940625253649, 720575940620149836,
        720575940621640885, 720575940617390641, 720575940628241628,
        720575940638810677, 720575940608960722, 720575940632698541,
        720575940611700520, 720575940617993607, 720575940618147520,
        720575940618762605, 720575940619524852, 720575940625422609,
        720575940615623051, 720575940631518582, 720575940631108559,
    ],
}

CONNECTIVITY_COLUMNS = [
    "Presynaptic_Index",
    "Postsynaptic_Index",
    "Connectivity",
    "Excitatory",
    "Excitatory x Connectivity",
]


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def load_annotations(path: Path) -> pd.DataFrame:
    """Load the official FlyWire annotation TSV, indexed by root_id."""
    df = pd.read_csv(
        path,
        sep="\t",
        low_memory=False,
        usecols=["root_id", "super_class", "cell_class", "cell_type",
                 "hemibrain_type", "side", "top_nt"],
    )
    df = df.drop_duplicates("root_id").set_index("root_id")
    return df


def load_completeness(path: Path) -> np.ndarray:
    """Return the root ids in row order (the order is the connectivity index)."""
    return pd.read_csv(path, index_col=0).index.to_numpy(dtype=np.int64)


def annotation_row(ann: pd.DataFrame | None, root_id: int) -> dict | None:
    if ann is None or root_id not in ann.index:
        return None
    row = ann.loc[root_id]
    return {
        "cell_type": None if pd.isna(row["cell_type"]) else str(row["cell_type"]),
        "hemibrain_type": None if pd.isna(row["hemibrain_type"]) else str(row["hemibrain_type"]),
        "super_class": None if pd.isna(row["super_class"]) else str(row["super_class"]),
        "side": None if pd.isna(row["side"]) else str(row["side"]),
        "top_nt": None if pd.isna(row["top_nt"]) else str(row["top_nt"]),
    }


# ---------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------
def load_target_connectivity(model_dir: Path, target_idx: list[int]):
    """Load only the rows that touch a target, in both directions."""
    path = model_dir / "2023_03_23_connectivity_630_final.parquet"
    incoming = pq.read_table(
        path,
        columns=CONNECTIVITY_COLUMNS,
        filters=[("Postsynaptic_Index", "in", target_idx)],
    ).to_pandas()
    outgoing = pq.read_table(
        path,
        columns=CONNECTIVITY_COLUMNS,
        filters=[("Presynaptic_Index", "in", target_idx)],
    ).to_pandas()
    return incoming, outgoing


def connectivity_stats(pin: pd.DataFrame, active_idx: list[int],
                       i2id: dict[int, int], ann: pd.DataFrame | None) -> dict:
    """Synapse counts, signed input, active-set input and top partners."""
    if pin.empty:
        return {
            "in_synapses": 0,
            "in_excitatory_synapses": 0,
            "in_inhibitory_synapses": 0,
            "in_net_signed": 0,
            "in_from_active_synapses": 0,
            "in_from_active_net_signed": 0,
            "fraction_in_from_active": None,
            "annotation_coverage": None,
            "top_presynaptic": [],
            "top_visual_inputs": [],
        }

    exc = pin[pin["Excitatory"] == 1]
    inh = pin[pin["Excitatory"] == -1]
    active = pin[pin["Presynaptic_Index"].isin(active_idx)]

    in_syn = int(pin["Connectivity"].sum())
    active_syn = int(active["Connectivity"].sum())

    # Annotation coverage over all presynaptic partners (630-only ids have no
    # row in the 783 annotation file).
    grouped = (
        pin.groupby("Presynaptic_Index")
        .agg(synapses=("Connectivity", "sum"),
             net_signed=("Excitatory x Connectivity", "sum"))
        .sort_values("synapses", ascending=False)
    )
    matched = 0
    top = []
    visual = []
    for pre, row in grouped.iterrows():
        root_id = i2id.get(int(pre))
        meta = annotation_row(ann, root_id) if root_id is not None else None
        if meta is not None:
            matched += int(row["synapses"])
        payload = {
            "root_id": root_id,
            "cell_type": meta["cell_type"] if meta else None,
            "super_class": meta["super_class"] if meta else None,
            "synapses": int(row["synapses"]),
            "net_signed": int(row["net_signed"]),
        }
        if len(top) < 10:
            top.append(payload)
        if (meta is not None and meta["super_class"] == "visual_projection"
                and len(visual) < 10):
            visual.append(payload)

    return {
        "in_synapses": in_syn,
        "in_excitatory_synapses": int(exc["Connectivity"].sum()),
        "in_inhibitory_synapses": int(inh["Connectivity"].sum()),
        "in_net_signed": int(pin["Excitatory x Connectivity"].sum()),
        "in_from_active_synapses": active_syn,
        "in_from_active_net_signed": int(active["Excitatory x Connectivity"].sum()),
        "fraction_in_from_active": active_syn / in_syn if in_syn else None,
        "annotation_coverage": matched / in_syn if in_syn else None,
        "top_presynaptic": top,
        "top_visual_inputs": visual,
    }


# ---------------------------------------------------------------------------
# Subcircuit check (optional, slow)
# ---------------------------------------------------------------------------
def run_subcircuit_check(model_dir: Path, targets: list[dict]) -> dict:
    """Run the 3,536-neuron Unity subcircuit for 1 trial x 10 s at 100/150 Hz.

    This is not the 127,400-neuron model.  It is the reduced circuit used by
    the Unity build, extracted deterministically by neural/extract_circuit.py.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import extract_circuit as ec  # noqa: E402

    circuit = ec.extract(model_dir)
    flywire_ids = circuit["flywire_ids"]
    local = {int(v): i for i, v in enumerate(flywire_ids)}

    runs = []
    for drive_hz in (100.0, 150.0):
        result = ec.simulate(
            circuit["pre"],
            circuit["post"],
            circuit["weight"],
            circuit["seed_local"],
            circuit["mn9_local"],
            flywire_ids.size,
            duration_s=TRACE_DURATION_S,
            drive_hz=drive_hz,
            seed=SUBCIRCUIT_SEED,
        )
        counts = result["spike_counts"]
        target_rows = []
        for t in targets:
            idx = local.get(t["root_id"])
            target_rows.append({
                "eon_type": t["eon_type"],
                "root_id": t["root_id"],
                "in_subcircuit": idx is not None,
                "spikes_10s": int(counts[idx]) if idx is not None else None,
                "rate_hz": float(counts[idx]) / TRACE_DURATION_S if idx is not None else None,
            })
        runs.append({
            "drive_hz": drive_hz,
            "duration_s": TRACE_DURATION_S,
            "seed": SUBCIRCUIT_SEED,
            "n_neurons": int(flywire_ids.size),
            "n_synapses": int(circuit["weight"].size),
            "active_neurons": int((counts > 0).sum()),
            "total_spikes": int(counts.sum()),
            "mn9_hz": float(counts[circuit["mn9_local"]]) / TRACE_DURATION_S,
            "targets": target_rows,
        })

    return {
        "description": (
            "3,536-neuron sugar->MN9 subcircuit used by the Unity build; "
            "1 trial x 10 s at 100 and 150 Hz, seed 20261209"
        ),
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def analyse(args: argparse.Namespace) -> dict:
    model_dir = Path(args.model_dir)
    trace_path = Path(args.trace)
    example_path = Path(args.example_trace)
    out_path = Path(args.out)

    ann = load_annotations(Path(args.annotations))
    ann630 = (
        load_annotations(Path(args.annotations_630))
        if args.annotations_630 and Path(args.annotations_630).exists()
        else None
    )
    ids630 = load_completeness(model_dir / "2023_03_23_completeness_630_final.csv")
    ids783 = load_completeness(model_dir / "Completeness_783.csv")
    s630 = set(int(x) for x in ids630)
    s783 = set(int(x) for x in ids783)
    id2i = {int(v): i for i, v in enumerate(ids630)}
    i2id = {i: int(v) for i, v in enumerate(ids630)}

    trace = pd.read_parquet(trace_path)
    counts = trace.groupby("flywire_id").size()
    first = trace.groupby("flywire_id")["t"].min()
    last = trace.groupby("flywire_id")["t"].max()
    active_ids = set(int(x) for x in counts.index)
    active_idx = [id2i[i] for i in active_ids if i in id2i]

    example = pd.read_parquet(example_path, columns=["trial", "flywire_id"])
    example_counts = example.groupby("flywire_id").size()

    target_idx = [id2i[t["root_id"]] for t in TARGETS if t["root_id"] in id2i]
    con_in, con_out = load_target_connectivity(model_dir, target_idx)

    rows = []
    for t in TARGETS:
        root_id = t["root_id"]
        in630 = root_id in s630
        in783 = root_id in s783
        spk10 = int(counts.get(root_id, 0))
        spk30 = int(example_counts.get(root_id, 0))
        row = {
            "eon_type": t["eon_type"],
            "group": t["group"],
            "role": t["role"],
            "is_dn": bool(t["is_dn"]),
            "root_id": root_id,
            "in_630": in630,
            "in_783": in783,
            "annotation_783": annotation_row(ann, root_id),
            "annotation_630": annotation_row(ann630, root_id),
            "flywire_type_783": t.get("flywire_type_783"),
            "flywire_type_630": t.get("flywire_type_630"),
            "spikes_10s": spk10,
            "rate_hz_10s": spk10 / TRACE_DURATION_S,
            "first_spike_s": float(first[root_id]) if spk10 else None,
            "last_spike_s": float(last[root_id]) if spk10 else None,
            "spikes_30x1s": spk30,
            "rate_hz_30x1s": spk30 / (EXAMPLE_TRIALS * EXAMPLE_TRIAL_S),
            "note": t.get("note", ""),
        }
        if in630:
            idx = id2i[root_id]
            pin = con_in[con_in["Postsynaptic_Index"] == idx]
            pout = con_out[con_out["Presynaptic_Index"] == idx]
            row["connectivity"] = connectivity_stats(pin, active_idx, i2id, ann)
            row["connectivity"]["out_synapses"] = int(pout["Connectivity"].sum())
        else:
            row["connectivity"] = None
        rows.append(row)

    # Trace-level context.
    n_neurons = len(s630)
    n_spikes = int(len(trace))
    n_active = int(len(counts))
    active_rates = counts / TRACE_DURATION_S
    sugar_rates = (counts.reindex(SUGAR_GRNS).dropna() / TRACE_DURATION_S)
    trace_summary = {
        "path": str(trace_path),
        "exp_name": sorted(str(x) for x in trace["exp_name"].unique()),
        "duration_s": TRACE_DURATION_S,
        "n_neurons_in_630": n_neurons,
        "n_spikes": n_spikes,
        "n_active_neurons": n_active,
        "n_active_in_630": len(active_idx),
        "fraction_active": n_active / n_neurons,
        "network_mean_rate_hz": n_spikes / (n_neurons * TRACE_DURATION_S),
        "active_mean_rate_hz": float(active_rates.mean()),
        "active_median_rate_hz": float(active_rates.median()),
        "active_max_rate_hz": float(active_rates.max()),
        "n_sugar_grns": len(SUGAR_GRNS),
        "n_sugar_grns_active": int(sugar_rates.size),
        "sugar_grn_mean_rate_hz": float(sugar_rates.mean()) if sugar_rates.size else None,
        "sugar_grn_min_rate_hz": float(sugar_rates.min()) if sugar_rates.size else None,
        "sugar_grn_max_rate_hz": float(sugar_rates.max()) if sugar_rates.size else None,
        "example_path": str(example_path),
        "example_trials": EXAMPLE_TRIALS,
        "example_trial_s": EXAMPLE_TRIAL_S,
    }

    # Grooming-related summary.
    grooming_related = {}
    for name, ids in GROOMING_RELATED.items():
        present = [i for i in ids if i in s630]
        grooming_related[name] = {
            "n_ids": len(ids),
            "n_in_630": len(present),
            "spikes_10s": int(sum(int(counts.get(i, 0)) for i in ids)),
            "n_active_10s": int(sum(1 for i in ids if int(counts.get(i, 0)) > 0)),
        }

    # Summary and verdict.
    dn_rows = [r for r in rows if r["is_dn"]]
    dn_present = [r for r in dn_rows if r["in_630"]]
    dn_active = [r for r in dn_present if r["spikes_10s"] > 0]
    mn9_rows = [r for r in rows if r["eon_type"] == "MN9"]
    dn_types = sorted({r["eon_type"] for r in dn_rows})
    presence_fraction = len(dn_present) / len(dn_rows) if dn_rows else 1.0

    if presence_fraction < 0.5:
        verdict = "NO-GO"
        verdict_reason = (
            f"Only {len(dn_present)}/{len(dn_rows)} DN neurons are present in the "
            "630 model (< 50%)."
        )
    elif not dn_active:
        verdict = "NO-GO"
        verdict_reason = (
            f"All {len(dn_present)} DN neurons present in the 630 model are silent "
            "in the 10 s sugar trace (0 spikes)."
        )
    elif len(dn_active) < len(dn_present):
        verdict = "PARTIAL"
        verdict_reason = (
            f"{len(dn_active)}/{len(dn_present)} DN neurons present in the 630 model "
            "are active in the 10 s sugar trace."
        )
    else:
        verdict = "GO"
        verdict_reason = (
            f"All {len(dn_present)} DN neurons present in the 630 model are active "
            "in the 10 s sugar trace."
        )

    summary = {
        "target_types": len(dn_types) + (1 if mn9_rows else 0),
        "dn_types": dn_types,
        "n_dn_types": len(dn_types),
        "n_dn_neurons_total": len(dn_rows),
        "n_dn_neurons_in_630": len(dn_present),
        "n_dn_neurons_active_10s": len(dn_active),
        "dn_types_with_any_spike_10s": sorted({r["eon_type"] for r in dn_active}),
        "n_dn_neurons_in_630_with_zero_spikes": len(dn_present) - len(dn_active),
        "mn9_spikes_10s": int(sum(r["spikes_10s"] for r in mn9_rows)),
        "mn9_rates_hz_10s": [r["rate_hz_10s"] for r in mn9_rows],
        "presence_fraction": presence_fraction,
        "presence_criterion": (
            f"{len(dn_present)}/{len(dn_rows)} DN neurons present in 630 "
            f"({100 * presence_fraction:.1f}%)"
        ),
        "activity_criterion": (
            f"{len(dn_active)}/{len(dn_present)} present DN neurons active in 10 s"
        ),
        "verdict": verdict,
        "verdict_reason": verdict_reason,
    }

    doc = {
        "schema": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "annotations_783": {
                "path": str(Path(args.annotations)),
                "url": ANNOTATION_783_URL,
                "release": "FlyWire 783 / flywire_annotations v3.2.0 (main)",
                "note": (
                    "Official FlyConnectome annotation release (Schlegel et al. 2024; "
                    "Berg et al. 2026). Direct CAVE queries need a FlyWire token; "
                    "the public info endpoint redirects to Google sign-in. The "
                    "unreliable erojasoficial-byte/fly-brain TSV was not used."
                ),
            },
            "annotations_630": (
                {
                    "path": str(Path(args.annotations_630)),
                    "url": ANNOTATION_630_URL,
                    "release": "FlyWire 630 / flywire_annotations v1.1.0",
                    "note": "Cross-check of the model-era cell-type names only.",
                }
                if ann630 is not None
                else None
            ),
            "model_630": {
                "path": str(model_dir),
                "n_neurons": n_neurons,
                "connectivity": "2023_03_23_connectivity_630_final.parquet",
            },
            "trace": str(trace_path),
            "example_trace": str(example_path),
        },
        "trace_summary": trace_summary,
        "targets": rows,
        "grooming_related": grooming_related,
        "summary": summary,
        "verdict": {
            "code": verdict,
            "reason": verdict_reason,
            "presence_criterion": summary["presence_criterion"],
            "activity_criterion": summary["activity_criterion"],
        },
        "next_steps": {
            "do_not_build": (
                "Do not build a turning/forward/escape/grooming readout on the "
                "sugar-only circuit. Only MN9 (feeding) is neurally driven."
            ),
            "grooming": (
                "Minimal test (1 trial x 1 s, not run here): stimulate the JONs or "
                "SAD093/aBN1 at 100-200 Hz and read DNg62/aDN1 and DNge078/aDN2. "
                "SAD093->aDN1 has 78 synapses and SAD093->aDN2 has 106 synapses, "
                "so this is the most promising next experiment."
            ),
            "escape": (
                "GF/DNp01 is silent under sugar and is absent from the 3,536-neuron "
                "Unity subcircuit. The model has no looming stimulus. Minimal test "
                "(1 trial x 1 s): stimulate LC4 + LPLC2 (the annotated visual inputs "
                "to GF; ~16 synapses each) at 100-200 Hz and read DNp01; if silent, "
                "stimulate DNp01 directly at 100-150 Hz to validate the readout."
            ),
            "turning_forward": (
                "DNa01/DNa02/oDN1 are present but silent and receive little input "
                "from the sugar-activated population (mostly net inhibitory). They "
                "need their natural drive or direct 100-150 Hz stimulation before a "
                "readout is meaningful."
            ),
            "simulation_budget": (
                "No 127,400-neuron simulation was run. The only new simulation is "
                "the 3,536-neuron Unity subcircuit: 2 x (1 trial x 10 s). Do not run "
                "30 trials until a single-trial stimulation test makes a DN spike."
            ),
        },
    }

    if args.subcircuit:
        print("\nRunning subcircuit check (3,536 neurons, 2 x 10 s) ...")
        doc["subcircuit"] = run_subcircuit_check(model_dir, TARGETS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def print_table(doc: dict) -> None:
    print(f"\n{'type':6s} {'root_id':>18s} {'630':>4s} {'spk10':>6s} "
          f"{'Hz10':>7s} {'first':>7s} {'last':>7s}  note")
    for r in doc["targets"]:
        first = f"{r['first_spike_s']:.3f}" if r["first_spike_s"] is not None else "-"
        last = f"{r['last_spike_s']:.3f}" if r["last_spike_s"] is not None else "-"
        print(f"{r['eon_type']:6s} {r['root_id']:18d} "
              f"{'yes' if r['in_630'] else 'no':>4s} {r['spikes_10s']:6d} "
              f"{r['rate_hz_10s']:7.1f} {first:>7s} {last:>7s}  {r['note']}")

    s = doc["summary"]
    print(f"\nDN types: {', '.join(s['dn_types'])}")
    print(f"DN neurons in 630: {s['n_dn_neurons_in_630']}/{s['n_dn_neurons_total']}")
    print(f"DN neurons active in 10 s: {s['n_dn_neurons_active_10s']}")
    print(f"MN9 spikes in 10 s: {s['mn9_spikes_10s']} "
          f"(rates {', '.join(f'{x:.1f}' for x in s['mn9_rates_hz_10s'])} Hz)")
    print(f"Verdict: {s['verdict']} - {s['verdict_reason']}")

    if "subcircuit" in doc:
        for run in doc["subcircuit"]["runs"]:
            active_dn = sum(
                1 for t in run["targets"]
                if t["in_subcircuit"] and t["spikes_10s"] > 0
                and t["eon_type"] != "MN9"
            )
            present_dn = sum(
                1 for t in run["targets"]
                if t["in_subcircuit"] and t["eon_type"] != "MN9"
            )
            print(f"Subcircuit {run['drive_hz']:.0f} Hz: active "
                  f"{run['active_neurons']}/{run['n_neurons']}, "
                  f"MN9 {run['mn9_hz']:.1f} Hz, DN active {active_dn}/{present_dn}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    parser.add_argument("--annotations-630", default=str(DEFAULT_ANNOTATIONS_630))
    parser.add_argument("--trace", default=str(DEFAULT_MODEL_DIR / "results/mn9_10s/mn9_10s_100Hz.parquet"))
    parser.add_argument("--example-trace", default=str(DEFAULT_MODEL_DIR / "results/example/sugarR_100Hz.parquet"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument(
        "--subcircuit",
        action="store_true",
        help="also run the 3,536-neuron Unity subcircuit at 100/150 Hz (slow)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not Path(args.annotations).exists():
        print(f"ERROR: annotations not found: {args.annotations}", file=sys.stderr)
        print(f"Download: {ANNOTATION_783_URL}", file=sys.stderr)
        return 2
    doc = analyse(args)
    print_table(doc)
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
