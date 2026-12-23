"""T3: Stage selection, pairwise R_s tables, holdout branch selection, held-out frame mask, and registration constants."""

from __future__ import annotations

import itertools
import importlib.metadata
import platform
from pathlib import Path
from typing import Any

import matplotlib
import nibabel
import numpy as np
import pandas as pd
import scipy
import yaml

from embryo4d.audit.flags import compute_embryo_last_frames, flag_division_events
from embryo4d.manifest import get_git_info, sha256_file
from embryo4d.registration.affine import CELL_COUNT_BINS

STAGES_MIN: tuple[int, ...] = tuple(range(10, 210, 10))  # {10, 20, ..., 200}
STAGE_GROUPS: dict[str, tuple[int, ...]] = {
    "early": (10, 20, 30, 40, 50, 60),
    "mid": (70, 80, 90, 100, 110, 120, 130),
    "late": (140, 150, 160, 170, 180, 190, 200),
}
FRAME_TOL_MIN: float = 0.7

DELTA_PRIMARY: float = 0.25
DELTA_SENSITIVITY: tuple[float, ...] = (0.10, 0.50)
GUARDRAIL_MAX_STAGE_MEDIAN_EXCESS: float = 0.40
B1_MISSING_PENALTY_MULTIPLIER: float = 4.0
B1_COVERAGE_THRESHOLD: float = 0.95
B1_UNMATCHED_PREFIX = "__b1_unmatched__"


def b1_missing_penalty(r_s: float) -> float:
    """Return the squared per-cell B1 penalty `4 * R_s^2` in squared-µm units."""
    value = float(r_s)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"R_s must be finite and positive for B1 missing-cell penalty, got {r_s!r}")
    return float(B1_MISSING_PENALTY_MULTIPLIER * value * value)

CONTACT_THRESHOLD_PRIMARY_UM2: float = 1.0
CONTACT_THRESHOLD_SENSITIVITY_UM2: tuple[float, ...] = (0.5, 2.0)
DB_GRID_UM: tuple[float, ...] = tuple(round(4.0 + 0.5 * i, 1) for i in range(43))  # 4.0..25.0 step 0.5
DELAUNAY_QHULL_OPTIONS: str = "QJ"

P3_KNN_K: int = 6
L1_KNN_K: int = 10
M_DEFAULT: int = 32
M_REFERENCE_R: int = 16

HOLM_ALPHA: float = 0.05
BOOTSTRAP_RESAMPLES: int = 10000
POWER_SIMULATIONS: int = 2000

DEFAULT_SEEDS: dict[str, int] = {
    "holdout_branch_selection": 20261124,
    "b1_anonymization_base": 20261125,
    "sampling_base": 20261126,
    "bootstrap": 20261127,
    "power_simulation": 20261128,
}

# Holdout strata per T3 [审查新增: MS+3]
HOLDOUT_STRATA: tuple[tuple[str, str, int], ...] = (
    ("ABal", "ABal", 7),  # AB + 5 letters under ABal
    ("ABar", "ABar", 7),  # AB + 5 letters under ABar
    ("ABpl", "ABpl", 7),  # AB + 5 letters under ABpl
    ("ABpr", "ABpr", 7),  # AB + 5 letters under ABpr
    ("MS", "MS", 5),      # MS + 3 letters [审查新增]
    ("C", "C", 3),        # C + 2 letters
    ("E", "E", 2),        # E + 1 letter
    ("D", "D", 2),        # D + 1 letter
)


def make_sample_seeds(base_seed: int, fold_idx: int, generator_idx: int, n_samples: int) -> list[int]:
    """Deterministic per-sample integer seeds registered for `(fold_idx, generator_idx, m)`."""
    ss = np.random.SeedSequence([int(base_seed), int(fold_idx), int(generator_idx)])
    children = ss.spawn(int(n_samples))
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in children]


def select_eval_frames(
    traj_df: pd.DataFrame,
    stages: tuple[int, ...] = STAGES_MIN,
    tol_min: float = FRAME_TOL_MIN,
) -> pd.DataFrame:
    """Select the unique evaluation frame per `(embryo, stage)` closest to `stage` within `tol_min`.

    Tie-breaking per §2.2: if two frames are equally close to `stage`, select the smaller frame number.
    """
    rows: list[dict[str, Any]] = []
    for emb, grp in traj_df.groupby("embryo", sort=True):
        ft = grp.groupby("frame", sort=True)["t_min"].first()
        n_by_f = grp.groupby("frame", sort=True)["cell"].count()
        frames_arr = ft.index.to_numpy(dtype=np.int64)
        times_arr = ft.to_numpy(dtype=np.float64)
        for s in stages:
            diffs = np.abs(times_arr - float(s))
            min_diff = float(np.min(diffs))
            if min_diff > float(tol_min) + 1e-12:
                raise ValueError(
                    f"{emb} stage {s} min: nearest frame exceeds tolerance {tol_min} min (diff={min_diff:.4f})"
                )
            # Smallest frame number among ties within floating tolerance
            tie_idx = np.where(np.isclose(diffs, min_diff, rtol=0.0, atol=1e-12))[0]
            best_i = int(tie_idx[0])  # frames_arr is strictly sorted ascending
            best_f = int(frames_arr[best_i])
            best_t = float(times_arr[best_i])
            rows.append(
                {
                    "embryo": str(emb),
                    "stage_min": int(s),
                    "frame": best_f,
                    "t_min": best_t,
                    "abs_dt_min": float(abs(best_t - float(s))),
                    "n_cells": int(n_by_f.loc[best_f]),
                }
            )
    return pd.DataFrame(rows)


def compute_rs_tables(
    traj_df: pd.DataFrame,
    eval_frames_df: pd.DataFrame,
    stages: tuple[int, ...] = STAGES_MIN,
) -> dict[str, Any]:
    """Compute inter-embryo pairwise RMSD constants `R_s` (§2.3 `[审查新增]`) for both `centered` and `fixed`.

    For each stage s:
      - Pair all embryos (17 choose 2 = 136 pairs).
      - For each pair, take ONLY cells present in BOTH embryos at their eval frames for stage s.
      - `centered` (primary): each embryo subtracts its own centroid computed over those pairwise shared cells.
      - `fixed` (sensitivity): no centroid subtraction.
      - R_s = median pairwise RMSD across all pairs with >= 1 shared cell.
    """
    embryos = sorted(eval_frames_df["embryo"].astype(str).unique().tolist())
    # Index coordinates per (embryo, stage)
    ef_map = {
        (str(r.embryo), int(r.stage_min)): int(r.frame)
        for r in eval_frames_df.itertuples(index=False)
    }

    emb_stage_coords: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for emb, grp in traj_df.groupby("embryo", sort=True):
        emb_s = str(emb)
        needed_frames = {ef_map[(emb_s, s)] for s in stages if (emb_s, s) in ef_map}
        sub = grp[grp["frame"].isin(needed_frames)]
        by_f: dict[int, dict[str, np.ndarray]] = {}
        for f, fgrp in sub.groupby("frame", sort=False):
            coords = fgrp[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)
            by_f[int(f)] = dict(zip(fgrp["cell"].astype(str).tolist(), coords))
        for s in stages:
            if (emb_s, s) in ef_map:
                emb_stage_coords[(emb_s, s)] = by_f[ef_map[(emb_s, s)]]

    rs_centered: dict[int, float] = {}
    rs_fixed: dict[int, float] = {}
    stage_details: list[dict[str, Any]] = []

    for s in stages:
        pair_c: list[float] = []
        pair_f: list[float] = []
        shared_counts: list[int] = []
        n_cells_per_emb = {e: len(emb_stage_coords[(e, s)]) for e in embryos}
        all_shared: set[str] | None = None
        for e in embryos:
            ks = set(emb_stage_coords[(e, s)].keys())
            all_shared = ks if all_shared is None else (all_shared & ks)

        for e1, e2 in itertools.combinations(embryos, 2):
            d1 = emb_stage_coords[(e1, s)]
            d2 = emb_stage_coords[(e2, s)]
            shared = sorted(set(d1.keys()) & set(d2.keys()))
            if not shared:
                continue
            shared_counts.append(len(shared))
            x1 = np.array([d1[c] for c in shared], dtype=np.float64)
            x2 = np.array([d2[c] for c in shared], dtype=np.float64)
            # Fixed origin RMSD
            diff_f = x1 - x2
            pair_f.append(float(np.sqrt(np.mean(np.sum(diff_f ** 2, axis=1)))))
            # Centered RMSD (centroid over the pairwise shared cells only)
            x1c = x1 - x1.mean(axis=0, keepdims=True)
            x2c = x2 - x2.mean(axis=0, keepdims=True)
            diff_c = x1c - x2c
            pair_c.append(float(np.sqrt(np.mean(np.sum(diff_c ** 2, axis=1)))))

        rc = float(np.median(pair_c)) if pair_c else float("nan")
        rf = float(np.median(pair_f)) if pair_f else float("nan")
        rs_centered[int(s)] = rc
        rs_fixed[int(s)] = rf
        stage_details.append(
            {
                "stage_min": int(s),
                "n_pairs": int(len(pair_c)),
                "r_s_centered_um": rc,
                "r_s_fixed_um": rf,
                "n_cells_median": float(np.median(list(n_cells_per_emb.values()))),
                "n_cells_min": int(min(n_cells_per_emb.values())),
                "n_cells_max": int(max(n_cells_per_emb.values())),
                "n_cells_by_embryo": n_cells_per_emb,
                "pairwise_shared_median": float(np.median(shared_counts)) if shared_counts else 0.0,
                "pairwise_shared_min": int(min(shared_counts)) if shared_counts else 0,
                "all_17_shared_count": int(len(all_shared or set())),
            }
        )

    return {
        "r_s_centered_um": rs_centered,
        "r_s_fixed_um": rs_fixed,
        "stages": stage_details,
    }


def _collect_strict_descendants(root: str, children_map: dict[str, list[str]]) -> list[str]:
    """Return sorted list of all strict descendants of `root` (excluding `root` itself)."""
    out: list[str] = []
    stack = list(children_map.get(root, []))
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(children_map.get(cur, []))
    return sorted(set(out))


def select_holdout_branches(
    cells_df: pd.DataFrame,
    events_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    lineage_ref_df: pd.DataFrame,
    eval_frames_df: pd.DataFrame,
    seed: int = DEFAULT_SEEDS["holdout_branch_selection"],
) -> dict[str, Any]:
    """Select the 8 P2 holdout subtrees per T3 `[审查新增: MS+3]` using a registered seed.

    Eligibility rules:
      1. Born and divided in all 17 embryos;
      2. Both daughters each divide in >= 15 embryos (excluding `late_unconfirmed` 2f);
      3. None of the root's 17 divisions is `late_unconfirmed` (2f).
    """
    last_frames = compute_embryo_last_frames(traj_df)
    flagged = flag_division_events(events_df, last_frames=last_frames, last_n_frames=2)
    confirmed = flagged[~flagged["late_unconfirmed_2f"]].copy()

    embryos = sorted(traj_df["embryo"].astype(str).unique().tolist())
    n_emb = len(embryos)

    present_counts = cells_df.groupby("cell")["embryo"].nunique().to_dict()
    div_counts_confirmed = confirmed.groupby("mother")["embryo"].nunique().to_dict()
    any_late = set(flagged.loc[flagged["late_unconfirmed_2f"], "mother"].astype(str).unique().tolist())

    # Daughter pairs from lineage_reference.csv
    children_map: dict[str, list[str]] = {}
    for r in lineage_ref_df.itertuples(index=False):
        ds = str(r.daughters) if pd.notna(r.daughters) else ""
        parts = [x.strip() for x in ds.split(";") if x.strip()]
        if parts:
            children_map[str(r.cell)] = sorted(parts)

    eligible_all: list[str] = []
    for cell in sorted(present_counts.keys()):
        if int(present_counts[cell]) != n_emb:
            continue
        if int(div_counts_confirmed.get(cell, 0)) != n_emb:
            continue
        if cell in any_late:
            continue
        kids = children_map.get(cell, [])
        if len(kids) != 2:
            continue
        if min(int(div_counts_confirmed.get(k, 0)) for k in kids) < 15:
            continue
        eligible_all.append(str(cell))

    rng = np.random.default_rng(int(seed))
    candidates_by_stratum: dict[str, list[str]] = {}
    selected_by_stratum: dict[str, str] = {}
    selected_roots: list[str] = []

    for stratum_name, prefix, req_len in HOLDOUT_STRATA:
        cands = sorted(c for c in eligible_all if c.startswith(prefix) and len(c) == req_len)
        if not cands:
            raise RuntimeError(f"No eligible holdout root candidates for stratum {stratum_name} ({prefix}, len={req_len})")
        candidates_by_stratum[stratum_name] = cands
        idx = int(rng.integers(0, len(cands)))
        chosen = cands[idx]
        selected_by_stratum[stratum_name] = chosen
        selected_roots.append(chosen)

    # Precompute eval-stage cell instances in S
    eval_keys = set(zip(eval_frames_df["embryo"].astype(str), eval_frames_df["frame"].astype(int)))
    traj_eval_mask = [
        (str(e), int(f)) in eval_keys
        for e, f in zip(traj_df["embryo"].to_numpy(), traj_df["frame"].to_numpy())
    ]
    traj_eval = traj_df.loc[traj_eval_mask]

    tot_cells_inst = int(len(cells_df))
    tot_traj_rows = int(len(traj_df))
    tot_eval_inst = int(len(traj_eval))
    tot_events = int(len(events_df))
    tot_unique_names = int(len(lineage_ref_df))

    subtree_stats: dict[str, dict[str, Any]] = {}
    founder_desc_sets: dict[str, set[str]] = {}
    all_desc: set[str] = set()

    for stratum_name, _, _ in HOLDOUT_STRATA:
        root = selected_by_stratum[stratum_name]
        desc = _collect_strict_descendants(root, children_map)
        desc_set = set(desc)
        all_desc |= desc_set
        founder = "AB" if stratum_name.startswith("AB") else stratum_name
        founder_desc_sets.setdefault(founder, set()).update(desc_set)

        n_c = int(cells_df["cell"].isin(desc_set).sum())
        n_t = int(traj_df["cell"].isin(desc_set).sum())
        n_s = int(traj_eval["cell"].isin(desc_set).sum())
        n_e = int(
            (events_df["daughter_1"].isin(desc_set) | events_df["daughter_2"].isin(desc_set)).sum()
        )
        subtree_stats[root] = {
            "stratum": stratum_name,
            "founder": founder,
            "n_unique_descendants": len(desc),
            "descendants": desc,
            "cell_instances": n_c,
            "cell_instance_frac": float(n_c / tot_cells_inst),
            "traj_rows": n_t,
            "traj_row_frac": float(n_t / tot_traj_rows),
            "eval_stage_instances": n_s,
            "eval_stage_frac": float(n_s / tot_eval_inst),
            "division_events_removed": n_e,
            "division_event_frac": float(n_e / tot_events),
        }

    founder_summary: dict[str, dict[str, Any]] = {}
    for founder, dset in sorted(founder_desc_sets.items()):
        n_c = int(cells_df["cell"].isin(dset).sum())
        n_s = int(traj_eval["cell"].isin(dset).sum())
        founder_summary[founder] = {
            "n_unique_descendants": len(dset),
            "cell_instances": n_c,
            "cell_instance_frac": float(n_c / tot_cells_inst),
            "eval_stage_instances": n_s,
            "eval_stage_frac": float(n_s / tot_eval_inst),
        }

    tot_c_held = int(cells_df["cell"].isin(all_desc).sum())
    tot_t_held = int(traj_df["cell"].isin(all_desc).sum())
    tot_s_held = int(traj_eval["cell"].isin(all_desc).sum())
    tot_e_held = int(
        (events_df["daughter_1"].isin(all_desc) | events_df["daughter_2"].isin(all_desc)).sum()
    )

    return {
        "seed": int(seed),
        "strata_order": [s[0] for s in HOLDOUT_STRATA],
        "candidates_by_stratum": candidates_by_stratum,
        "selected_by_stratum": selected_by_stratum,
        "selected_roots": selected_roots,
        "all_holdout_descendants": sorted(all_desc),
        "subtree_stats": subtree_stats,
        "founder_summary": founder_summary,
        "totals": {
            "n_unique_descendants": len(all_desc),
            "unique_name_frac": float(len(all_desc) / tot_unique_names),
            "cell_instances": tot_c_held,
            "cell_instance_frac": float(tot_c_held / tot_cells_inst),
            "traj_rows": tot_t_held,
            "traj_row_frac": float(tot_t_held / tot_traj_rows),
            "eval_stage_instances": tot_s_held,
            "eval_stage_frac": float(tot_s_held / tot_eval_inst),
            "division_events_removed": tot_e_held,
            "division_event_frac": float(tot_e_held / tot_events),
        },
    }


def heldout_frame_mask(traj_df: pd.DataFrame, frame_t0_by_embryo: dict[str, int]) -> np.ndarray:
    """Boolean mask for T3 held-out frames: `frame > frame_t0` and `(frame - frame_t0) % 4 == 2`."""
    t0_arr = traj_df["embryo"].astype(str).map(frame_t0_by_embryo).to_numpy(dtype=np.int64)
    fr_arr = traj_df["frame"].to_numpy(dtype=np.int64)
    return (fr_arr > t0_arr) & (((fr_arr - t0_arr) % 4) == 2)


def build_loocv_folds(embryos: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
    """Construct the 17 leave-one-embryo-out folds."""
    embs = sorted(str(e) for e in embryos)
    folds: list[dict[str, Any]] = []
    for idx, test_emb in enumerate(embs):
        folds.append(
            {
                "fold_id": idx,
                "test_embryo": test_emb,
                "train_embryos": [e for e in embs if e != test_emb],
            }
        )
    return folds


def collect_environment_versions() -> dict[str, str]:
    """Collect Python and core dependency package versions for registration."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "nibabel": nibabel.__version__,
        "pyyaml": yaml.__version__,
        "h5py": importlib.metadata.version("h5py"),
        "openpyxl": importlib.metadata.version("openpyxl"),
        "pytest": importlib.metadata.version("pytest"),
    }


def build_registration_dict(
    repo_root: Path,
    embryos: tuple[str, ...],
    eval_frames_df: pd.DataFrame,
    rs_tables: dict[str, Any],
    holdout_info: dict[str, Any],
    input_file_paths: list[Path],
    l1_sigmas_by_fold: dict[str, Any] | None = None,
    p4_calibration_by_fold: dict[str, Any] | None = None,
    power_summary: dict[str, Any] | None = None,
    feasibility_checks: dict[str, Any] | None = None,
    seeds: dict[str, int] | None = None,
    artifact_refs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the complete `configs/registration/m1_registration.yaml` payload per T3 & T6."""
    used_seeds = dict(DEFAULT_SEEDS if seeds is None else seeds)
    folds = build_loocv_folds(embryos)

    input_hashes: dict[str, str] = {}
    for p in sorted({Path(x) for x in input_file_paths}, key=lambda x: str(x)):
        if p.is_file():
            try:
                rel = str(p.resolve().relative_to(repo_root.resolve()))
            except ValueError:
                rel = f"external/{p.parent.name}/{p.name}"
            input_hashes[rel] = sha256_file(p)

    # Slim holdout summary (omit giant descendant lists only if desired — keep full candidates, roots, and descendant counts + lists for exact reproducibility!)
    holdout_reg = {
        "seed": holdout_info["seed"],
        "strata_order": holdout_info["strata_order"],
        "candidates_by_stratum": holdout_info["candidates_by_stratum"],
        "selected_by_stratum": holdout_info["selected_by_stratum"],
        "selected_roots": holdout_info["selected_roots"],
        "founder_summary": holdout_info["founder_summary"],
        "totals": holdout_info["totals"],
        "subtree_summary": {
            root: {k: v for k, v in st.items() if k != "descendants"}
            for root, st in holdout_info["subtree_stats"].items()
        },
        "all_holdout_descendants": holdout_info["all_holdout_descendants"],
    }

    payload: dict[str, Any] = {
        "schema_version": "m1_registration_v1.0.3",
        "spec_reference": "docs/plans/2026-11-24-M1-audit-baselines-eval-spec-v1.0-claude.md (v1.0.3)",
        "ruling_reference": "docs/reviews/2026-11-24-M1-feasibility-1b-merge-claude.md",
        "status": "frozen_m1_v1.0.3",
        "code_version": get_git_info(repo_root),
        "environment": collect_environment_versions(),
        "input_sha256": input_hashes,
        "coordinate_frames": {
            "primary": "centered",
            "sensitivity": "fixed",
            "rule": "Same-frame fitting and scoring for all baselines, numerator, and denominator R_s; translation only (no rotation).",
            "p2_centering": "P2 uses the same centering as P1: at each stage, the sample and the true embryo are each centered on the centroid of all cells present in both; the error is then computed only on the held-out subtree descendants. Under B1 the centroid of each side is taken over all of its own cells (see b1_protocol.centering).",
        },
        "stages": {
            "S_min": list(STAGES_MIN),
            "frame_tolerance_min": FRAME_TOL_MIN,
            "tie_breaker": "smaller_frame_number",
            "max_observed_abs_dt_min": float(eval_frames_df["abs_dt_min"].max()),
            "primary_aggregation": "time_macro_average",
            "sensitivity_aggregations": {
                "cell_weighted": "weighted by test embryo n_cells at each stage",
                "early_min": list(STAGE_GROUPS["early"]),
                "mid_min": list(STAGE_GROUPS["mid"]),
                "late_min": list(STAGE_GROUPS["late"]),
            },
            "r_s_centered_um": {int(k): float(v) for k, v in rs_tables["r_s_centered_um"].items()},
            "r_s_fixed_um": {int(k): float(v) for k, v in rs_tables["r_s_fixed_um"].items()},
        },
        "splits": {
            "loocv_n_folds": len(folds),
            "folds": folds,
            "holdout_branches_p2": holdout_reg,
            "heldout_frames_rule": "(frame - frame_t0) % 4 == 2 for frame > frame_t0",
        },
        "endpoints": {
            "primary_order": ["P1", "P2", "P3", "P4"],
            "directions": {
                "P1": "less",     # d_e = Delta(e) - delta < 0
                "P2": "less",     # smaller RMSE vs ancestor extrapolation
                "P3": "less",     # smaller fair energy score vs L0
                "P4": "greater",  # larger contact graph F1 vs L0
            },
            "P1": {
                "reference": "R",
                "delta_primary": DELTA_PRIMARY,
                "delta_sensitivity": list(DELTA_SENSITIVITY),
                "guardrail_max_stage_median_excess": GUARDRAIL_MAX_STAGE_MEDIAN_EXCESS,
                "diagnostics": ["Delta_L0", "mean_vs_mean_RMSE"],
            },
            "P2": {
                "reference": "ancestor_extrapolation",
                "aggregation_primary": "equal_weight_across_8_subtrees",
                "aggregation_sensitivity": ["cell_pooled", "per_subtree", "per_founder"],
                "primary_model_column": "C2",
                "also_report": "C1",
            },
            "P3": {
                "primary_metric": "local_knn_relative_vector_fair_energy_score",
                "fallback_metric": "full_vector_fair_energy_score",
                "reference": "L0",
                "knn_k": P3_KNN_K,
                "knn_graph_rule": "Built per fold and stage on same-frame training mean coords; each eval cell present in training connects to min(6, n-1) nearest neighbors; undirected deduplicated edges; eval cells missing from training excluded from graph.",
                "secondary_metrics": ["full_vector_fair_energy_score", "pairwise_distance_rms_um"],
            },
            "P4": {
                "reference": "L0",
                "contact_threshold_primary_um2": CONTACT_THRESHOLD_PRIMARY_UM2,
                "contact_threshold_sensitivity_um2": list(CONTACT_THRESHOLD_SENSITIVITY_UM2),
                "db_grid_um": list(DB_GRID_UM),
                "cell_count_bins": [{"label": lbl, "min_cells": lo, "max_cells": hi} for lbl, lo, hi in CELL_COUNT_BINS],
                "delaunay_qhull_options": DELAUNAY_QHULL_OPTIONS,
                "eval_node_set_rule": "V_eval(e, f) = CD cells at frame f with in_seg == True; Delaunay on ALL generated cells first, filter length <= d_b, then restrict to V_eval x V_eval; blank Stat.csv entries within V_eval x V_eval treated as area 0.",
                "also_report": ["Jaccard", "exact_sign_test"],
            },
        },
        "b1_protocol": {
            "definition": "founder_identity_known_direction_letters_unknown",
            "known_names": ["ABa", "ABp", "EMS", "P2", "MS", "E", "C", "P3", "D", "P4"],
            "fixed_divisions": {"P1": ["EMS", "P2"], "EMS": ["E", "MS"], "P2": ["C", "P3"], "P3": ["D", "P4"]},
            "swappable_divisions": "all directional divisions (a/p, l/r, d/v) and P4 -> Z2/Z3",
            "causal_reveal": True,
            "anonymous_key_format": "<known_ancestor>.c0/.c1... (e.g. ABa.c1.c0.c0)",
            "matching_dp": "Bottom-up tree DP over all stages in S, always on centered coordinates: at each stage the sample and the true embryo are each centered on all of their own cells (independent of pi). A true (cell, stage) with no counterpart under pi costs 4*R_s(s)^2 with R_s from r_s_centered_um, in both frames. Sample-only cells cost nothing. Tie -> no swap. One pi per (test embryo, sample), reused for P1-P4 and all secondary spatial metrics. The DP asserts that its optimal cost equals the independently recomputed padded cost of its own pi.",
            "missing_true_cell_penalty": "4*R_s(s)^2 per missing true (cell, stage). DP: R_s from r_s_centered_um in both frames. P1/P2 scoring: R_s of the scoring frame. A sample with no matched cell at a stage (for P2: no matched held-out descendant) is scored as fully missing, RMSE = 2*R_s, and is not skipped. A stage is skipped only when the true embryo has no cell to score there (for P2: no held-out descendant present).",
            "centering": "Under B1, wherever centering applies (DP, P1, P2, full-vector P3, 90% interval, variance rank; centroid error in the fixed frame), the sample is centered on all of its generated cells and the true embryo on all of its true cells, each side separately and independent of pi. Under B2 output completeness makes this identical to the shared-cell centroid.",
            "unmatched_generated_cells": "Generated cells not in pi are kept under the key prefix __b1_unmatched__; they enter the P4 Delaunay triangulation, overlap rate, envelope out-of-bounds rate and the all-cell centroid, but never P1/P2/P3 errors.",
            "coverage_definition": {
                "dp": "matched true (cell, stage) / all true (cell, stage)",
                "p3": "true cells present in all M samples (strict intersection) / true cells, per stage",
                "aggregation": "pooled: for dp, numerators and denominators are each summed over all stages, samples and folds; for p3, each stage already takes the intersection over the M samples, so they are summed over all stages and folds; then divided",
                "threshold_applies_to": "dp and p3 pooled values; either below 0.95 -> flagged, not compared side by side with B2",
                "stage_macro_and_min_stage": "diagnostic only",
                "p3_note": "local P3 scores an edge when >= 2 samples contain both ends, so its actual participation is higher; the strict-intersection p3 coverage is a conservative lower bound",
            },
            "coverage_threshold": B1_COVERAGE_THRESHOLD,
            "output_completeness": "Applies to every generator output in both B1 and B2, checked before B1 matching and before any scoring: at every evaluation time each sample contains exactly the expected cell set (B2: true cell names; B1: active_keys), all coordinates are finite, sample_id values are integers whose set is exactly 0..M-1, and there are no duplicate (sample_id, t_min rounded to 6 decimals, cell_key) rows; any violation stops the run.",
            "causal_push_interface": "start_b1(t0_state, t0_generations, M, seeds); handler.on_event(event); t0_state and t0_generations are passed as copies. M2 implementation review must reject generators that use reflection (inspect, gc, sys._getframe) to reach evaluator state.",
            "p2_b1": "B1 P2 uses the P2 generators (fitted with held-out descendants removed), outputs keyed by anonymous keys, one DP per sample over all stages, then the penalized P1 formula restricted to held-out descendants. M1 reports L2_pooled_B1 as a diagnostic only (not a feasibility check).",
        },
        "record_flags": {
            "late_unconfirmed_primary": "birth_frame >= last_frame - 1 (last 2 frames; 144 divisions)",
            "late_unconfirmed_sensitivity": "birth_frame >= last_frame - 2 (last 3 frames; 192 divisions)",
            "fate_conflict": "Sample04 fate_H == Death and divided and not late_unconfirmed (Sample05 ABalppaapa)",
            "qc_anomalies": "cycle_min < 5.0 min (Sample05 ABaraaaaapp, ABarapppapa)",
        },
        "sampling": {
            "M_models_and_baselines": M_DEFAULT,
            "M_reference_R": M_REFERENCE_R,
            "R_no_duplication": True,
        },
        "statistics": {
            "unit": "embryo (n=17)",
            "primary_test": "exact_sign_flip_wilcoxon_signed_rank",
            "zero_method": "wilcox (drop exact zeros and report count)",
            "tie_rank_method": "average",
            "multiple_testing": "Holm-Bonferroni",
            "holm_scope": "the 4 primary endpoints in the primary (centered) frame only; fixed-frame P1-P4 are secondary",
            "alpha": HOLM_ALPHA,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_ci_level": 0.95,
        },
        "baselines": {
            "L1": {
                "k": L1_KNN_K,
                "k_eff_rule": "min(10, n_train_in_gen), fallback to gen - 1 if empty",
            },
        },
        "seeds": {
            "master": used_seeds,
            "generator_indices": {"L0": 0, "L1": 1, "L2": 2, "ancestor": 3, "R": 4, "L0_mean": 5, "L2_pooled": 6},
            "anonymization_seed_rules": {
                "training_tables": "b1_anonymization_base + 1000 + fold_id",
                "test_embryo": "b1_anonymization_base",
            },
            "new_generator_indices_rule": "M2 models take indices from 7 upward, assigned in the M2 task spec and added to this registration",
        },
        "artifacts": artifact_refs or {},
    }

    if p4_calibration_by_fold is not None:
        payload["endpoints"]["P4"]["calibrated_db_by_fold"] = p4_calibration_by_fold
    if feasibility_checks is not None:
        payload["feasibility_checks"] = feasibility_checks
    if power_summary is not None:
        payload["power_estimation"] = power_summary

    return payload
