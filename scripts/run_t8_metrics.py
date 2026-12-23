#!/usr/bin/env python3
"""T8 entry script: compute all 13 metrics (a-m) under locked M0 spec v1.0 definitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.manifest import create_run_dir, hash_paths, write_manifest
from embryo4d.qc.t8_metrics import compute_all_t8_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T8 reproducibility and statistical metrics.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Derived directory override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    derived_dir = Path(args.out_dir).resolve() if args.out_dir else cfg.derived_dir
    traj_csv = derived_dir / "trajectories.csv"
    cells_csv = derived_dir / "cells.csv"
    events_csv = derived_dir / "events.csv"

    traj_df = pd.read_csv(traj_csv)
    cells_df = pd.read_csv(cells_csv)
    events_df = pd.read_csv(events_csv)

    tx_paths: list[Path] = []
    rotations: dict[str, np.ndarray] = {}
    for emb in sorted(traj_df["embryo"].unique().tolist()):
        tx_p = derived_dir / "transforms" / f"{emb}.json"
        tx_paths.append(tx_p)
        tx = json.loads(tx_p.read_text(encoding="utf-8"))
        rotations[emb] = np.asarray(tx["rotation_seg_to_body"], dtype=np.float64)

    metrics = compute_all_t8_metrics(traj_df, cells_df, events_df, rotations)

    run_dir = create_run_dir(cfg.runs_dir, "run_t8_metrics")
    out_json = run_dir / "t8_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_t8_metrics",
        repo_root=cfg.repo_root,
        params={},
        input_hashes=hash_paths([traj_csv, cells_csv, events_csv, *tx_paths]),
        output_hashes=hash_paths([out_json]),
    )

    print(f"T8(a) daughter-mother dist median={metrics['a']['median_um']:.3f} um (mean={metrics['a']['mean_um']:.3f})")
    print(
        f"T8(b) cycle chord complete median={metrics['b']['complete_cycles']['median_um']:.3f} um "
        f"max={metrics['b']['complete_cycles']['max_um']:.3f} um | "
        f"all>=2f median={metrics['b']['all_ge2_frames']['median_um']:.3f} max={metrics['b']['all_ge2_frames']['max_um']:.3f}"
    )
    c_vals = [r["median_rmsd_fixed_um"] for r in metrics["c"] if r["median_rmsd_fixed_um"] is not None]
    print(f"T8(c) {len(metrics['c'])} timepoints, fixed RMSD range={min(c_vals):.3f}..{max(c_vals):.3f} um")
    print(
        f"T8(d) m->d consistency: before={metrics['d']['mother_to_daughter_before_alignment']['median']:.4f} "
        f"-> after={metrics['d']['mother_to_daughter_after_alignment']['median']:.4f} | "
        f"sister: before={metrics['d']['sister_vector_before_alignment']['median']:.4f} "
        f"-> after={metrics['d']['sister_vector_after_alignment']['median']:.4f}"
    )
    efh = metrics["e_f_h"]["overall"]
    print(
        f"T8(e,f,h) n={efh['n']} e={efh['e']:.4f} f={efh['f']:.4f} "
        f"h_unsigned={100*efh['h_unsigned_gt45']:.2f}% h_signed={100*efh['h_signed_gt45']:.2f}%"
    )
    print(f"T8(g) exception mothers (>=10 embryos, e<0.5 or f<0.5): {len(metrics['g'])}")
    sis = metrics["i"]["efh_r_sis"]["overall"]
    print(
        f"T8(i) R_sis ({metrics['i']['n_embryos_included']} embryos, median angle={metrics['i']['angle_to_identity_summary']['median_deg']:.2f} deg): "
        f"e={sis['e']:.4f} f={sis['f']:.4f} h_unsigned={100*sis['h_unsigned_gt45']:.2f}%"
    )
    jk = metrics["j_k"]
    print(
        f"T8(j,k) shared_cells={jk['n_shared_complete_cells']} "
        f"j_lin={100*jk['j_linear_pc1_var_share']:.2f}% j_log={100*jk['j_log_pc1_var_share']:.2f}% | "
        f"k1={jk['k1_col_centered_linear']['median_r']:.4f} k2={jk['k2_double_centered_linear']['median_r']:.4f} "
        f"(pairs={jk['k1_col_centered_linear']['n_pairs']})"
    )
    lm = metrics["l_m"]
    print(
        f"T8(l,m) shared_mothers={lm['n_shared_mothers']} "
        f"l_strict={100*lm['l_swaps_strict_frac']:.2f}% l_tie={100*lm['l_swaps_or_tie_frac']:.2f}% | "
        f"m_strict={100*lm['m_stable_strict_frac']:.2f}% m_tie={100*lm['m_stable_allow_ties_frac']:.2f}%"
    )
    print(f"Output: {out_json}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
