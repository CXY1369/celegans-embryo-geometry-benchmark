#!/usr/bin/env python3
"""T1 entry script: division-axis stereotypy (`data/derived/m1/stereotypy.csv`),
birth-position RMSD (`data/derived/m1/birth_position_rmsd.csv`), localization noise upper bound
(`sigma_loc_proxy`), M0 T8(g) cross-comparison, and dispersion-vs-noise figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from embryo4d.audit.stereotypy import compute_sigma_loc_proxy, compute_stereotypy_table
from embryo4d.config import load_config
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest
from embryo4d.qc.t8_metrics import compute_metrics_efghi


def _plot_dispersion_vs_noise(stereo_df: pd.DataFrame, out_png: Path, sigma_steady: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)

    # Panel A: Observed median axial angle vs expected noise median angle by generation
    ax = axes[0]
    gens = sorted(stereo_df["generation"].unique().tolist())
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(gens), 1)))
    for idx, g in enumerate(gens):
        sub = stereo_df[stereo_df["generation"] == g]
        ax.scatter(
            sub["angle_noise_median_deg"],
            sub["median_axial_angle_deg"],
            s=22,
            alpha=0.75,
            color=cmap[idx],
            label=f"Gen {g} (n={len(sub)})",
        )
    max_x = float(stereo_df["angle_noise_median_deg"].max()) * 1.1
    xs = np.linspace(0.0, max_x, 100)
    ax.plot(xs, xs, "k--", lw=1.2, label="1x noise proxy")
    ax.plot(xs, 2.0 * xs, "r:", lw=1.2, label="2x noise proxy")
    ax.set_xlabel(f"Noise angle median proxy 1.665·σ/d (deg, σ={sigma_steady:.3f} µm)")
    ax.set_ylabel("Observed median axial angle to principal axis (deg)")
    ax.set_title("A. Division-axis angular dispersion vs localization noise proxy")
    ax.legend(fontsize=7.5, frameon=True, loc="upper left", ncol=2)
    ax.grid(alpha=0.25)

    # Panel B: Ratio (observed / noise proxy) by generation
    ax2 = axes[1]
    box_data = [
        stereo_df.loc[stereo_df["generation"] == g, "dispersion_to_noise_ratio"].dropna().to_numpy()
        for g in gens
    ]
    ax2.boxplot(box_data, tick_labels=[str(g) for g in gens], showfliers=True, flierprops={"markersize": 3})
    ax2.axhline(1.0, color="k", linestyle="--", lw=1.1, label="1x noise proxy")
    ax2.set_xlabel("Mother generation")
    ax2.set_ylabel("Observed median angle / Noise angle proxy (ratio)")
    ax2.set_title("B. Conservative biological-to-noise ratio by generation")
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 T1 stereotypy audit.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--out-dir", type=str, default=None, help="Override data/derived/m1 output directory.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_info = get_git_info(cfg.repo_root)

    derived = cfg.derived_dir
    m1_dir = Path(args.out_dir).resolve() if args.out_dir else (derived / "m1")
    m1_dir.mkdir(parents=True, exist_ok=True)

    traj_csv = derived / "trajectories.csv"
    cells_csv = derived / "cells.csv"
    events_csv = derived / "events.csv"
    fate_json = derived / "sample04_fate_h.json"

    traj_df = pd.read_csv(traj_csv)
    cells_df = pd.read_csv(cells_csv)
    events_df = pd.read_csv(events_csv)
    fate_h_map = json.loads(fate_json.read_text(encoding="utf-8"))["cell_to_fate_name"]

    # 1. Localization noise proxy (mid-trajectory, stratified by generation + MAD + full-frame sensitivity)
    noise_info = compute_sigma_loc_proxy(traj_df, cells_df)
    sigma_steady = float(noise_info["primary_mid_trajectory"]["steady_ge_gen7"]["sigma_loc_proxy_um"])
    sigma_steady_mad = float(noise_info["primary_mid_trajectory"]["steady_ge_gen7"]["sigma_loc_proxy_mad_um"])

    # 2. Primary stereotypy & birth position RMSD tables
    stereo_df, birth_df = compute_stereotypy_table(
        events_df=events_df,
        cells_df=cells_df,
        traj_df=traj_df,
        sigma_steady_um=sigma_steady,
        min_embryos=10,
        last_n_frames=2,
        exclude_fate_conflict=False,
        fate_h_map=fate_h_map,
    )
    stereo_csv = m1_dir / "stereotypy.csv"
    birth_csv = m1_dir / "birth_position_rmsd.csv"
    stereo_df.to_csv(stereo_csv, index=False)
    birth_df.to_csv(birth_csv, index=False)

    # 3. Sensitivities: 3-frame late_unconfirmed and excluding fate_conflict
    stereo_3f, _ = compute_stereotypy_table(
        events_df=events_df, cells_df=cells_df, traj_df=traj_df,
        sigma_steady_um=sigma_steady, min_embryos=10, last_n_frames=3,
        exclude_fate_conflict=False, fate_h_map=fate_h_map,
    )
    stereo_nofc, _ = compute_stereotypy_table(
        events_df=events_df, cells_df=cells_df, traj_df=traj_df,
        sigma_steady_um=sigma_steady, min_embryos=10, last_n_frames=2,
        exclude_fate_conflict=True, fate_h_map=fate_h_map,
    )

    # 4. Cross-compare with M0 T8(g) exception list (59 mothers)
    efghi = compute_metrics_efghi(events_df, min_embryos_g=10)
    t8g_set = {r["mother"] for r in efghi["g_exceptions"]}
    stereo_df["in_m0_t8g_exceptions"] = stereo_df["mother"].isin(t8g_set)
    in_g = stereo_df[stereo_df["in_m0_t8g_exceptions"]]
    not_g = stereo_df[~stereo_df["in_m0_t8g_exceptions"]]

    # Summaries by generation, founder, and time bin
    def _agg_group(df: pd.DataFrame, col: str) -> dict[str, dict[str, float | int]]:
        out = {}
        for k, grp in df.groupby(col, sort=True):
            lbl = str(k) if str(k) else "(stem)"
            out[lbl] = {
                "n_mothers": int(len(grp)),
                "median_unsigned_disp": float(grp["unsigned_dispersion"].median()),
                "median_axial_angle_deg": float(grp["median_axial_angle_deg"].median()),
                "median_r_bar": float(grp["r_bar"].median()),
                "median_ratio_to_noise": float(grp["dispersion_to_noise_ratio"].median()),
            }
        return out

    stereo_df["time_bin"] = pd.cut(
        stereo_df["median_t_div_min"],
        bins=[-np.inf, 60.0, 130.0, 200.0, np.inf],
        labels=["<=60", "60-130", "130-200", ">200"],
    ).astype(str)

    top20_max = stereo_df.sort_values(
        ["unsigned_dispersion", "median_axial_angle_deg", "mother"], ascending=[False, False, True], kind="mergesort"
    ).head(20)
    top20_min = stereo_df.sort_values(
        ["unsigned_dispersion", "median_axial_angle_deg", "mother"], ascending=[True, True, True], kind="mergesort"
    ).head(20)

    cols_show = [
        "mother", "founder", "generation", "letter_axis", "n_divisions", "median_t_div_min",
        "median_sister_dist_um", "unsigned_dispersion", "median_axial_angle_deg", "r_bar",
        "angle_noise_median_deg", "dispersion_to_noise_ratio", "in_m0_t8g_exceptions",
    ]

    run_dir = create_run_dir(cfg.runs_dir, "run_m1_audit")
    fig_path = run_dir / "figures" / "t1_dispersion_vs_noise.png"
    _plot_dispersion_vs_noise(stereo_df, fig_path, sigma_steady)

    summary = {
        "noise_proxy": noise_info,
        "stereotypy_overview": {
            "n_mothers_included": int(len(stereo_df)),
            "n_mothers_3f_sensitivity": int(len(stereo_3f)),
            "n_mothers_excl_fate_conflict": int(len(stereo_nofc)),
            "median_unsigned_dispersion": float(stereo_df["unsigned_dispersion"].median()),
            "median_axial_angle_deg": float(stereo_df["median_axial_angle_deg"].median()),
            "median_r_bar": float(stereo_df["r_bar"].median()),
            "median_angle_noise_deg": float(stereo_df["angle_noise_median_deg"].median()),
            "median_dispersion_to_noise_ratio": float(stereo_df["dispersion_to_noise_ratio"].median()),
            "frac_ratio_gt_1": float((stereo_df["dispersion_to_noise_ratio"] > 1.0).mean()),
            "frac_ratio_gt_2": float((stereo_df["dispersion_to_noise_ratio"] > 2.0).mean()),
        },
        "by_generation": _agg_group(stereo_df, "generation"),
        "by_founder": _agg_group(stereo_df, "founder"),
        "by_time_bin": _agg_group(stereo_df, "time_bin"),
        "top20_highest_dispersion": top20_max[cols_show].to_dict(orient="records"),
        "top20_lowest_dispersion": top20_min[cols_show].to_dict(orient="records"),
        "m0_t8g_cross_comparison": {
            "n_t8g_total": len(t8g_set),
            "n_t8g_in_stereotypy": int(len(in_g)),
            "t8g_median_unsigned_disp": float(in_g["unsigned_dispersion"].median()) if not in_g.empty else None,
            "non_t8g_median_unsigned_disp": float(not_g["unsigned_dispersion"].median()) if not not_g.empty else None,
            "t8g_median_axial_angle_deg": float(in_g["median_axial_angle_deg"].median()) if not in_g.empty else None,
            "non_t8g_median_axial_angle_deg": float(not_g["median_axial_angle_deg"].median()) if not not_g.empty else None,
            "t8g_median_r_bar": float(in_g["r_bar"].median()) if not in_g.empty else None,
            "non_t8g_median_r_bar": float(not_g["r_bar"].median()) if not not_g.empty else None,
            "t8g_in_top20_max_count": int(top20_max["in_m0_t8g_exceptions"].sum()),
            "t8g_in_top20_min_count": int(top20_min["in_m0_t8g_exceptions"].sum()),
        },
        "birth_position_rmsd_summary": {
            "n_cells_ge10_embryos": int(len(birth_df)),
            "median_pairwise_rmsd_centered_um": float(birth_df["birth_pairwise_rmsd_median_centered_um"].median()),
            "median_pairwise_rmsd_fixed_um": float(birth_df["birth_pairwise_rmsd_median_fixed_um"].median()),
            "median_std_from_mean_centered_um": float(birth_df["birth_std_from_mean_centered_um"].median()),
            "median_std_from_mean_fixed_um": float(birth_df["birth_std_from_mean_fixed_um"].median()),
        },
        "figure_path": str(fig_path),
    }

    summary_json = run_dir / "t1_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_m1_audit",
        repo_root=cfg.repo_root,
        params={"min_embryos": 10, "mid_traj_min_frames": 8, "mid_traj_trim_ends": 2, "steady_min_gen": 7},
        input_hashes=hash_paths([traj_csv, cells_csv, events_csv, fate_json]),
        output_hashes=hash_paths([stereo_csv, birth_csv, summary_json, fig_path]),
        git_info=git_info,
    )

    print(f"sigma_loc_proxy (steady gen>=7): std={sigma_steady:.4f} um, MAD={sigma_steady_mad:.4f} um")
    print(f"Wrote {stereo_csv} ({len(stereo_df)} mothers) and {birth_csv} ({len(birth_df)} cells)")
    print(f"Median axial angle={summary['stereotypy_overview']['median_axial_angle_deg']:.2f} deg, ratio to noise={summary['stereotypy_overview']['median_dispersion_to_noise_ratio']:.2f}x")
    print(f"Figure: {fig_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
