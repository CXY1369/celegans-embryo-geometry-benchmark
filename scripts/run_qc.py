#!/usr/bin/env python3
"""T6 entry script: compute per-embryo QC diagnostics, save 1-page-per-embryo figures under `runs/`,
and generate `docs/reports/2026-11-24-M0-qc-gemini.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from embryo4d.config import load_config
from embryo4d.manifest import create_run_dir, get_git_info, hash_paths, write_manifest
from embryo4d.registration.affine import CELL_COUNT_BINS, cell_count_bin_label


def find_latest_frame_residuals(
    runs_dir: Path, required_embryos: set[str] | list[str] | tuple[str, ...]
) -> Path | None:
    """Search `runs/run_registration/*/frame_residuals.csv` newest-to-oldest and return
    the first file containing all `required_embryos`.
    """
    reg_dir = runs_dir / "run_registration"
    if not reg_dir.is_dir():
        return None
    req = set(required_embryos)
    candidates = sorted(reg_dir.glob("*/frame_residuals.csv"), reverse=True)
    for cand in candidates:
        try:
            present = set(pd.read_csv(cand, usecols=["embryo"])["embryo"].astype(str).unique())
        except Exception:
            continue
        if req.issubset(present):
            return cand
    return None


def compute_step_displacements(traj_df: pd.DataFrame) -> pd.DataFrame:
    """Compute adjacent-frame 3D Euclidean displacements for every cell within each embryo."""
    df = traj_df.sort_values(["embryo", "cell", "frame"], kind="mergesort").copy()
    frame_counts = df.groupby(["embryo", "frame"])["cell"].size().rename("n_cd_cells")

    prev_emb = df["embryo"].shift(1)
    prev_cell = df["cell"].shift(1)
    prev_frame = df["frame"].shift(1)
    same_track = (df["embryo"] == prev_emb) & (df["cell"] == prev_cell) & ((df["frame"] - prev_frame) == 1)

    dap = df["ap"] - df["ap"].shift(1)
    dlr = df["lr"] - df["lr"].shift(1)
    ddv = df["dv"] - df["dv"].shift(1)
    step_um = np.sqrt(dap ** 2 + dlr ** 2 + ddv ** 2)

    steps = df.loc[same_track, ["embryo", "cell", "frame", "t_min"]].copy()
    steps["prev_frame"] = prev_frame.loc[same_track].astype(np.int64)
    steps["step_um"] = step_um.loc[same_track].to_numpy(dtype=np.float64)
    steps = steps.merge(frame_counts, on=["embryo", "frame"], how="left")
    steps["cell_bin"] = [cell_count_bin_label(int(n)) for n in steps["n_cd_cells"]]
    return steps.reset_index(drop=True)


def plot_embryo_qc_page(
    embryo: str,
    e_traj: pd.DataFrame,
    e_steps: pd.DataFrame,
    e_res: pd.DataFrame,
    tx: dict[str, Any],
    out_png: Path,
) -> None:
    """Render a 4-panel QC summary page for one embryo."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(
        f"{embryo} QC | frames={e_traj['frame'].nunique()}, t0=f{tx['frame_t0']}, "
        f"T3 RMSE={tx['affine_fit']['rmse_um']:.3f} µm",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 1: cell count and seg_lost fraction over time
    f_grp = e_traj.groupby("frame", sort=True).agg(
        t_min=("t_min", "first"),
        n_cells=("cell", "size"),
        seg_lost_frac=("seg_lost", "mean"),
    )
    ax1 = axes[0, 0]
    ax1.plot(f_grp["t_min"], f_grp["n_cells"], color="#1f77b4", lw=1.6, label="CD cell count")
    ax1.axvline(0.0, color="gray", ls="--", lw=0.9, label="t = 0")
    ax1.set_xlabel("t_min (min)")
    ax1.set_ylabel("Cell count", color="#1f77b4")
    ax1_r = ax1.twinx()
    ax1_r.plot(f_grp["t_min"], 100.0 * f_grp["seg_lost_frac"], color="#d62728", lw=1.2, alpha=0.85, label="seg_lost %")
    ax1_r.set_ylabel("seg_lost (%)", color="#d62728")
    ax1_r.set_ylim(bottom=0.0)
    ax1.set_title("Cell Count & seg_lost Over Time")

    # Panel 2: T3 registration residual per frame + binned medians
    ax2 = axes[0, 1]
    if not e_res.empty:
        frame_to_t = f_grp["t_min"].to_dict()
        t_res = [frame_to_t.get(int(f), np.nan) for f in e_res["frame"]]
        ax2.plot(t_res, e_res["rmse_um"], color="#2ca02c", lw=1.2, label="Frame RMSE")
        ax2.axhline(tx["affine_fit"]["rmse_um"], color="black", ls="--", lw=0.9, label=f"Overall {tx['affine_fit']['rmse_um']:.2f} µm")
        ax2.legend(fontsize=8)
    ax2.set_xlabel("t_min (min)")
    ax2.set_ylabel("T3 Frame RMSE (µm)")
    ax2.set_title("CD -> SegCell Residual vs Time")

    # Panel 3: T4 PCA drift angles (physically matched axes: PC1~AP, PC2~DV, PC3~LR)
    ax3 = axes[1, 0]
    drift = [d for d in tx.get("drift", []) if not d.get("skipped", True)]
    if drift:
        ts = [d["target_min"] for d in drift]
        ap_a = [d["pc1_ap_angle_deg"] for d in drift]
        dv_a = [d.get("pc2_dv_angle_deg", d["pc3_dv_angle_deg"]) for d in drift]
        lr_a = [d.get("pc3_lr_angle_deg", 0.0) for d in drift]
        x = np.arange(len(ts))
        w = 0.25
        ax3.bar(x - w, ap_a, width=w, label="PC1 vs e_ap", color="#1f77b4")
        ax3.bar(x, dv_a, width=w, label="PC2 vs e_dv", color="#ff7f0e")
        ax3.bar(x + w, lr_a, width=w, label="PC3 vs e_lr", color="#2ca02c")
        ax3.set_xticks(x)
        ax3.set_xticklabels([f"{int(t)}m" for t in ts])
        ax3.legend(fontsize=8)
    ax3.set_ylabel("Angle (deg)")
    ax3.set_title("Late-Stage PCA Axis Drift (PC1~AP, PC2~DV, PC3~LR)")

    # Panel 4: Adjacent-frame step length 99th percentile by cell-count bin + >5 um threshold
    ax4 = axes[1, 1]
    bin_labels = [b[0] for b in CELL_COUNT_BINS]
    p99_vals = []
    max_vals = []
    for b in bin_labels:
        sub = e_steps.loc[e_steps["cell_bin"] == b, "step_um"].to_numpy(dtype=np.float64)
        p99_vals.append(float(np.percentile(sub, 99)) if len(sub) > 0 else 0.0)
        max_vals.append(float(np.max(sub)) if len(sub) > 0 else 0.0)
    xb = np.arange(len(bin_labels))
    ax4.bar(xb - 0.18, p99_vals, width=0.36, label="p99 step", color="#9467bd")
    ax4.bar(xb + 0.18, max_vals, width=0.36, label="max step", color="#8c564b", alpha=0.7)
    ax4.axhline(5.0, color="red", ls="--", lw=0.9, label="5.0 µm threshold")
    ax4.set_xticks(xb)
    ax4.set_xticklabels(bin_labels)
    ax4.set_ylabel("Step displacement (µm)")
    ax4.set_title("Adjacent-Frame Step Length by Cell-Count Bin")
    ax4.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run T6 per-embryo QC diagnostics and generate QC report.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--frame-residuals", type=str, default=None, help="Path to frame_residuals.csv.")
    parser.add_argument("--report-path", type=str, default=None, help="Output QC markdown report path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # R3: capture git status BEFORE writing the tracked QC markdown report
    git_info = get_git_info(cfg.repo_root)

    traj_csv = cfg.derived_dir / "trajectories.csv"
    traj_df = pd.read_csv(traj_csv)
    embryos = sorted(traj_df["embryo"].unique().tolist())

    res_csv = (
        Path(args.frame_residuals).resolve()
        if args.frame_residuals
        else find_latest_frame_residuals(cfg.runs_dir, required_embryos=embryos)
    )
    if res_csv is None or not res_csv.is_file():
        raise FileNotFoundError(
            f"No frame_residuals.csv covering all {len(embryos)} embryos found under {cfg.runs_dir / 'run_registration'}"
        )
    frame_res_df = pd.read_csv(res_csv)

    steps_df = compute_step_displacements(traj_df)

    # Top 20 jumps > 5 um across all 17 embryos (sorted descending by displacement)
    jumps_gt5 = steps_df[steps_df["step_um"] > 5.0].sort_values("step_um", ascending=False).reset_index(drop=True)
    top20_jumps = jumps_gt5.head(20)

    run_dir = create_run_dir(cfg.runs_dir, "run_qc")
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    input_files: list[Path] = [traj_csv, res_csv]
    output_files: list[Path] = []

    qc_records: list[dict[str, Any]] = []
    for emb in embryos:
        tx_path = cfg.derived_dir / "transforms" / f"{emb}.json"
        input_files.append(tx_path)
        tx = json.loads(tx_path.read_text(encoding="utf-8"))

        e_traj = traj_df[traj_df["embryo"] == emb]
        e_steps = steps_df[steps_df["embryo"] == emb]
        e_res = frame_res_df[frame_res_df["embryo"] == emb] if not frame_res_df.empty else pd.DataFrame()

        n_frames = int(e_traj["frame"].nunique())
        min_frame = int(e_traj["frame"].min())
        max_frame = int(e_traj["frame"].max())
        last_frame_cells = int((e_traj["frame"] == max_frame).sum())
        frame_t0 = int(tx["frame_t0"])
        frames_before_t0 = int(e_traj.loc[e_traj["frame"] < frame_t0, "frame"].nunique())
        seg_lost_overall = float(e_traj["seg_lost"].mean())

        # seg_lost fraction by time quartiles / coarse windows
        f_lost = e_traj.groupby("frame")["seg_lost"].mean()
        seg_lost_max_frame = int(f_lost.idxmax())
        seg_lost_max_frac = float(f_lost.max())

        # Step p99 by cell-count bin
        step_p99_bins: dict[str, dict[str, float | int | None]] = {}
        for b_label, _, _ in CELL_COUNT_BINS:
            sub = e_steps.loc[e_steps["cell_bin"] == b_label, "step_um"].to_numpy(dtype=np.float64)
            step_p99_bins[b_label] = {
                "n_steps": int(len(sub)),
                "p99_um": float(np.percentile(sub, 99)) if len(sub) > 0 else None,
                "max_um": float(np.max(sub)) if len(sub) > 0 else None,
            }

        e_jumps_gt5 = e_steps[e_steps["step_um"] > 5.0].sort_values("step_um", ascending=False)

        png_path = fig_dir / f"{emb}_qc.png"
        plot_embryo_qc_page(emb, e_traj, e_steps, e_res, tx, png_path)
        output_files.append(png_path)
        rel_png = png_path.relative_to(cfg.repo_root)

        qc_records.append(
            {
                "embryo": emb,
                "n_frames": n_frames,
                "min_frame": min_frame,
                "max_frame": max_frame,
                "last_frame_cells": last_frame_cells,
                "frame_t0": frame_t0,
                "frames_before_t0": frames_before_t0,
                "seg_lost_overall_frac": seg_lost_overall,
                "seg_lost_max_frame": seg_lost_max_frame,
                "seg_lost_max_frac": seg_lost_max_frac,
                "t3_rmse_um": tx["affine_fit"]["rmse_um"],
                "t3_binned_residuals": tx["affine_fit"]["binned_residuals"],
                "drift": tx["drift"],
                "step_p99_bins": step_p99_bins,
                "n_jumps_gt5": int(len(e_jumps_gt5)),
                "figure_path": str(rel_png),
            }
        )

    qc_json = run_dir / "qc_summary.json"
    summary_payload = {
        "n_embryos": len(embryos),
        "total_jumps_gt5": int(len(jumps_gt5)),
        "top20_jumps_gt5": top20_jumps.to_dict(orient="records"),
        "embryos": qc_records,
    }
    qc_json.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    output_files.append(qc_json)

    # Render markdown QC report (Section 5 T6)
    report_path = (
        Path(args.report_path).resolve()
        if args.report_path
        else (cfg.reports_dir / "2026-11-24-M0-qc-gemini.md")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    rel_run_dir = run_dir.relative_to(cfg.repo_root)
    lines: list[str] = [
        "# M0 质量控制报告（T6，Gemini）",
        "",
        "- **生成脚本**：`scripts/run_qc.py`",
        f"- **运行清单**：`{rel_run_dir}/manifest.json`",
        f"- **数据目录**：`data/derived/`（17 个胚胎，`Sample04`–`Sample20`）",
        "",
        "---",
        "",
        "## 1. 全量异常跳变汇总（相邻帧位移 > 5 µm，按位移降序前 20 条）",
        "",
        f"全部 17 个胚胎中共检出 **{len(jumps_gt5)}** 次相邻帧位移超过 5.0 µm 的记录（列出全部前 {len(top20_jumps)} 条）：",
        "",
        "| 排名 | 胚胎 | 细胞 | 帧转换 | t_min (min) | 细胞数 | 位移 (µm) |",
        "|---:|---|---|---|---:|---:|---:|",
    ]
    for rank, row in enumerate(top20_jumps.itertuples(index=False), start=1):
        lines.append(
            f"| {rank} | {row.embryo} | `{row.cell}` | {row.prev_frame}→{row.frame} | "
            f"{row.t_min:+.2f} | {row.n_cd_cells} | {row.step_um:.3f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 17 个胚胎步长 99% 分位数（按细胞数分箱，µm）",
            "",
            "| 胚胎 | 总帧数 | 末帧细胞数 | t0 帧号 | t0 前帧数 | seg_lost% | p99 (<16) | p99 (16–64) | p99 (64–180) | p99 (>180) | >5µm 次数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rec in qc_records:
        def _fmt_p99(b: str) -> str:
            v = rec["step_p99_bins"][b]["p99_um"]
            return f"{v:.3f}" if v is not None else "—"

        lines.append(
            f"| {rec['embryo']} | {rec['n_frames']} | {rec['last_frame_cells']} | "
            f"{rec['frame_t0']} | {rec['frames_before_t0']} | {100.0 * rec['seg_lost_overall_frac']:.2f}% | "
            f"{_fmt_p99('<16')} | {_fmt_p99('16-64')} | {_fmt_p99('64-180')} | {_fmt_p99('>180')} | "
            f"{rec['n_jumps_gt5']} |"
        )

    lines.extend(["", "---", "", "## 3. 逐胚胎质量控制页", ""])
    for rec in qc_records:
        lines.extend(
            [
                f"### {rec['embryo']}",
                "",
                f"- **概览**：共 `{rec['n_frames']}` 帧（帧 `{rec['min_frame']}..{rec['max_frame']}`），"
                f"末帧 `{rec['last_frame_cells']}` 个细胞；`frame_t0 = {rec['frame_t0']}`，"
                f"t0 之前有 `{rec['frames_before_t0']}` 帧。",
                f"- **膜分割丢失（`seg_lost`）**：全时程平均 `{100.0 * rec['seg_lost_overall_frac']:.2f}%`，"
                f"峰值出现在第 `{rec['seg_lost_max_frame']}` 帧（`{100.0 * rec['seg_lost_max_frac']:.2f}%`）。",
                f"- **T3 配准整体 RMSE**：`{rec['t3_rmse_um']:.4f} µm`。",
                f"- **质控图路径**：`{rec['figure_path']}`",
                "",
                "| 细胞数分箱 | T3 帧数 | T3 池化 RMSE (µm) | T3 帧 RMSE 中位 (µm) | 步长 p99 (µm) | 步长最大 (µm) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for b_label, _, _ in CELL_COUNT_BINS:
            tb = rec["t3_binned_residuals"][b_label]
            sb = rec["step_p99_bins"][b_label]
            p_rmse = f"{tb['pooled_rmse_um']:.3f}" if tb["pooled_rmse_um"] is not None else "—"
            m_rmse = f"{tb['frame_rmse_median_um']:.3f}" if tb["frame_rmse_median_um"] is not None else "—"
            p99 = f"{sb['p99_um']:.3f}" if sb["p99_um"] is not None else "—"
            mx = f"{sb['max_um']:.3f}" if sb["max_um"] is not None else "—"
            lines.append(f"| {b_label} | {tb['n_frames']} | {p_rmse} | {m_rmse} | {p99} | {mx} |")

        lines.extend(
            [
                "",
                "**体轴后期 PCA 漂移（仅报告，不修正坐标；注：盖玻片沿 LR 压缩故 PC1≈AP、PC2≈DV、PC3≈LR，表中同时列任务说明原列的 `PC3 vs e_dv`）**：",
                "",
                "| 目标时刻 (min) | 匹配帧 | 实际 t_min | 细胞数 | PC1 vs e_ap (°) | PC2 vs e_dv (°) | PC3 vs e_lr (°) | PC3 vs e_dv (°) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d in rec["drift"]:
            if d["skipped"]:
                lines.append(f"| {d['target_min']:.0f} | — | — | 0 | 跳过 | 跳过 | 跳过 | 跳过 |")
            else:
                pc2_dv = d.get("pc2_dv_angle_deg")
                pc3_lr = d.get("pc3_lr_angle_deg")
                pc2_s = f"{pc2_dv:.2f}" if pc2_dv is not None else "—"
                pc3_lr_s = f"{pc3_lr:.2f}" if pc3_lr is not None else "—"
                lines.append(
                    f"| {d['target_min']:.0f} | {d['frame']} | {d['t_min']:.2f} | "
                    f"{d['n_cells']} | {d['pc1_ap_angle_deg']:.2f} | {pc2_s} | {pc3_lr_s} | {d['pc3_dv_angle_deg']:.2f} |"
                )
        lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_files.append(report_path)

    manifest_path = write_manifest(
        run_dir=run_dir,
        script_name="run_qc",
        repo_root=cfg.repo_root,
        params={"report_path": str(report_path), "frame_residuals": str(res_csv)},
        input_hashes=hash_paths(input_files),
        output_hashes=hash_paths(output_files),
        extra={"n_embryos": len(embryos), "total_jumps_gt5": int(len(jumps_gt5))},
        git_info=git_info,
    )
    print(f"Used frame residuals: {res_csv}")
    print(f"Wrote QC report: {report_path}")
    print(f"Generated {len(embryos)} QC figures in {fig_dir}")
    print(f"Total jumps > 5 um: {len(jumps_gt5)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
