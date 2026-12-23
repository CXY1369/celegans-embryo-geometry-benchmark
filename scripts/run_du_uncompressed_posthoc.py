#!/usr/bin/env python3
"""Run exploratory Du embryo diagnostics without changing registered results."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from embryo4d.external import du_roll, du_uncompressed as u
from embryo4d.external import du_uncompressed_posthoc as posthoc
from embryo4d.external.du_confirm import _write_json
from embryo4d.manifest import get_git_info, sha256_file


OUT_DIR = u.REPO_ROOT / "runs/du_uncompressed_posthoc/emb05"
PRODUCTS = (
    "residuals", "rigid3d", "regional", "time_scan", "cell_counts",
    "size_stats", "loo_summary", "provenance",
)


def _check_outputs(out_dir: Path) -> Path:
    u.guard_path(out_dir, output=True)
    resolved = out_dir.resolve()
    if (out_dir.absolute().is_relative_to(u.BASE_DIR)
            or resolved.is_relative_to(u.BASE_DIR.resolve())):
        raise ValueError("The registered uncompressed confirmation directory is protected")
    for name in PRODUCTS:
        path = resolved / f"{name}.json"
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return resolved


def _print_table(outputs):
    print("事后探索 | RMS (µm) | median best shift (frames)")
    print(f"{'embryo':<20} {'AP':>8} {'LR':>8} {'DV':>8} {'roll':>8} {'rigid3d':>8} {'k':>6}")
    for embryo, stages in outputs["residuals"].items():
        if "failure" in stages:
            print(f"{embryo:<20} failed: {stages['failure']}")
            continue
        rms = [mean(row[key] for row in stages.values())
               for key in ("rms_ap", "rms_lr", "rms_dv", "rms_total")]
        rigid = mean(row["rms_total"] for row in outputs["rigid3d"][embryo].values())
        shifts = [k for k in outputs["time_scan"][embryo]["best_shift"].values() if k is not None]
        shift = f"{median(shifts):.1f}" if shifts else "NA"
        print(f"{embryo:<20}" + "".join(f" {value:8.3f}" for value in [*rms, rigid]) + f" {shift:>6}")


def diagnose(out_dir: Path):
    destination = _check_outputs(out_dir)
    started_utc = datetime.now(timezone.utc).isoformat()
    provenance = {
        **get_git_info(u.REPO_ROOT),
        "started_utc": started_utc,
        "input_sha256": {e: sha256_file(u.track_path(e, u.RAW_DIR)) for e in u.ALL},
        "angle_max_abs_diff_deg": {},
        "fold_failures": {},
    }
    axes = {embryo: posthoc.load_axes(embryo) for embryo in u.ALL}
    outputs = {name: {} for name in PRODUCTS[:4]}
    for embryo in u.EVAL:
        held = axes[embryo]
        donors = {name: donor for name, donor in axes.items() if name != embryo}
        try:
            angles = u.fold_angles(donors, held)
        except u.FoldFailure as exc:
            failure = {"step": exc.step, "stage": exc.stage, "reason": exc.reason}
            provenance["fold_failures"][embryo] = failure
            for output in outputs.values():
                output[embryo] = {"failure": failure}
            continue

        registered = u.read_json(posthoc.REGISTERED_RUN / f"fold_{embryo}.json")["angles"][embryo]
        positions = u._stage_positions(held)
        residual, rigid, regional, diffs = {}, {}, {}, []
        for stage in u.STAGES_MIN:
            cells, template = positions[stage], angles.templates[stage]
            angle = angles.held[stage]
            diff = abs(du_roll.wrap(angle - registered[str(stage)]["angle"]))
            assert diff < 1e-6, f"{embryo} stage {stage}: registered roll differs by {diff} degrees"
            diffs.append(diff)
            residual[stage] = {
                **posthoc.residuals(cells, template, angle),
                "angle": angle,
                "rho": angles.fits[embryo][stage].rho,
            }
            rigid[stage] = posthoc.rigid3d(cells, template)
            regional[stage] = posthoc.regional_angles(cells, template)
        provenance["angle_max_abs_diff_deg"][embryo] = max(diffs)
        outputs["residuals"][embryo] = residual
        outputs["rigid3d"][embryo] = rigid
        outputs["regional"][embryo] = regional
        outputs["time_scan"][embryo] = posthoc.time_scan(held, angles.templates)

    outputs.update(cell_counts=posthoc.cell_counts(axes), size_stats=posthoc.size_stats(axes),
                   loo_summary=posthoc.leave_one_out_summary(), provenance=provenance)
    _check_outputs(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    # Serialize everything first. Hard-link publication refuses existing files atomically.
    with TemporaryDirectory(dir=destination) as staging:
        for name, payload in outputs.items():
            _write_json(Path(staging) / f"{name}.json", payload)
        for name in outputs:
            filename = f"{name}.json"
            (destination / filename).hardlink_to(Path(staging) / filename)
    _print_table(outputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("emb05")
    parser.parse_args(argv)
    try:
        diagnose(OUT_DIR)
    except (OSError, ValueError, AssertionError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
