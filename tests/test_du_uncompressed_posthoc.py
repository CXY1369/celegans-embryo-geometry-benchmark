"""Tests for the exploratory Du embryo geometry diagnostics."""

import importlib
import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from embryo4d.eval.constants import STAGES_MIN
from embryo4d.external import du_roll, du_uncompressed as u
from embryo4d.external.du2019 import DuAxes, axes_from_coordinates


@pytest.fixture
def posthoc():
    return importlib.import_module("embryo4d.external.du_uncompressed_posthoc")


@pytest.fixture
def cli():
    return importlib.import_module("scripts.run_du_uncompressed_posthoc")


@pytest.fixture
def template():
    return dict(zip(
        ("ABa", "ABb", "ABc", "Da", "Db", "Dc"),
        np.array([[2, 2, 1], [3, -1, 2], [5, 0, -3],
                  [-1, 1, 3], [-3, -3, 0], [-6, 2, -1]], dtype=float),
        strict=True,
    ))


def test_v1_open_axes_match(posthoc):
    for embryo in u.OPEN:
        expected = axes_from_coordinates(embryo, u.read_coordinates(embryo)[0])
        pd.testing.assert_frame_equal(
            posthoc.load_axes(embryo).traj_df, expected.traj_df, check_exact=True,
        )


def test_v1_bad_header(posthoc, tmp_path):
    track = u.track_path(u.OPEN[0], tmp_path)
    track.parent.mkdir()
    track.write_text("time\tcell_name\tY\tX\tZ\n1\tABa\t1\t2\t3\n")
    with pytest.raises(ValueError, match="header"):
        posthoc.load_axes(u.OPEN[0], tmp_path)


def test_v2_residual_axes_and_worst_cell(posthoc, template):
    held = dict(zip(template, du_roll.rotate(list(template.values()), -30), strict=True))
    held["ABa"][0] += 3
    result = posthoc.residuals(held, template, 30)
    assert result["n_common"] == 6
    assert result["rms_ap"] == pytest.approx(np.sqrt(1.25))
    assert result["rms_total"] == pytest.approx(result["rms_ap"])
    assert result["rms_lr"] == pytest.approx(0, abs=1e-12)
    assert result["rms_dv"] == pytest.approx(0, abs=1e-12)
    assert len(result["worst"]) == 5
    assert result["worst"][0] == {
        "cell": "ABa", "d": pytest.approx([2.5, 0, 0], abs=1e-12),
    }
    assert posthoc.residuals(held, template, 0)["rms_lr"] > 0.5


def test_v3_axial_slopes(posthoc, template):
    held = {name: point * [1.2, 1, 1] for name, point in template.items()}
    result = posthoc.residuals(held, template, 0)
    assert [result[f"slope_{axis}"] for axis in u.AXES_COLUMNS] == pytest.approx([1.2, 1, 1])


def test_v4_shared_centering(posthoc, template):
    held = {name: point + [4, 8, -5] for name, point in template.items()}
    baseline = posthoc.residuals(held, template, 0)
    held["E"] = [999, 999, 999]
    assert posthoc.residuals(held, {**template, "C": [-999, 500, 200]}, 0) == baseline


def test_v5_rigid_alignment(posthoc, template):
    axis = np.array([0, 3, 4]) / 5
    rotvec = np.radians(32) * axis
    held = dict(zip(template, Rotation.from_rotvec(rotvec).apply(list(template.values())),
                    strict=True))
    result = posthoc.rigid3d(held, template)
    assert result["rms_total"] == pytest.approx(0, abs=1e-12)
    assert np.radians(result["angle_deg"]) * np.array(result["axis"]) == pytest.approx(-rotvec)
    assert result["n_common"] == 6
    roll = du_roll.roll_angle(held, template)
    assert posthoc.residuals(held, template, roll.angle)["rms_total"] > 0.5


def test_v5_rigid_alignment_needs_three_common_cells(posthoc, template):
    held = {name: template[name] for name in ("ABa", "ABb")}
    result = posthoc.rigid3d(held, template)
    assert result["n_common"] == 2
    assert result["rms_total"] is result["angle_deg"] is result["axis"] is None
    assert result["reason"]


def test_v6_regional_roll(posthoc, template):
    # Rotate the observations opposite to the corrections we expect to recover.
    held = {name: du_roll.rotate([point], -20 if name.startswith("AB") else 10)[0]
            for name, point in template.items()}
    result = posthoc.regional_angles(held, template)
    for group, first, second in (
        ("lineage", "ab", "non_ab"), ("position", "ap_positive", "ap_nonpositive"),
    ):
        assert result[group][first] == {"angle": pytest.approx(20), "n_common": 3,
                                       "rho": pytest.approx(1)}
        assert result[group][second]["angle"] == pytest.approx(-10)
        assert result[group]["angle_diff"] == pytest.approx(30)


def test_v7_unestimable_region(posthoc, template):
    held = {name: point for name, point in template.items() if name != "ABa"}
    result = posthoc.regional_angles(held, template)
    for group, subset in (("position", "ap_positive"), ("lineage", "ab")):
        assert result[group][subset]["angle"] is None
        assert result[group][subset]["reason"] == "too_few_common"
        assert result[group][subset]["n_common"] == 2
        assert result[group]["angle_diff"] is None


def synthetic_axes(embryo, frames):
    rows = [(embryo, cell, frame, time, *point)
            for frame, time, points in frames for cell, point in points.items()]
    return DuAxes(embryo, 0, [], np.eye(3), pd.DataFrame(
        rows, columns=["embryo", "cell", "frame", "t_min", *u.AXES_COLUMNS],
    ))


def test_v8_time_scan(posthoc, template):
    frames = [
        (frame, float(frame), {cell: np.asarray(point) * [1 + 0.1 * (frame - 12), 1, 1]
                              for cell, point in template.items()})
        for frame in range(9, 14)
    ]
    frames.extend((stage, float(stage), template) for stage in STAGES_MIN[1:])
    axes = synthetic_axes(u.EVAL[0], frames)
    result = posthoc.time_scan(axes, {10: template})
    assert result["best_shift"] == {10: 2}
    assert set(result["by_shift"][10]) == {-1, 0, 1, 2, 3}
    optimum = result["by_shift"][10][2]
    assert optimum == {"rms_total": pytest.approx(0), "n_common": 6, "angle": pytest.approx(0)}
    assert result["by_shift"][10][0]["rms_total"] > 0.5


@pytest.mark.parametrize("shifts,expected", [((2, -2, 1, -1), -1), ((-1, 0, 1), 0)])
def test_v8_tie_break(posthoc, template, shifts, expected):
    frames = [(frame, float(frame), template) for frame in range(8, 13)]
    frames.extend((stage, float(stage), template) for stage in STAGES_MIN[1:])
    axes = synthetic_axes(u.EVAL[0], frames)
    assert posthoc.time_scan(axes, {10: template}, shifts)["best_shift"] == {10: expected}


def test_v9_cell_counts(posthoc):
    held, other_a, other_b = u.ALL[4], u.ALL[0], u.ALL[1]

    def make_axes(embryo, counts):
        return synthetic_axes(embryo, [
            (time, float(time), {str(i): [0, 0, 0] for i in range(count)})
            for time, count in zip((5, *STAGES_MIN), counts, strict=True)
        ])

    results = posthoc.cell_counts({
        held: make_axes(held, (7, 9, 14, *([14] * 18))),
        other_a: make_axes(other_a, (2, 8, 12, *([12] * 18))),
        other_b: make_axes(other_b, (3, 7, 11, *([11] * 18))),
    })
    assert results["by_stage"][held][10] == 9
    assert results["emb05_minus_other_median"][20] == 2.5
    assert results["first_reached_min"][held][8] == 10
    assert results["first_reached_min"][held][12] == 20
    assert results["first_reached_min"][held][24] is None


def test_v10_size_stats(posthoc):
    points = np.array([[2, 3, 4], [-2, -3, -4]], dtype=float) + [10, 12, 14]
    embryo = u.ALL[4]

    def stats(xyz):
        axes = synthetic_axes(embryo, [
            (stage, float(stage), dict(zip(("AB", "P1"), xyz, strict=True)))
            for stage in STAGES_MIN
        ])
        return posthoc.size_stats({embryo: axes})[embryo][10]

    assert stats(points) == pytest.approx({"std_ap": 2, "std_lr": 3, "std_dv": 4,
                                         "rms_transverse": 5})
    rotated = stats(du_roll.rotate(points, 47))
    assert rotated["std_ap"] == pytest.approx(2)
    assert rotated["rms_transverse"] == pytest.approx(5)
    assert rotated["std_lr"] != pytest.approx(3)


def test_v11_leave_one_out_summary(posthoc, tmp_path):
    for embryo, radii, control, corr in (
        (u.ALL[3], (2, 5), (0.8, 0.4), (0.5, 0.3)),
        (u.ALL[4], (4, 2), (0.6, 0.8), (0.7, 0.9)),
    ):
        stages = ("10", "20")
        rows = [{"generator": arm, "p3_local_by_stage": dict(zip(stages, values, strict=True))}
                for arm, values in zip(u.ARMS, (control, corr), strict=True)]
        (tmp_path / f"fold_{embryo}.json").write_text(json.dumps({
            "embryo": embryo, "r_s_centered_um": dict(zip(stages, radii, strict=True)), "rows": rows,
        }))
    summary = posthoc.leave_one_out_summary(tmp_path)
    for group, unit, expected in (
        ("all", "normalized", (0.65, 0.60, -0.05)),
        ("all", "um", (1.90, 1.775, -0.125)),
        ("without_emb05", "normalized", (0.60, 0.40, -0.20)),
        ("without_emb05", "um", (1.80, 1.25, -0.55)),
    ):
        assert summary[group][unit] == pytest.approx(dict(zip(
            (*u.ARMS, "mean_diff", "n_lower"), (*expected, 1), strict=True,
        )))
    assert summary["all"]["n_embryos"] == 2
    assert summary["without_emb05"]["n_embryos"] == 1


def test_v12_refuses_existing_output(cli, tmp_path):
    path = tmp_path / "residuals.json"
    path.write_text("preserve")
    with pytest.raises(FileExistsError):
        cli.diagnose(tmp_path)
    assert path.read_text() == "preserve"


def test_v12_refuses_protected_directory(cli, monkeypatch, tmp_path):
    protected = tmp_path / "registered"
    protected.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(protected, target_is_directory=True)
    monkeypatch.setattr(u, "BASE_DIR", protected)
    for path in (protected / "nested", alias / "nested"):
        with pytest.raises(ValueError, match="protected"):
            cli.diagnose(path)
    assert list(protected.iterdir()) == []


def test_v13_source_guard():
    paths = (u.REPO_ROOT / "src/embryo4d/external/du_uncompressed_posthoc.py",
             u.REPO_ROOT / "scripts/run_du_uncompressed_posthoc.py")
    for path in paths:
        source = path.read_text()
        for forbidden in ("open_once", "execute(", "build_lock", "write_lock", "_ISSUED"):
            assert forbidden not in source
