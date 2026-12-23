import csv
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from embryo4d.audit import dataset_diff
from embryo4d.config import load_config
from embryo4d.external import cmap, du2019, du_uncompressed, zenodo50
from embryo4d.io import harmonized as hm


OPEN = {
    "CS": tuple(f"Sample{i:02d}" for i in range(4, 21)),
    "SD1": tuple(f"Sample{i:02d}" for i in range(4, 50)),
    "DUc": ("EMB01", "EMB02", "EMB03", "EMB04", "EMB05", "EMB06"),
    "DUu": ("uncompressed-EMB01", "uncompressed-EMB02"),
    "ZD": (
        "ZD_BV82_WT_20110419_3_s1_emb1", "ZD_RW10348_WT_20110126_2_s1_emb2",
        "ZD_RW10425_WT_20100412_2_s1_emb1", "ZD_RW10434_20110126_2_s3_emb1",
        "ZD_RW10714_WT_20110724_1_s1_emb1",
    ),
    "CMm": ("MT_lag-1_Sample1", "MT_lag-1_Sample2", "MT_pop-1_Sample1", "MT_pop-1_Sample2"),
}
FIELDS = ("source", "embryo", "cell", "frame", "t_min", "ap", "lr", "dv", "unit")
FLOATS = ("t_min", "ap", "lr", "dv")
SEG = ["seg_x", "seg_y", "seg_z"]
NATIVE_POSITIONS = [(1, "ABa", (37, 19, 5)), (2, "ABp", (13, 47, 9))]
QC_FIELDS = (
    "source", "embryo", "dt_min", "frames_missing", "n_frames", "max_cells", "t4_last",
    "chirality_ok", "chirality_method", "chirality_frames", "chirality_na_reason",
    "imaging_group", "paired_cs",
)
SEALED_ZD = "ZD_RW10714_WT_20110724_1_s1_emb2"
# Expected archive locations are independent of the adapter's member-construction logic.
ZD_MEMBERS = dict(zip(OPEN["ZD"], (
    "WT_edited/ZD_BV82_WT_20110419_3/ZD_BV82_WT_20110419_3_s1_emb1_edited.zip",
    "WT_edited/ZD_RW10348_WT_20110126_2/ZD_RW10348_WT_20110126_2_s1_emb2_edited.zip",
    "WT_edited/ZD_RW10425_WT_20100412_2/ZD_RW10425_WT_20100412_2_s1_emb1_edited.zip",
    "WT_edited/ZD_RW10434_20110126_2/ZD_RW10434_20110126_2_s3_emb1_edited.zip",
    "WT_edited/ZD_RW10714_WT_20110724_1/ZD_RW10714_WT_20110724_1_s1_emb1_edited.zip",
), strict=True))
SEALED_MEMBER = "WT_edited/ZD_RW10714_WT_20110724_1/ZD_RW10714_WT_20110724_1_s1_emb2_edited.zip"


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _du_file(path):
    rows = ["time\tcell_name\tX\tY\tZ"]
    rows.extend("\t".join(map(str, (frame, cell, *xyz))) for frame, cell, xyz in NATIVE_POSITIONS)
    _write(path, ("\n".join(rows) + "\n").encode())


def _zd_member():
    stream = BytesIO()
    with ZipFile(stream, "w") as inner:
        for frame, cell, xyz in NATIVE_POSITIONS:
            payload = ",".join(map(str, (1, 1, 0, 0, 0, *xyz, 0, cell))) + "\n"
            inner.writestr(f"nuclei/t{frame:03d}-nuclei", payload)
    return stream.getvalue()


@pytest.fixture
def native_inputs(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    duc = root / "duc"
    duu = root / "duu"
    zd = root / "outer.zip"
    cm = root / "cm"
    _du_file(duc / "extracted/WT-EMB01.txt")
    _du_file(duu / "extracted/uncompressed-EMB01.txt")
    with ZipFile(zd, "w") as outer:
        outer.writestr(ZD_MEMBERS[OPEN["ZD"][0]], _zd_member())
    embryo = OPEN["CMm"][0]
    (cm / embryo).mkdir(parents=True)
    for frame, cell, xyz in NATIVE_POSITIONS:
        with (cm / embryo / f"{embryo}_{frame:03d}_nucLoc.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(cmap.HEADER)
            values = dict(nucleus_label=1, nucleus_name=cell, x_256=xyz[0], y_356=xyz[1],
                          z_214=xyz[2], volume=0, surface=0, note="")
            writer.writerow(values[column] for column in cmap.HEADER)
    monkeypatch.setattr(du2019, "RAW_DIR", duc)
    return {"DUc": (du2019.read_du_coordinates, {}, lambda data: data),
            "DUu": (du_uncompressed.read_coordinates, {"root": duu}, lambda data: data[0]),
            "ZD": (zenodo50.read_coordinates, {"archive": zd}, lambda data: data),
            "CMm": (cmap.read_coordinates, {"root": cm}, lambda data: data.kept)}


# 1. Exercise the four actual parsers using the same asymmetric native coordinates.
@pytest.mark.parametrize(("source", "columns", "scale"), [
    ("DUc", ("X", "Y", "Z"), (0.22, 0.22, 1.0)),
    ("DUu", ("X", "Y", "Z"), (0.22, 0.22, 1.0)),
    ("ZD", (5, 6, 7), (0.254, 0.254, 1.0)),
    ("CMm", ("x_256", "y_356", "z_214"), 0.18),
])
def test_native_coordinates(native_inputs, source, columns, scale):
    reader, kwargs, unwrap = native_inputs[source]
    raw = reader(OPEN[source][0], **kwargs)
    data = unwrap(raw).sort_values(["frame", "cell"])
    assert len(data) == 2
    assert set(zip(data.frame, data.cell, strict=True)) == {(1, "ABa"), (2, "ABp")}
    native = np.asarray([xyz for _, _, xyz in NATIVE_POSITIONS], dtype=np.float64)
    assert np.array_equal(data[SEG].to_numpy(), native * scale)
    assert hm.SOURCES[source].native_columns == columns
    assert hm.SOURCES[source].seg_mapping == dict(zip(columns, SEG, strict=True))
    if source == "DUu":
        assert raw[1].columns.tolist() == ["embryo", "frame", "cell", "raw_z"]
    if source == "CMm":
        x_256 = np.array([37, 13], dtype=np.float64)
        assert np.array_equal(data["seg_x"].to_numpy(), x_256 * 0.18)


# 2. Constant values and types are checked against their owners.
def test_source_constants():
    cfg = load_config()
    expected = {
        "CS": (cfg.seg_voxel_um, cfg.dt_min_group1, True, "body_axis"),
        "SD1": (None, None, True, "normalized_template"),
        "DUc": (du2019.VOXEL_UM, du2019.DT_DU, True, "body_axis"),
        "DUu": (du_uncompressed.VOXEL_UM, du2019.DT_DU, False, "body_axis"),
        "ZD": (zenodo50.VOXEL_UM, zenodo50.DT_MIN, True, "body_axis"),
        "CMm": (cmap.VOXEL_UM, {e: cmap.DT[e] for e in OPEN["CMm"]}, False, "body_axis"),
    }
    assert set(hm.SOURCES) == set(expected)
    assert du_uncompressed.VOXEL_UM == du2019.VOXEL_UM
    assert zenodo50.DT_MIN == du2019.DT_DU
    for source, (scale, dt, compressed, coord_kind) in expected.items():
        spec = hm.SOURCES[source]
        assert spec.scale_um == scale and type(spec.scale_um) is type(scale)
        assert spec.dt_min == dt and type(spec.dt_min) is type(dt)
        assert spec.compressed is compressed
        assert spec.coord_kind == coord_kind


def _trajectory(source, embryo):
    data = pd.DataFrame({
        "embryo": [embryo] * 3, "frame": [2, 1, 1], "cell": ["ABp", "P2", "ABa"],
        "t_min": [np.nan, -0.125, -0.0], "ap": [-0.0, 1.1234567890123457, 5.1],
        "lr": [np.inf, -1e-19, 6.2], "dv": [9.3, -np.inf, np.nan],
        "cd_x": [1, 2, 3], "imaging_group": [1, 1, 1],
    }, index=[10, 30, 20])
    return data.drop(columns="t_min") if source == "SD1" else data


def _fake_loader(source, embryo):
    return _trajectory(source, embryo), None, {}


# 3. Observe the names the callers actually resolve, within a narrow patch window.
def test_whitelist_precedes_all_io(native_inputs, monkeypatch):
    assert {s: set(spec.open_embryos) for s, spec in hm.SOURCES.items()} == {
        s: set(embryos) for s, embryos in OPEN.items()
    }
    calls = Counter()

    def watch(owner, name, function=None):
        original = getattr(owner, name) if function is None else function

        def counted(*args, **kwargs):
            calls[owner.__name__, name] += 1
            return original(*args, **kwargs)

        return counted

    readers = {
        "DUc": (du2019, "read_du_coordinates"),
        "DUu": (du_uncompressed, "read_coordinates"),
        "ZD": (zenodo50, "read_coordinates"),
        "CMm": (cmap, "read_coordinates"),
    }

    def load(source, embryo):
        owner, name = readers[source]
        getattr(owner, name)(embryo, **native_inputs[source][1])
        hm.sha256_file(du2019.RAW_DIR / "extracted/WT-EMB01.txt")
        return _fake_loader(source, embryo)

    forbidden = (("DUc", "EMB07"), ("DUu", "uncompressed-EMB03"), ("ZD", SEALED_ZD),
                 ("CMm", "WT_Sample1"), ("Unknown", "Sample04"), ("CMw", "WT_Sample1"))
    exceptions = []
    with monkeypatch.context() as patches:
        for owner, name in (*readers.values(), (hm, "sha256_file"), (zenodo50, "ZipFile")):
            patches.setattr(owner, name, watch(owner, name))
        patches.setattr(dataset_diff, "load_source", watch(dataset_diff, "load_source", load))
        for source, embryo in forbidden:
            with pytest.raises(Exception) as captured:
                hm.export_embryo(source, embryo)
            exceptions.append(captured.value)
        forbidden_calls = calls.copy()
        for source in readers:
            assert len(hm.export_embryo(source, OPEN[source][0])) == 3
    assert all(type(exc) is ValueError for exc in exceptions)
    assert forbidden_calls == Counter()
    assert calls == Counter({
        (dataset_diff.__name__, "load_source"): 4,
        (hm.__name__, "sha256_file"): 4,
        (zenodo50.__name__, "ZipFile"): 2,
        **{(owner.__name__, name): 1 for owner, name in readers.values()},
    })


def _assert_float_bits(actual, expected):
    actual = actual.to_numpy()
    expected = expected.to_numpy()
    assert actual.dtype == expected.dtype == np.dtype("float64")
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    finite = np.isfinite(expected)
    assert np.array_equal(np.isfinite(actual), finite)
    assert actual[finite].tobytes() == expected[finite].tobytes()
    assert np.array_equal(np.isposinf(actual), np.isposinf(expected))
    assert np.array_equal(np.isneginf(actual), np.isneginf(expected))


# 4. The export projects and sorts without mutating the loader's table.
@pytest.mark.parametrize("source", ["CS", "SD1"])
def test_export_preserves_values_and_dtypes(source):
    embryo = OPEN[source][0]
    data = _trajectory(source, embryo)
    before = data.copy(deep=True)
    out = hm.export_embryo(source, embryo, loader=lambda *_: (data, None, {}))
    assert tuple(out.columns) == hm.FIELDS == FIELDS
    assert out.index.equals(pd.RangeIndex(3))
    assert out["frame"].dtype == np.dtype("int64")
    assert list(zip(out.frame, out.cell, strict=True)) == [(1, "ABa"), (1, "P2"), (2, "ABp")]
    assert set(out.source) == {source}
    assert set(out.unit) == {"normalized_um" if source == "SD1" else "um"}
    aligned = before.set_index(["frame", "cell"]).loc[out.set_index(["frame", "cell"]).index]
    for field in FLOATS:
        if field not in aligned:
            assert out[field].isna().all() and out[field].dtype == np.dtype("float64")
        else:
            _assert_float_bits(out[field], aligned[field])
    pd.testing.assert_frame_equal(data, before, check_exact=True)
    with pytest.raises(ValueError, match="Missing export columns"):
        hm.export_embryo(source, embryo, loader=lambda *_: (data.drop(columns="dv"), None, {}))


def _qc_input():
    return pd.DataFrame(
        dict(dataset=source, embryo=embryo, dt_min=1.25, frames_missing=2, n_frames=24,
             max_cells=16, t4_last=3.75, chirality_ok=[True, False, None][i % 3],
             chirality_method="fixture", chirality_frames=["007", "aba=8;abp=10", None][i % 3],
             chirality_na_reason="缺少地标" if i % 3 == 2 else None,
             imaging_group=2.0 if source == "SD1" else None, extra="discard")
        for source, embryos in OPEN.items() for i, embryo in enumerate(embryos)
    )


@pytest.fixture
def build_inputs(tmp_path, monkeypatch):
    repo = tmp_path.resolve() / "repo"
    roots = {"repo_root": repo, **{
        s: repo / "fixture" / s for s in ("CS", "SD1", "DUc", "DUu", "CMm")
    }, "ZD": repo / "fixture/outer.zip", "H1": repo / "fixture/per_embryo.csv"}
    out = repo / "data/derived/harmonized"
    out.parent.mkdir(parents=True)
    files = {
        "CS": [_write(roots["CS"] / name, name.encode())
               for name in ("trajectories.csv", "cells.csv")],
        "SD1": [_write(roots["SD1"] / f"frame_{i:03d}.csv", f"sd1 frame {i}".encode())
                for i in range(1, 55)],
        "DUc": [_write(roots["DUc"] / f"WT-{e}.txt", e.encode()) for e in OPEN["DUc"]],
        "DUu": [_write(roots["DUu"] / "extracted" / f"{e}.txt", e.encode()) for e in OPEN["DUu"]],
        "CMm": [_write(roots["CMm"] / e / f"{e}_{i:03d}_nucLoc.csv", f"{e}:{i}".encode())
                for e in OPEN["CMm"] for i in (1, 2)],
        "H1": [roots["H1"]],
    }
    _qc_input().to_csv(roots["H1"], index=False)
    zip_payloads = {member: _zd_member() for member in ZD_MEMBERS.values()}
    with ZipFile(roots["ZD"], "w") as outer:
        for member, payload in zip_payloads.items():
            outer.writestr(member, payload)
        outer.writestr(SEALED_MEMBER, b"sealed synthetic member")
    decoys = [_write(roots["DUc"] / "WT-EMB07.txt", b"sealed synthetic compressed"),
              _write(roots["DUu"] / "extracted/uncompressed-EMB03.txt", b"sealed synthetic uncompressed"),
              _write(roots["CMm"] / "WT_Sample1/WT_Sample1_001_nucLoc.csv", b"sealed synthetic CMap")]
    git = {"commit": "a" * 40, "dirty": True}
    monkeypatch.setattr(hm, "_git_info", lambda path: git if path == repo else pytest.fail(str(path)))
    return roots, out, files, zip_payloads, decoys, git


# 5. Round-trip the CSV format, including the dictionary's independently specified content.
def test_build_round_trip(build_inputs):
    roots, out, _, _, _, git = build_inputs
    manifest = hm.build_all(out, roots=roots, loader=_fake_loader)
    assert manifest == json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["git"] == git
    assert manifest["cs_config"] == {"seg_voxel_um": 0.25, "dt_min_group1": 1.39}
    assert manifest["sources"] == {
        source: {"embryos": len(embryos), "rows": 3 * len(embryos)}
        for source, embryos in OPEN.items()
    }
    for source, embryos in OPEN.items():
        read = pd.read_csv(out / f"traj_{source}.csv", dtype=dict.fromkeys(FLOATS, str),
                           keep_default_na=False)
        assert tuple(read.columns) == FIELDS
        assert set(read.embryo) == set(embryos)
        assert set(read.source) == {source}
        assert not read.duplicated(["embryo", "frame", "cell"]).any()
        if source != "SD1":
            assert {"nan", "-0x0.0p+0"} <= set(read.t_min)
        assert {"inf", "-inf"} <= set(read.loc[:, list(FLOATS)].to_numpy().ravel())
        for embryo in embryos:
            actual = read.loc[read.embryo.eq(embryo)].set_index(["frame", "cell"])
            expected = _trajectory(source, embryo).set_index(["frame", "cell"])
            if source == "SD1":
                expected["t_min"] = np.nan
            assert set(actual.index) == set(expected.index)
            for field in FLOATS:
                _assert_float_bits(actual[field].map(float.fromhex), expected.loc[actual.index, field])
    raw_mapping = {"X": "seg_x", "Y": "seg_y", "Z": "seg_z"}
    expected = {
        "CS": (None, None, 0.25, 1.39, "um"),
        "SD1": (None, None, None, None, "normalized_um"),
        "DUc": (("X", "Y", "Z"), raw_mapping, (0.22, 0.22, 1.0), 1.25, "um"),
        "DUu": (("X", "Y", "Z"), raw_mapping, (0.22, 0.22, 1.0), 1.25, "um"),
        "ZD": ((5, 6, 7), {5: "seg_x", 6: "seg_y", 7: "seg_z"}, (0.254, 0.254, 1.0), 1.25, "um"),
        "CMm": (("x_256", "y_356", "z_214"), {"x_256": "seg_x", "y_356": "seg_y", "z_214": "seg_z"},
                0.18, {"MT_lag-1_Sample1": 1.449, "MT_lag-1_Sample2": 1.449,
                       "MT_pop-1_Sample1": 1.44, "MT_pop-1_Sample2": 1.44}, "um"),
    }
    dictionary = pd.read_csv(out / "dictionary.csv", dtype=str, keep_default_na=False)
    dictionary = dictionary.set_index(["source", "field"])
    assert dictionary.index.is_unique
    assert set(dictionary.index) == {(source, field) for source in expected for field in FIELDS}
    for (source, field), row in dictionary.iterrows():
        native, mapping, scale, dt, unit = expected[source]
        assert row.native_columns == repr(native)
        assert row.seg_mapping == repr(mapping)
        assert row.scale_um == repr(scale)
        assert row.dt_min == repr(dt)
        assert row.unit == unit
        assert row.open_embryos == repr(OPEN[source])
        assert row.encoding == ("float.hex" if field in FLOATS else "CSV")
    assert pd.read_csv(out / "landmark_failures.csv").empty
    outputs = [*(f"traj_{s}.csv" for s in OPEN), "qc.csv", "dictionary.csv", "landmark_failures.csv"]
    assert manifest["outputs"] == {
        name: sha256((out / name).read_bytes()).hexdigest() for name in outputs
    }
    assert not out.with_suffix(".tmp").exists()


# 6. Preserve any existing destinations and reject publication of an incomplete build.
@pytest.mark.parametrize("where", ["final", "temporary"])
@pytest.mark.parametrize("sentinel", [False, True])
def test_build_does_not_reuse_existing_directories(build_inputs, where, sentinel):
    roots, out, *_ = build_inputs
    temporary = out.with_suffix(".tmp")
    existing = out if where == "final" else temporary
    existing.mkdir()
    if sentinel:
        (existing / "keep").write_bytes(b"sentinel")
    with pytest.raises(FileExistsError):
        hm.build_all(out, roots=roots, loader=_fake_loader)
    assert list(existing.iterdir()) == ([existing / "keep"] if sentinel else [])
    if sentinel:
        assert (existing / "keep").read_bytes() == b"sentinel"
    assert not (temporary if where == "final" else out).exists()


def test_build_rejects_partial_results(build_inputs):
    roots, out, *_ = build_inputs
    calls = []
    failure = RuntimeError("third source failed")

    def loader(source, embryo):
        calls.append(source)
        if source == "DUc":
            raise failure
        return _fake_loader(source, embryo)

    with pytest.raises(RuntimeError) as captured:
        hm.build_all(out, roots=roots, loader=loader)
    assert captured.value is failure
    assert list(dict.fromkeys(calls)) == ["CS", "SD1", "DUc"]
    assert not out.exists()
    assert (out.with_suffix(".tmp") / "traj_SD1.csv").is_file()


@pytest.mark.parametrize("case", ["runs", "traversal", "derived", "link", "parent_link", "dangling"])
def test_build_rejects_unsafe_output(build_inputs, case):
    roots, out, *_ = build_inputs
    repo = roots["repo_root"]
    runs = repo / "runs"
    runs.mkdir()
    sentinel = _write(runs / "keep", b"sentinel")
    if case == "runs":
        dest = runs / "output"
    elif case == "traversal":
        dest = out.parent / "../../runs/output"
    elif case == "derived":
        dest = out.parent
    else:
        out.symlink_to(runs / "missing" if case == "dangling" else runs, target_is_directory=True)
        dest = out / "output" if case == "parent_link" else out
    with pytest.raises(ValueError):
        hm.build_all(dest, roots=roots, loader=_fake_loader)
    assert list(runs.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == b"sentinel"


def test_publish_cannot_replace_directory_created_after_last_check(build_inputs, monkeypatch):
    roots, out, *_ = build_inputs
    check = hm._require_absent
    seen = []

    def check_then_create(path):
        check(path)
        if path == out:
            seen.append(path)
            if len(seen) == 2:
                path.mkdir()

    monkeypatch.setattr(hm, "_require_absent", check_then_create)
    with pytest.raises(FileExistsError):
        hm.build_all(out, roots=roots, loader=_fake_loader)
    assert seen == [out, out]
    assert out.is_dir() and list(out.iterdir()) == []
    assert (out.with_suffix(".tmp") / "manifest.json").is_file()


# 7. Hash only the expected open paths and outer ZIP members.
def test_hashes_cover_exactly_the_open_inputs(build_inputs, monkeypatch):
    roots, out, files, zip_payloads, decoys, _ = build_inputs
    opened_members = []
    hashed_paths = []
    sha256_file = hm.sha256_file

    def watched_hash(path):
        hashed_paths.append(path)
        return sha256_file(path)

    class WatchedArchive(ZipFile):
        def open(self, name, *args, **kwargs):
            assert Path(self.filename) == roots["ZD"]
            opened_members.append(name)
            return super().open(name, *args, **kwargs)

    monkeypatch.setattr(hm, "sha256_file", watched_hash)
    monkeypatch.setattr(zenodo50, "ZipFile", WatchedArchive)
    manifest = hm.build_all(out, roots=roots, loader=_fake_loader)
    expected = {
        source: {str(p.relative_to(roots["repo_root"])): sha256(p.read_bytes()).hexdigest()
                 for p in paths}
        for source, paths in files.items()
    }
    expected["ZD"] = {member: sha256(payload).hexdigest()
                      for member, payload in zip_payloads.items()}
    assert manifest["inputs"] == expected
    assert set(hashed_paths) == {
        *(p for paths in files.values() for p in paths),
        *(out.with_suffix(".tmp") / name for name in manifest["outputs"]),
    }
    assert not (set(decoys) | {roots["ZD"]}).intersection(hashed_paths)
    assert Counter(opened_members) == Counter(zip_payloads.keys())


def test_open_name_symlink_rejected_before_open(build_inputs, monkeypatch):
    roots, out, files, _, decoys, _ = build_inputs
    alias = files["DUc"][0]
    alias.unlink()
    alias.symlink_to(decoys[0])

    def forbid(*_args, **_kwargs):
        pytest.fail("Reached input I/O before rejecting the symlink")

    monkeypatch.setattr(hm, "sha256_file", forbid)
    monkeypatch.setattr(zenodo50, "ZipFile", forbid)
    monkeypatch.setattr(hm, "qc_index", forbid)
    with pytest.raises(ValueError, match="Symlink"):
        hm.build_all(out, roots=roots, loader=forbid)
    assert not out.exists() and alias.is_symlink()


# 7a. Classify only an axis geometry failure and preserve the original exception.
@pytest.mark.parametrize("error_type", [du2019.AxisGeometryError, ValueError, FileNotFoundError])
def test_landmark_failure_classification(build_inputs, error_type):
    roots, out, *_ = build_inputs
    embryo = OPEN["DUc"][0]
    original = error_type("fixture reason")

    def load(source, name):
        if (source, name) == ("DUc", embryo):
            raise original
        return _fake_loader(source, name)

    landmark = error_type is du2019.AxisGeometryError
    expected = hm.LandmarkFailure if landmark else error_type
    with pytest.raises(expected) as captured:
        hm.build_all(out, roots=roots, loader=load)
    assert not out.exists()
    failure_table = out.with_suffix(".tmp") / "landmark_failures.csv"
    if landmark:
        assert captured.value.__cause__ is original
        assert pd.read_csv(failure_table).to_dict("records") == [
            dict(source="DUc", embryo=embryo, stage="body_axis", reason="fixture reason")
        ]
    else:
        assert captured.value is original
        assert not failure_table.exists()


# 8. Read H1 metadata as metadata, retaining the missing chirality state.
def test_qc_index(tmp_path, monkeypatch):
    path = tmp_path / "per_embryo.csv"
    inputs = _qc_input()
    monkeypatch.setattr(dataset_diff, "load_source", lambda *_: pytest.fail("QC called the loader"))
    inputs.to_csv(path, index=False)
    qc = hm.qc_index(path)
    assert tuple(qc.columns) == QC_FIELDS
    assert set(zip(qc.source, qc.embryo, strict=True)) == {
        (s, e) for s, embryos in OPEN.items() for e in embryos
    }
    idx = qc.set_index(["source", "embryo"])
    assert idx.loc[("CS", "Sample04"), "chirality_ok"] == True
    assert idx.loc[("CS", "Sample05"), "chirality_ok"] == False
    assert pd.isna(idx.loc[("CS", "Sample06"), "chirality_ok"])
    assert idx.loc[("CS", "Sample04"), "chirality_frames"] == "007"
    assert idx.loc[("CS", "Sample05"), "chirality_frames"] == "aba=8;abp=10"
    assert idx.loc[("CS", "Sample06"), "chirality_na_reason"] == "缺少地标"
    assert list(idx.loc[("CS", "Sample04"), ["dt_min", "frames_missing", "n_frames",
                                            "max_cells", "t4_last"]]) == [1.25, 2, 24, 16, 3.75]
    assert idx.loc[("SD1", "Sample04"), "paired_cs"] == True
    assert idx.loc[("SD1", "Sample21"), "paired_cs"] == False
    assert idx.loc[("SD1", "Sample04"), "imaging_group"] == 2
    assert pd.isna(idx.loc[("CS", "Sample04"), "imaging_group"])
    assert pd.isna(idx.loc[("CS", "Sample04"), "paired_cs"])
    inputs["paired_cs"] = pd.Series(pd.NA, index=inputs.index, dtype="boolean")
    inputs.loc[inputs.dataset.eq("SD1") & inputs.embryo.eq("Sample04"), "paired_cs"] = False
    inputs.to_csv(path, index=False)
    assert hm.qc_index(path).set_index(["source", "embryo"]).loc[("SD1", "Sample04"), "paired_cs"] == False


@pytest.mark.parametrize("case", ["missing", "outside", "duplicate"])
def test_qc_index_requires_exact_unique_keys(tmp_path, case):
    path = tmp_path / "per_embryo.csv"
    inputs = _qc_input()
    if case == "missing":
        inputs = inputs.iloc[1:]
    elif case == "outside":
        inputs.loc[0, "embryo"] = "Sample03"
    else:
        inputs = pd.concat([inputs, inputs.iloc[:1]], ignore_index=True)
    inputs.to_csv(path, index=False)
    with pytest.raises(ValueError, match="QC keys"):
        hm.qc_index(path)


# 9. Snapshot the protected code, including any changes present before the tests.
def _protected_hashes():
    source = Path(__file__).resolve().parents[1] / "src/embryo4d"
    paths = [source / name for name in ("audit/dataset_diff.py", "io/cshaper.py", "io/standard_ds1.py")]
    for directory in ("external", "registration"):
        paths.extend((source / directory).rglob("*.py"))
    return {p: sha256(p.read_bytes()).hexdigest() for p in paths}


@pytest.fixture(scope="module", autouse=True)
def protected_modules():
    before = _protected_hashes()
    yield before
    assert _protected_hashes() == before


def test_repository_boundaries(protected_modules):
    assert _protected_hashes() == protected_modules


_OPEN_CASES = [
    pytest.param(source, embryo, id=f"{source}/{embryo}")
    for source, embryos in dataset_diff.WHITELIST.items() for embryo in embryos
]


def _align_open_trajectories(actual, reference):
    actual = actual.set_index(["frame", "cell"]).sort_index()
    reference = reference.set_index(["frame", "cell"]).sort_index()
    assert actual.index.is_unique, "Duplicate (frame, cell) in current trajectory"
    assert reference.index.is_unique, "Duplicate (frame, cell) in H1 trajectory"
    assert actual.index.equals(reference.index), "The (frame, cell) key sets differ"
    return actual, reference


@pytest.fixture(scope="module")
def h1_qc():
    return hm.qc_index().set_index(["source", "embryo"])


# 10. Compare the current export with H1 and recompute its chirality.
@pytest.mark.slow
@pytest.mark.parametrize(("source", "embryo"), _OPEN_CASES)
def test_open_export_matches_h1(source, embryo, h1_qc):
    reference, _, _ = dataset_diff.load_source(source, embryo)
    exported = hm.export_embryo(source, embryo)
    aligned, reference = _align_open_trajectories(exported, reference)
    fields = ("ap", "lr", "dv")
    if source == "SD1":
        assert exported["t_min"].isna().all()
    else:
        fields += ("t_min",)
    for field in fields:
        assert aligned[field].dtype == reference[field].dtype, field
        assert aligned[field].to_numpy().tobytes() == reference[field].to_numpy().tobytes(), field

    observed = dataset_diff._chirality(source, exported)
    stored = h1_qc.loc[(source, embryo), ["chirality_ok", "chirality_method", "chirality_frames"]]
    expected = tuple(None if pd.isna(value) else value for value in stored)
    assert observed == expected
    if (source, embryo) == ("ZD", "ZD_RW10714_WT_20110724_1_s1_emb1"):
        assert observed[0] is False
    if source == "CMm":
        assert observed[0] is True


@pytest.fixture(scope="module")
def open_build_inputs_and_loader():
    repo = Path(__file__).resolve().parents[1]
    plan = hm._plan_inputs(repo, None)
    return plan, hm._build_loader(plan)


# 10b. Exercise the actual loader used by the formal build.
@pytest.mark.slow
@pytest.mark.parametrize(("source", "embryo"), _OPEN_CASES)
def test_open_build_loader_matches_h1(source, embryo, open_build_inputs_and_loader):
    plan, load = open_build_inputs_and_loader
    if source == "CMm":
        planned = set(plan.cmm[embryo])
        assert set((cmap.RAW_DIR / embryo).iterdir()) == planned

    actual, _, _ = load(source, embryo)
    reference, _, _ = dataset_diff.load_source(source, embryo)
    actual, reference = _align_open_trajectories(actual, reference)
    fields = ("ap", "lr", "dv") if source == "SD1" else ("ap", "lr", "dv", "t_min")
    for field in fields:
        _assert_float_bits(actual[field], reference[field])
