from dataclasses import replace
from io import BytesIO
import json
import pickle
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from embryo4d.baselines.l0_corr import L0CorrGenerator
from embryo4d.eval.constants import STAGES_MIN, make_sample_seeds
from embryo4d.eval.metrics import fair_energy_score
from embryo4d.external import du_confirm, du_uncompressed
from embryo4d.external.du2019 import DuAxes
from embryo4d.manifest import sha256_file
from test_m2_l0_corr import _inputs, _training_tables

BATCHES = {
    "20110126_2": (2, 7), "20110724_1": (1, 8), "20110427_3": (0, 6),
    "20110419_3": (1, 4), "20100412_2": (1, 4), "20110428_3": (0, 5),
    "20110426_1": (0, 4), "20110502_1": (0, 3), "20110429_2": (0, 2),
    "20110725_1": (0, 1), "20110726_1": (0, 1),
}
STAGES = tuple(range(10, 180, 10))
BLOCKS = (10, 11, 12, 13)


@pytest.fixture
def z():
    from embryo4d.external import zenodo50

    return zenodo50


def test_corr_default_retains_prechange_parameters():
    train = _training_tables()
    traj = train.trajectories.copy()
    last = traj.loc[traj.t_min == 35]
    traj = pd.concat([traj, *[last.assign(t_min=float(s), frame=s + 5)
                              for s in STAGES_MIN if s >= 40]], ignore_index=True)
    gen = L0CorrGenerator("kernel")
    gen.fit(replace(train, trajectories=traj), {}, "B2", "centered")
    assert gen.corr_params == {"share": dict.fromkeys(STAGES_MIN, 0.0), "ell": 8.0}


def test_preexisting_frozen_corr_fit_keeps_default_stages():
    gen = L0CorrGenerator("none")
    gen.fit(_training_tables(), {}, "B2", "centered")
    expected = gen.sample(_inputs(), 1, [17])
    del gen.stages  # Older Du lock bundles were serialized without this attribute.
    restored = pickle.loads(pickle.dumps(gen))
    pd.testing.assert_frame_equal(restored.sample(_inputs(), 1, [17]), expected, check_exact=True)


def test_corr_fits_only_registered_stages(z):
    gen = L0CorrGenerator("kernel", stages=STAGES)
    ds = [trajectory(z, name, scale) for name, scale in (("a", 1), ("b", 2))]
    train = z.du_train_tables(z.concat_du(ds), ("a", "b"))
    gen.fit(train, {}, "B2", "centered")
    assert tuple(gen.corr_params["share"]) == STAGES


def inner_zip(names=("ABa", "Nuc123", "inactive"), *, sentinel=False):
    data = BytesIO()
    xyz = "SENTINEL" if sentinel else "2"
    rows = [f"{i},{int(c != 'inactive')},0,0,0,{xyz},{xyz},{xyz},{xyz},{c}"
            for i, c in enumerate(names, start=1)]
    with ZipFile(data, "w") as inner:
        inner.writestr("nuclei/t001-nuclei", "\n".join(rows))
        inner.writestr("nuclei/unregisteredAuxInfo.csv", "never open")
    return data.getvalue()


@pytest.fixture
def archive(z, tmp_path):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as outer:
        for session, (_, n_eval) in BATCHES.items():
            for i in range(n_eval):
                folder = f"ZD_Fixture_{session}"
                name = f"{folder}_s2_emb{i+1}"
                stem = f"WT_edited/{folder}/{name}_edited"
                outer.writestr(stem + ".xml", "")
                outer.writestr(stem + ".zip", b"evaluation fixture")
        for i, name in enumerate(z.OPEN):
            folder = name.rsplit("_", 2)[0]
            stem = f"WT_edited/{folder}/{name}"
            outer.writestr(stem + "_edited.xml", "")
            outer.writestr(stem + "_edited.zip", inner_zip(sentinel=i == 0))
            outer.writestr(stem + "AuxInfo.csv", "never open")
        outer.writestr("WT_edited/50-wt-embryos.xlsx", "")
        outer.writestr("RNAi/unregistered", "")
    return path


def test_inventory_and_whitelist(z, archive, monkeypatch):
    accesses = []
    original = ZipFile.open

    def record(self, member, *args, **kwargs):
        accesses.append(member)
        return original(self, member, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", record)
    inv = z.inventory(archive)
    assert not accesses
    assert len(inv) == 50
    assert inv.nn.tolist() == list(range(1, 51))
    assert set(inv.session) == set(BATCHES)
    for session, (n_open, n_eval) in BATCHES.items():
        groups = inv.loc[inv.session == session, "group"].value_counts()
        assert (groups.get("open", 0), groups.get("eval", 0)) == (n_open, n_eval)
    assert inv.loc[(inv.session == "20110126_2") & (inv.group == "open"), "folder"].nunique() == 2
    name = z.OPEN[1]
    z.read_coordinates(name, archive=archive)
    assert set(accesses) == {inv.set_index("embryo").loc[name, "zip_member"], "nuclei/t001-nuclei"}
    assert all("AuxInfo" not in path for path in z.whitelist(inv))


def test_names_reader_never_converts_coordinates(z, archive):
    names = z.read_names(z.OPEN[0], archive=archive)
    assert list(names.cell) == ["ABa"]
    assert names.attrs["rejected_name_kinds"] == 1
    assert names.attrs["rejected_rows"] == 1
    assert names.attrs["valid_by_frame"] == {1: 2}
    assert "SENTINEL" not in repr((names, names.attrs))
    with pytest.raises(ValueError):
        z.read_coordinates(z.OPEN[0], archive=archive)


def test_duplicate_names_fail_after_filtering(z, archive, monkeypatch):
    monkeypatch.setattr(z, "_position_zip", lambda *args: inner_zip(("ABa", "Nuc123", "ABa")))
    with pytest.raises(ValueError, match="Duplicate"):
        z.read_names(z.OPEN[0], archive=archive)


def test_sealed_and_one_shot(z, archive, tmp_path):
    inv = z.inventory(archive)
    with pytest.raises(z.SealedDataError):
        z.read_coordinates(inv.loc[inv.group == "eval", "embryo"].iloc[0], archive=archive)
    marker = tmp_path / "UNSEALED.json"
    z.open_once("a" * 64, marker_path=marker, archive=archive)
    old = marker.read_bytes()
    with pytest.raises(FileExistsError):
        z.open_once("b" * 64, marker_path=marker, archive=archive)
    assert marker.read_bytes() == old


def trajectory(z, name, scale, *, later_division=False):
    cells = {"ABa": [0, 0, 0], "ABp": [1, 2, 0], "EMS": [2, 0, 1], "P2": [3, 0, 0]}
    rows = [(name, cell, t + 1, t * 1.25, *(scale * np.array(pos)))
            for t in range(138) for cell, pos in cells.items()]
    if later_division:
        rows += [(name, cell, 139, 172.5, 0, 0, 0) for cell in ("ABaa", "ABap")]
    axes = DuAxes(name, 1, [1], np.eye(3), pd.DataFrame(
        rows, columns=["embryo", "cell", "frame", "t_min", "ap", "lr", "dv"]))
    return z.tables_from_truncated_axes(axes)


def test_truncate_before_building_lineage(z):
    tables = trajectory(z, "e", 1, later_division=True)
    assert tables.traj_df.t_min.max() == 171.25
    assert tables.events_df.empty
    parent = tables.cells_df.set_index("cell").loc["ABa"]
    assert np.isnan(parent.div_t_min)
    assert parent.end_reason == "recording_end"


def test_fold_construction_and_seed_table(z, archive):
    inv = z.inventory(archive)
    g = "20110126_2"
    held = inv.loc[(inv.session == g) & (inv.group == "eval"), "embryo"].iloc[0]
    fold, = z.folds([held, *z.OPEN], inv)
    assert fold.session == g
    assert fold.scored == (held,)
    assert set(fold.donors) == set(inv.loc[(inv.session != g) & (inv.group == "open"), "embryo"])
    table = z.seed_table(inv)
    assert len(table) == table.seed.nunique() == 2880
    assert set(table.seed).isdisjoint(du_uncompressed.seed_table().seed)
    assert set(table.seed).isdisjoint(du_confirm.seed_table(du_confirm.du.DU_EVAL).seed)


@pytest.mark.parametrize("missing", [False, True])
def test_registered_sampling_and_complete_edges(z, missing):
    calls = []

    class Recorder(du_confirm.DummyGenerator):
        def sample(self, inputs, M, seeds):
            calls.append((inputs.embryo, list(seeds)))
            data = super().sample(inputs, M, seeds)
            return data.iloc[1:] if missing and self.scale == 2 else data

    prepared = {e: trajectory(z, e, i) for i, e in enumerate(("a", "b", "c"), start=1)}
    seeds = pd.DataFrame([("c", b, m, seed) for b in BLOCKS
                          for m, seed in enumerate(make_sample_seeds(20261401, 3, b, 16))],
                         columns=["embryo", "block", "sample", "seed"])
    fold = z.Fold("20110126_2", ("a", "b"), ("c",))
    if missing:
        with pytest.raises(z.FoldFailure, match="completeness"):
            z.run_fold(fold, prepared, arm_factory=lambda: (Recorder(1), Recorder(2)), seeds=seeds)
    else:
        result = z.run_fold(fold, prepared, arm_factory=lambda: (Recorder(1), Recorder(2)), seeds=seeds)
        assert calls == [("c", make_sample_seeds(20261401, 3, b, 16)) for b in BLOCKS for _ in range(2)]
        assert set(result.record["r_s_centered_um"]) == set(STAGES)
        assert all(set(r["p3_local_by_stage"]) == set(STAGES) for r in result.record["rows"])


def score_rows(embryos, control=0.25, test=0.125):
    return [{"embryo": e, "block": b, "generator": arm, "M": 16, "edges_sha256": "1" * 64,
             "n_edges_by_stage": dict.fromkeys(STAGES, 1),
             "p3_local_by_stage": dict.fromkeys(STAGES, p), "p3_full_by_stage": dict.fromkeys(STAGES, p)}
            for e in embryos for b in BLOCKS for arm, p in (("L0_causal", control), ("L0_corr", test))]


def test_delta_um_recovers_unscaled_fair_energy(z):
    truth = np.array([1., 0., 0.])
    draws = np.column_stack((np.arange(16), np.zeros((16, 2))))
    scores = [fair_energy_score(d, truth) for d in (draws, 0.5 * draws)]
    radii = {s: s / 10 for s in STAGES}
    rows = score_rows(["e"])
    for row in rows:
        score = scores[row["generator"] == "L0_corr"]
        row["p3_local_by_stage"] = {s: score / radii[s] for s in STAGES}
    assert list(z.delta_um(rows, radii).values()) == pytest.approx([scores[1] - scores[0]] * 4, abs=1e-12)
    del rows[0]["p3_local_by_stage"][10]
    with pytest.raises((KeyError, ValueError)):
        z.delta_um(rows, radii)


@pytest.mark.parametrize("mean,lower,neg_blocks,batches,k,expected", [
    (-.02, 30, 3, 8, 11, "过关"), (-.01999, 30, 3, 8, 11, "中间"),
    (0, 30, 3, 8, 11, "不过"), (-.02, 29, 3, 8, 11, "中间"),
    (-.02, 30, 3, 7, 11, "中间"), (-.02, 30, 3, 5, 8, "中间"),
    (-.02, 30, 3, 6, 8, "过关"), (-.02, 30, 2, 8, 11, "中间"),
])
def test_decision_boundaries(z, mean, lower, neg_blocks, batches, k, expected):
    assert z.decide(mean, lower, 45, [-1] * neg_blocks + [0] * (4 - neg_blocks), batches, k) == expected


@pytest.mark.parametrize("n,n_lower,expected", [
    (44, 29, "中间"), (44, 30, "过关"),
    (43, 28, "中间"), (43, 29, "过关"),
    (31, 20, "中间"), (31, 21, "过关"),
])
def test_decision_rounds_required_embryos_up(z, n, n_lower, expected):
    assert z.decide(-0.03, n_lower, n, [-0.03] * 4, 8, 11) == expected


def test_cluster_se_flip_and_empty_batch(z):
    from itertools import product

    ds = {"a": -4., "b": -2., "c": 1., "d": 2.}
    batches = {"a": "A", "b": "A", "c": "B", "d": "C"}
    stats = z.summarize({(e, b): d for e, d in ds.items() for b in BLOCKS}, batches)
    assert stats["mean_diff"] == -0.75
    assert stats["cluster_se"] == pytest.approx(np.sqrt(1.5 * (4.5**2 + 1.75**2 + 2.75**2)) / 4)
    assert stats["session_flip_fraction"] == sum(
        (-6*a + b + 2*c) <= -3 for a, b, c in product((-1, 1), repeat=3)) / 8
    smaller = z.summarize({(e, b): d for e, d in ds.items() if e != "d" for b in BLOCKS}, batches)
    assert smaller["k"] == 2


@pytest.fixture
def committed(z, archive, tmp_path):
    inv = z.inventory(archive)
    opened = [dict(embryo=e, result=z.expected_open_result(e)) for e in z.OPEN]
    evaluated = [dict(embryo=r.embryo, session=r.session, result="合格")
                 for r in inv.itertuples() if r.group == "eval"]
    eligibility = z.write_eligibility(tmp_path, opened, evaluated, inv)
    records = []
    for fold in z.folds([*eligibility["eligible"], *z.OPEN[:-1]], inv):
        records.append(z.fold_record(fold, score_rows(fold.scored), dict.fromkeys(STAGES, 1.0),
                                     {"ell": 16, "share": dict.fromkeys(STAGES, 0.2)}))
    summary = z.write_summary(tmp_path, eligibility, records, inv)
    return tmp_path, inv, opened, evaluated, summary


def test_commit_points_reject_tampering(z, committed):
    path, inv, _, _, original = committed
    eligible_file = path / "eligibility.json"
    summary_file = path / "summary.json"
    assert z.committed_status(path, inv=inv)["status"] == "过关"
    for patch in ({"status": "不完整"}, {"local_um": {**original["local_um"], "mean_diff": -.2}}):
        z._write_json(summary_file, {**original, **patch})
        assert z.committed_status(path, inv=inv)["source"] == "none"
    z._write_json(summary_file, original)
    a, b = [path / name for name in original["folds"]][:2]
    fa, fb = z.read_json(a), z.read_json(b)
    e_a, e_b = fa["scored"][0], fb["scored"][0]
    for record, old, new, target in ((fa, e_a, e_b, a), (fb, e_b, e_a, b)):
        record["scored"][0] = new
        for row in [*record["rows"], *record["deltas"]]:
            if row["embryo"] == old:
                row["embryo"] = new
        z._write_json(target, record)
    z._write_json(summary_file, {**original, "folds": {
        name: sha256_file(path / name) for name in original["folds"]}})
    assert z.committed_status(path, inv=inv)["source"] == "none"
    payload = z.read_json(eligible_file)
    z._write_json(eligible_file, {**payload, "status": None})
    assert z._valid_eligibility(path, inv) is None
    eligible_file.write_text(json.dumps({**payload, "bad": float("nan")}))
    assert z._valid_eligibility(path, inv) is None


@pytest.mark.parametrize("n", [29, 30])
def test_minimum_eval_embryos_requires_thirty(z, archive, tmp_path, n):
    inv = z.inventory(archive)
    opened = [dict(embryo=e, result=z.expected_open_result(e)) for e in z.OPEN]
    evaluation = inv.loc[inv.group == "eval"]
    first_in_each_batch = evaluation.groupby("session").head(1).embryo
    remaining = evaluation.loc[~evaluation.embryo.isin(first_in_each_batch), "embryo"]
    qualified = set([*first_in_each_batch, *remaining][:n])
    evaluated = [
        dict(embryo=r.embryo, session=r.session, result="合格" if r.embryo in qualified else "手性不合格")
        for r in evaluation.itertuples()
    ]

    z.write_eligibility(tmp_path, opened, evaluated, inv)
    eligibility = z.read_json(tmp_path / "eligibility.json")
    assert eligibility["n"] == n and eligibility["k"] == 11
    if n == 29:
        assert eligibility["status"] == "不完整"
    else:
        assert "status" not in eligibility


def test_status_priority_and_fold_failure(z, committed):
    path, inv, opened, evaluated, _ = committed
    rows = [{**r, "result": "手性不合格"} for r in evaluated]
    rows[0]["result"] = "技术异常"
    assert z.write_eligibility(path, opened, rows, inv)["status"] == "不可计算"
    rows = [{**r, "result": "合格" if i < 29 else "手性不合格"} for i, r in enumerate(evaluated)]
    assert z.write_eligibility(path, opened, rows, inv)["status"] == "不完整"
    seven = set(inv.session.value_counts().head(7).index)
    rows = [{**r, "result": "合格" if r["session"] in seven else "手性不合格"} for r in evaluated]
    state = z.write_eligibility(path, opened, rows, inv)
    assert state["n"] >= 30 and state["k"] == 7 and state["status"] == "不完整"
    eligibility = z.write_eligibility(path, opened, evaluated, inv)
    second = z.write_summary(path, eligibility, [], inv, failure="missing samples")
    assert second["status"] == "不可计算" and "local_um" not in second
    assert z.committed_status(path, inv=inv)["source"] == "summary"


def test_startup_mismatch_never_creates_marker(z, archive, tmp_path, monkeypatch):
    inv = z.inventory(archive)
    monkeypatch.setattr(z, "verify_lock", lambda *a, **k: {
        "inventory": inv.to_dict("records"), "open_qualification_reference": dict.fromkeys(z.OPEN)})
    monkeypatch.setattr(z, "_open_matches_reference", lambda *a: True)
    monkeypatch.setattr(z, "prepare", lambda e, *a, **k: ({"embryo": e, "result": "合格"}, object()))
    with pytest.raises(z.StartupFailure):
        z.execute(lock_path=tmp_path / "lock.json", lock_sha256="a"*64,
                  run_dir=tmp_path / "run", archive=archive, base_dir=tmp_path)
    assert not (tmp_path / "UNSEALED.json").exists()


def test_lock_verification_recomputes_bound_fields(z, archive, tmp_path, monkeypatch):
    from embryo4d.external import zenodo50_synth as synth

    protocol = tmp_path / "protocol.md"
    protocol.write_text("fixture protocol")
    reference = tmp_path / "reference.txt"
    reference.write_text("fixture reference")
    base = tmp_path / "checks"
    base.mkdir()
    open_check = base / "open.json"
    open_check.write_text('{"embryos": {}}')
    result = base / "test_output.json"
    result.write_text('{"passed": true}')
    monkeypatch.setattr(z, "PROTOCOL_SHA256", sha256_file(protocol))
    monkeypatch.setattr(z, "REFERENCE", reference)
    monkeypatch.setattr(z, "REFERENCE_SHA256", sha256_file(reference))
    monkeypatch.setattr(z, "get_git_info", lambda _: {"commit": "fixture", "dirty": False})
    monkeypatch.setattr(synth, "lock_checks", lambda *a: {
        name.name: sha256_file(name) for name in (open_check, result)})
    options = {"checks_dir": base, "archive": archive}
    lock = z.build_lock(protocol, **options)
    path = tmp_path / "lock.json"
    digest = z.write_lock(lock, path)
    assert len(lock["member_sha256"]) == 101
    assert z.verify_lock(path, digest, **options) == lock
    with monkeypatch.context() as changed:
        changed.setattr(z, "T_CUT_MIN", -1)
        with pytest.raises(ValueError, match="bindings"):
            z.verify_lock(path, digest, **options)
    with monkeypatch.context() as changed:
        member_hashes = z.archive_member_hashes
        changed.setattr(z, "archive_member_hashes", lambda *args: {
            **member_hashes(*args), z.WORKBOOK: "different"})
        with pytest.raises(ValueError, match="bindings"):
            z.verify_lock(path, digest, **options)
    result.write_text('{"passed": false}')
    with pytest.raises(ValueError, match="bindings"):
        z.verify_lock(path, digest, **options)


def test_synthetic_seed_order_and_alternative_covariance(z):
    from embryo4d.external import zenodo50_synth as synth

    names = ["ABa", "ABp"]
    base = {c: {0: np.zeros(3)} for c in names}
    skeletons = {f"e{i}": synth.Skeleton(f"e{i}", i, 1, {1: tuple(names)}, {})
                 for i in range(1, 351)}
    sample = dict(list(skeletons.items())[:2])
    first = synth.make_null_dataset(36, base, sample)
    second = synth.make_null_dataset(36, base, dict(reversed(list(sample.items()))))
    for e in sample:
        pd.testing.assert_frame_equal(first[e].traj_df, second[e].traj_df, check_exact=True)
    gen = L0CorrGenerator("kernel")
    gen.cell_mu = {c: np.zeros((11, 3)) for c in names}
    gen.cell_mu["ABp"][:, 0] = 0.1
    gen.cell_chol = {c: np.repeat([np.eye(3)], 11, axis=0) for c in names}
    gen.t0_birth = {}
    gen.cell_km = gen.fg_km = gen.cell_obs_dur = gen.gen_obs_dur = {}
    gen.dt_min = 1.25
    corr = []
    for share in (0., .9):
        gen.corr_params = {"ell": 16., "share": dict.fromkeys(STAGES, share)}
        result = synth.make_alt_dataset(36, gen, skeletons, base)
        x = np.array([result[e].traj_df.ap.to_numpy() for e in skeletons])
        corr.append(np.corrcoef(x.T)[0, 1])
    assert abs(corr[0]) < .15
    assert corr[1] > .75
