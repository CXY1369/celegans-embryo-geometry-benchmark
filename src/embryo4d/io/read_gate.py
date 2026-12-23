"""Allowlisted, fold-bound reads for the shape-feedback experiment."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import stat

import numpy as np
import pandas as pd

from embryo4d import config
from embryo4d.eval.three_arm_driver import EVENT_COLUMNS
from embryo4d.io import cshaper
from embryo4d.models.shape_feedback import InputStop


ENDS = ("control", "cache", "advance", "score")
_DOCS = {
    "design": "docs/plans/2026-12-15-shape-feedback-design-rev4-claude.md",
    "amendment1": "docs/plans/2026-12-15-shape-feedback-amendment1-claude.md",
    "amendment2": "docs/plans/2026-12-15-shape-feedback-amendment2-claude.md",
    "task": "docs/plans/2026-12-15-shape-feedback-task-claude.md",
    "task_correction1": "docs/plans/2026-12-15-shape-feedback-task-correction1-claude.md",
}
EXEC_FILES = (
    "src/embryo4d/io/read_gate.py",
    "src/embryo4d/models/shape_feedback.py",
    "src/embryo4d/geometry/shape_feedback_geom.py",
    "src/embryo4d/eval/shape_feedback_score.py",
    "scripts/run_shape_feedback.py",
    "tests/test_shape_feedback_gate.py",
    "tests/test_shape_feedback_model.py",
    "tests/test_shape_feedback_geom.py",
    "tests/test_shape_feedback_score.py",
    "tests/test_shape_feedback_runner.py",
)
_THREE_ARM_FILES = (
    "src/embryo4d/models/three_arm.py",
    "src/embryo4d/eval/three_arm_driver.py",
    "src/embryo4d/eval/three_arm_score.py",
    "scripts/run_three_arm_eval.py",
    "tests/test_three_arm_model.py",
    "tests/test_three_arm_driver.py",
    "tests/test_three_arm_score.py",
)
ADVANCE_FILES = {
    "traj_F": "traj_F.npz", "traj_N": "traj_N.npz", "fit": "fit.json",
    **{key: f"{key}.csv" for key in (
        "nhat", "train_diag", "kappa_excluded", "steps_F", "completeness")},
}
_DERIVED = {"traj": "trajectories.csv", "events": "events.csv", "cells": "cells.csv",
            "seg_centroids": "seg_centroids.csv"}
_RUNS = {
    "frames": "transition_facts/position_frames_24_49.csv",
    "edges": "transition_facts/position_edges_24_49.csv",
    "scales": "transition_facts/position_folds_24_49.csv",
    "shells": "boundary_audit/shells.csv",
    "old_by_fold": "three_arm_eval/by_fold.csv",
    "lock": "shape_feedback_lock.json",
    "started": "shape_feedback_started.json",
}
_COMMON = {"traj", "events", "seg_centroids", "shells"}
_ROLES = {"cache": _COMMON, "advance": _COMMON | {"cells"},
          "score": _COMMON | {"cells", "frames", "edges", "scales", "old_by_fold"}}
_HELD_TRAJ = ["embryo", "frame", "cell", "t_min", "ap", "lr", "dv"]


class GateRefusal(PermissionError):
    """A read was refused before opening the file."""


def _path(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise GateRefusal(f"invalid relative path: {relative}")
    path = root
    for part in relative.parts:
        path = path / part
        if stat.S_ISLNK(path.lstat().st_mode):
            raise GateRefusal(f"symbolic link below trusted root: {path}")
    return path


class ReadGate:
    def __init__(self, end: str, fold: str | None, *, repo_root: Path, cfg, out_root: Path,
                 embryos: tuple[str, ...], frame_t0: dict[str, int] | None = None,
                 candidate_frames: dict[str, frozenset[int]] | None = None,
                 expected_hashes: dict[str, str] | None = None):
        if (end not in ENDS or (end == "control" and
                (fold is not None or multiprocessing.parent_process() is not None))
                or (end in {"advance", "score"} and fold is None)
                or (fold is not None and fold not in embryos)):
            raise GateRefusal(f"invalid role or fold: {end}, {fold}")
        if any(not e or Path(e).name != e or e in {".", ".."} for e in embryos):
            raise GateRefusal("invalid embryo name")
        self.end, self.fold = end, fold
        self.repo_root, self.cfg, self.out_root = Path(repo_root), cfg, Path(out_root)
        self.embryos = tuple(embryos)
        self._t0 = None if frame_t0 is None else dict(frame_t0)
        self._landmarks = None
        self._candidates = {} if candidate_frames is None else dict(candidate_frames)
        self._expected = {} if expected_hashes is None else dict(expected_hashes)
        self._checked = set()
        self._seg_paths = {}
        self._closed = False

    def _active(self):
        if self._closed:
            raise GateRefusal("read gate is closed")

    def close(self):
        self._active()
        self._closed = True

    def set_frame_t0(self, frame_t0):
        self._active()
        if self.end == "control" or self._t0 is not None or set(frame_t0) != set(self.embryos):
            raise GateRefusal("cannot set initial frames")
        self._t0 = dict(frame_t0)

    def set_landmarks(self, frames):
        self._active()
        if self.end != "score" or self._landmarks is not None or len(set(frames)) != 2:
            raise GateRefusal("cannot set scoring landmarks")
        self._landmarks = frozenset(frames)

    def _repo_path(self, path):
        path = Path(path)
        if path.is_absolute():
            try:
                path = path.relative_to(self.repo_root)
            except ValueError as exc:
                raise GateRefusal(f"path outside repository: {path}") from exc
        return _path(self.repo_root, path)

    def _config_path(self):
        raw = os.environ.get("EMBRYO4D_CONFIG")
        if not raw:
            local = self.repo_root / "configs/paths.local.yaml"
            raw = local if local.is_symlink() or local.is_file() else self.repo_root / "configs/paths.example.yaml"
        path = Path(raw)
        if not path.is_absolute():
            path = Path.cwd() / path
        if path.is_relative_to(self.repo_root):
            return self._repo_path(path)
        return _path(Path(path.anchor), path.relative_to(path.anchor))

    def load_config(self):
        self._active()
        if self.end == "control" or self.fold is not None or self.cfg is not None:
            raise GateRefusal("configuration bootstrap requires an unbound data gate")
        path = self._config_path()
        digest = self._digest(path)
        if "config" in self._expected and digest != self._expected["config"]:
            raise InputStop("SHA-256 mismatch: config")
        self._checked.add("config")
        self.cfg = config.load_config(path)
        if (self.cfg.derived_dir != self.repo_root / "data/derived"
                or self.cfg.runs_dir != self.repo_root / "runs"):
            raise GateRefusal("configuration redirects the registered repository inputs")
        configured = tuple(sorted(self.cfg.embryos))
        if (len(set(configured)) != len(configured)
                or any(not e or Path(e).name != e or e in {".", ".."} for e in configured)
                or (self.embryos and set(self.embryos) != set(configured))):
            raise GateRefusal("invalid configuration embryo list")
        self.embryos = configured
        return self.cfg

    def _locate(self, key, kind):
        self._active()
        if not isinstance(key, str) or "/" in key or "\\" in key or ".." in key:
            raise GateRefusal(f"invalid logical key: {key}")
        group, _, name = key.partition(":")
        control = self.end == "control"
        if kind == "hash" and not control:
            raise GateRefusal("hash requests require the control role")
        if control and kind != "hash" and not (kind == "json" and key in {"lock", "started"}):
            raise GateRefusal(f"control cannot parse {key}")

        if control and kind == "hash":
            if key in _DOCS:
                return self._repo_path(_DOCS[key])
            if group == "code" and name.isdecimal():
                code = (*EXEC_FILES, *_THREE_ARM_FILES)
                if int(name) < len(code):
                    return self._repo_path(code[int(name)])
            if key == "config":
                return self._config_path()
        if key == "names" and kind in {"hash", "names"}:
            return _path(Path(self.cfg.dataset_g_dir), Path("name_dictionary.csv"))
        if key in _DERIVED and (control or (kind == "csv" and key in _ROLES[self.end])):
            return self._repo_path(Path("data/derived") / _DERIVED[key])
        if key in _RUNS and (control or (kind == "csv" and key in _ROLES[self.end])):
            return self._repo_path(Path("runs") / _RUNS[key])
        if name in self.embryos and kind in {"json", "hash"}:
            if group == "transform":
                return self._repo_path(Path("data/derived/transforms") / f"{name}.json")
            if group == "envelope" and (control or (self.end == "advance" and name != self.fold)):
                return self._repo_path(Path("data/derived/m1/embryo_envelope") / f"{name}.json")
        if (kind == "csv" and group in {"cache_sites", "cache_steps"} and
                self.end == "advance" and name in self.embryos and name != self.fold):
            return _path(self.out_root, Path("kappa_cache") / f"{name}_{group.removeprefix('cache_')}.csv")
        if group == "advance" and self.end == "score" and name in ADVANCE_FILES:
            file = Path(ADVANCE_FILES[name])
            if file.suffix == f".{kind}":
                return _path(self.out_root, Path("advance") / self.fold / file)
        raise GateRefusal(f"{self.end}/{self.fold} cannot {kind} {key}")

    @staticmethod
    def _digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def _verify(self, key, path):
        if key in self._expected and key not in self._checked:
            if self._digest(path) != self._expected[key]:
                raise InputStop(f"SHA-256 mismatch: {key}")
            self._checked.add(key)

    def _readable(self, key, kind):
        path = self._locate(key, kind)
        self._verify(key, path)
        return path

    def sha256(self, key):
        return self._digest(self._locate(key, "hash"))

    def lock_json(self, key, expected_digest=None):
        self._active()
        if self.end != "control" or key not in {"lock", "started"}:
            raise GateRefusal("lock reads require the control role")
        raw = self._locate(key, "json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected_digest is not None and digest != expected_digest:
            raise InputStop(f"SHA-256 mismatch: {key}")
        return digest, json.loads(raw)

    def read_json(self, key):
        self._active()
        if self.end == "control":
            return self.lock_json(key)[1]
        return json.loads(self._readable(key, "json").read_bytes())

    def read_npz(self, key):
        with np.load(self._readable(key, "npz"), allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}

    def read_name_dictionary(self):
        return cshaper.read_name_dictionary(self._readable("names", "names"))

    def _require_t0(self):
        if self._t0 is None:
            raise GateRefusal("initial frames not set")

    def read_csv(self, key, **kw):
        self._active()
        restricted = (self.end == "advance" and key in _DERIVED) or key == "old_by_fold"
        if restricted and kw:
            raise GateRefusal("parser options are fixed for restricted tables")
        if self.end == "advance" and key in _DERIVED:
            self._require_t0()
        if key == "seg_centroids" and self.end == "advance":
            kw["usecols"] = ["embryo", "frame", "cell", "n_voxels"]
        table = pd.read_csv(self._readable(key, "csv"), **kw)
        if self.end == "advance" and key in _DERIVED:
            return table.loc[table.embryo.isin(set(self.embryos) - {self.fold})].copy()
        if key == "old_by_fold":
            return table.loc[table.arm.eq("N") & table.fold.eq(self.fold)].copy()
        return table

    def train_tables(self):
        self._active()
        if self.end != "advance":
            raise GateRefusal("training tables require the advance role")
        return tuple(self.read_csv(key) for key in ("traj", "cells", "events"))

    def heldout_schedule_inputs(self):
        self._active()
        if self.end != "advance":
            raise GateRefusal("held-out clock requires the advance role")
        self._require_t0()
        traj = pd.read_csv(self._readable("traj", "csv"), usecols=_HELD_TRAJ)
        events = pd.read_csv(self._readable("events", "csv"), usecols=["embryo", *EVENT_COLUMNS])
        held = traj.loc[traj.embryo.eq(self.fold), _HELD_TRAJ].copy()
        held.loc[held.frame.ne(self._t0[self.fold]), ["ap", "lr", "dv"]] = np.nan
        return held, events.loc[events.embryo.eq(self.fold), ["embryo", *EVENT_COLUMNS]].copy()

    def read_segcell(self, embryo, frame):
        self._active()
        if self.end == "control" or embryo not in self.embryos:
            raise GateRefusal(f"segmentation not allowed: {embryo}/{frame}")
        self._require_t0()
        allowed = {self._t0[embryo]}
        if self.end == "cache":
            allowed.update(self._candidates.get(embryo, ()))
        elif embryo != self.fold:
            allowed.clear()
        elif self.end == "score":
            allowed.update(self._landmarks or ())
        if frame not in allowed:
            raise GateRefusal(f"segmentation not allowed: {embryo}/{frame}")
        root = Path(self.cfg.dataset_g_dir)
        if embryo not in self._seg_paths:
            _path(root, Path(embryo) / "SegCell")
            self._seg_paths[embryo] = cshaper.list_segcell_files(root, embryo)
        path = self._seg_paths[embryo][frame]
        return cshaper.read_segcell_labels(_path(root, path.relative_to(root)))
