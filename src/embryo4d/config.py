"""Configuration loader for embryo4d."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root by walking upwards until pyproject.toml is found."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return cur


@dataclass(frozen=True)
class ProjectConfig:
    """Resolved project paths and dataset parameters."""

    repo_root: Path
    config_path: Path
    cd_dir: Path
    dataset_g_dir: Path
    dataset_h_zip: Path
    standard_ds1_dir: Path
    standard_ds1_frame1_mat: Path
    standard_ds1_cellname_mat: Path
    supplementary_data_1_xlsx: Path
    supplementary_data_2_xlsx: Path
    derived_dir: Path
    runs_dir: Path
    reports_dir: Path
    embryos: tuple[str, ...]
    dt_min_group1: float
    seg_voxel_um: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_root": str(self.repo_root),
            "config_path": str(self.config_path),
            "cd_dir": str(self.cd_dir),
            "dataset_g_dir": str(self.dataset_g_dir),
            "dataset_h_zip": str(self.dataset_h_zip),
            "standard_ds1_dir": str(self.standard_ds1_dir),
            "standard_ds1_frame1_mat": str(self.standard_ds1_frame1_mat),
            "standard_ds1_cellname_mat": str(self.standard_ds1_cellname_mat),
            "supplementary_data_1_xlsx": str(self.supplementary_data_1_xlsx),
            "supplementary_data_2_xlsx": str(self.supplementary_data_2_xlsx),
            "derived_dir": str(self.derived_dir),
            "runs_dir": str(self.runs_dir),
            "reports_dir": str(self.reports_dir),
            "embryos": list(self.embryos),
            "dt_min_group1": self.dt_min_group1,
            "seg_voxel_um": self.seg_voxel_um,
        }


def _resolve_path(raw: str, repo_root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (repo_root / p).resolve()


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    """Load YAML config from explicit path, EMBRYO4D_CONFIG, or configs/paths.local.yaml."""
    repo_root = find_repo_root()
    if config_path is None:
        env_path = os.environ.get("EMBRYO4D_CONFIG")
        if env_path:
            cfg_path = Path(env_path).resolve()
        else:
            local_cfg = repo_root / "configs" / "paths.local.yaml"
            example_cfg = repo_root / "configs" / "paths.example.yaml"
            cfg_path = local_cfg if local_cfg.is_file() else example_cfg
    else:
        cfg_path = Path(config_path)
        if not cfg_path.is_absolute():
            cfg_path = (repo_root / cfg_path).resolve()

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    paths = data["paths"]
    dataset = data["dataset"]

    return ProjectConfig(
        repo_root=repo_root,
        config_path=cfg_path,
        cd_dir=_resolve_path(paths["cd_dir"], repo_root),
        dataset_g_dir=_resolve_path(paths["dataset_g_dir"], repo_root),
        dataset_h_zip=_resolve_path(paths["dataset_h_zip"], repo_root),
        standard_ds1_dir=_resolve_path(paths["standard_ds1_dir"], repo_root),
        standard_ds1_frame1_mat=_resolve_path(paths["standard_ds1_frame1_mat"], repo_root),
        standard_ds1_cellname_mat=_resolve_path(paths["standard_ds1_cellname_mat"], repo_root),
        supplementary_data_1_xlsx=_resolve_path(paths["supplementary_data_1_xlsx"], repo_root),
        supplementary_data_2_xlsx=_resolve_path(paths["supplementary_data_2_xlsx"], repo_root),
        derived_dir=_resolve_path(paths["derived_dir"], repo_root),
        runs_dir=_resolve_path(paths["runs_dir"], repo_root),
        reports_dir=_resolve_path(paths["reports_dir"], repo_root),
        embryos=tuple(dataset["embryos"]),
        dt_min_group1=float(dataset["dt_min_group1"]),
        seg_voxel_um=float(dataset["seg_voxel_um"]),
    )
