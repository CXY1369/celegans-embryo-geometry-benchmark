"""Smoke tests for package import and configuration loading (T1)."""

from pathlib import Path

import embryo4d
from embryo4d.config import find_repo_root, load_config


def test_import_package() -> None:
    assert hasattr(embryo4d, "__version__")
    assert isinstance(embryo4d.__version__, str)


def test_load_example_config() -> None:
    repo_root = find_repo_root()
    example_path = repo_root / "configs" / "paths.example.yaml"
    assert example_path.is_file()

    cfg = load_config(example_path)
    assert len(cfg.embryos) == 17
    assert cfg.embryos[0] == "Sample04"
    assert cfg.embryos[-1] == "Sample20"
    assert cfg.dt_min_group1 == 1.390
    assert cfg.seg_voxel_um == 0.25
    assert cfg.derived_dir == (repo_root / "data" / "derived").resolve()
    assert isinstance(cfg.cd_dir, Path)
