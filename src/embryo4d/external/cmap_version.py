"""Frozen CMap protocol settings. This module has no adapter dependencies."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


_REPO = Path(__file__).resolve().parents[3]
_REFERENCE_SHA = "91f107f2dd72a1caa0bf1dbded31af69c5f210f0ab5cc06fe04bd7f79add05c7"
_PROTOCOLS_V1 = {
    "docs/plans/2026-12-12-cmap-within-set-protocol-final-claude.md":
        "19cfa0f80a583a8e67812839aebc8a3869021d84effb655bfe27cc6c126c9448",
    "docs/plans/2026-12-12-cmap-within-set-protocol-amendment1-final-claude.md":
        "31e716a655caae934524161efc6d91cf649aef06e38e10c7f1bc0fc4c8871848",
}
_PROTOCOLS_V2 = {
    **_PROTOCOLS_V1,
    "docs/plans/2026-12-16-cmap-protocol-v2-final-claude.md":
        "29c4f56f1a3e2a0aa07f215783cd4cc757258546c9c789fb3e60f6b567b5dcce",
}

V2_DEPENDENCIES = (
    *(f"src/embryo4d/external/{file}.py" for file in (
        "cmap", "cmap_run", "cmap_synth", "cmap_version", "du_roll", "du2019",
        "du_confirm", "du_uncompressed_posthoc", "zenodo50", "zenodo50_synth",
        "du_uncompressed", "du_uncompressed_synth")),
    *(f"src/embryo4d/{file}.py" for file in (
        "baselines/base", "baselines/l0", "baselines/l0_causal", "baselines/l0_corr",
        "audit/km", "audit/flags", "models/anchor", "models/features", "manifest",
        "eval/constants", "eval/membrane_free", "eval/metrics", "eval/runner",
        "events/lineage", "registration/body_axes")),
    "scripts/run_cmap.py", "scripts/run_cmap_gates.py", "scripts/run_cmap_v2.py",
    "tests/test_build_demo.py", "tests/test_cmap_v2.py", "tests/fixtures/cmap_v1_dataset.json",
)


@dataclass(frozen=True)
class CmapVersion:
    name: str
    base_dir: Path
    dev_dir: Path
    groups: Mapping[str, tuple[str, ...]]
    seed_base: int
    recovery_seed: int
    null_seeds: range | tuple[int, ...]
    b_seeds: range | tuple[int, ...]
    a_seeds: range | tuple[int, ...]
    dev_seeds: tuple[int, int]
    protocols: Mapping[str, str]
    extra_protected: tuple[Path, ...]
    reference_sha256: str
    source_expected: Mapping[str, str] | None

    def __post_init__(self):
        object.__setattr__(self, "groups", MappingProxyType({
            name: tuple(members) for name, members in self.groups.items()
        }))
        object.__setattr__(self, "protocols", MappingProxyType(dict(self.protocols)))
        if self.source_expected is not None:
            object.__setattr__(self, "source_expected", MappingProxyType(dict(self.source_expected)))

    @property
    def checks_dir(self):
        return self.base_dir / "checks"

    @property
    def marker_path(self):
        return self.base_dir / "UNSEALED.json"

    @cached_property
    def group_of(self):
        return MappingProxyType({
            embryo: group for group, members in self.groups.items() for embryo in members
        })

    @cached_property
    def expected_folds(self):
        return MappingProxyType({
            group: len(self.group_of) - len(members) for group, members in self.groups.items()
        })


V1 = CmapVersion(
    name="v1", base_dir=_REPO / "runs/cmap_confirmation", dev_dir=_REPO / "runs/cmap_dev",
    groups={
        "G1": ("WT_Sample1", "WT_Sample3", "WT_Sample8"),
        "G2": ("WT_Sample4", "WT_Sample5"), "G3": ("WT_Sample2",),
        "G4": ("WT_Sample6",), "G5": ("WT_Sample7",),
    },
    seed_base=20261501, recovery_seed=20261510, null_seeds=range(20261511, 20261531),
    b_seeds=range(20261531, 20261551), a_seeds=range(20261551, 20261556),
    dev_seeds=(20269981, 20269982), protocols=_PROTOCOLS_V1, extra_protected=(),
    reference_sha256=_REFERENCE_SHA, source_expected=None,
)
V2 = CmapVersion(
    name="v2", base_dir=_REPO / "runs/cmap_confirmation_v2", dev_dir=_REPO / "runs/cmap_dev_v2",
    groups={
        "H1": ("WT_Sample1", "WT_Sample8"), "H2": ("WT_Sample4", "WT_Sample5"),
        "H3": ("WT_Sample2",), "H4": ("WT_Sample3",),
        "H5": ("WT_Sample6",), "H6": ("WT_Sample7",),
    },
    seed_base=20261701, recovery_seed=20261710, null_seeds=range(20261711, 20261731),
    b_seeds=range(20261731, 20261751), a_seeds=range(20261751, 20261756),
    dev_seeds=(20269983, 20269984), protocols=_PROTOCOLS_V2, extra_protected=(V1.base_dir,),
    reference_sha256=_REFERENCE_SHA,
    source_expected={
        "X.csv": "c19c80336c557950bb14117c3aed6c4e0026a0e7933c32a9eec9f720552bb990",
        "fit.json": "9215cefdb6caa67bf9b21cfaeaaaab605a66108b9e2b4b144747fbe729b93a31",
    },
)


def get(name):
    return {"v1": V1, "v2": V2}[name]
