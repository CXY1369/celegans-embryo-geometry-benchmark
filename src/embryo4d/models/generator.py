"""M2 level-1 B2 rollout generator."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch

from embryo4d.baselines.base import B2TestInputs, BaseGenerator, SAMPLE_COLUMNS, TrainTables
from embryo4d.baselines.l2 import L2Generator, _positive_daughter_is_d1, sample_vmf_3d
from embryo4d.eval.anonymize import (
    FIXED_IDENTITY_DIVISIONS,
    CausalDivisionEvent,
    CausalDisappearEvent,
    CausalEvalQuery,
    CausalEvent,
)
from embryo4d.eval.harness_m2 import build_inner_split
from embryo4d.models.division import DivisionAnchorSet, DivisionNet, DivisionOperator, build_division_anchor_set
from embryo4d.models.anchor import T0_BIRTH_RULES, CausalAnchor, build_deviation_set, centered_anchor, loo_causal_anchors
from embryo4d.models.features import (
    DT_MIN,
    GROUPS,
    KNN_K,
    POS_SCALE_UM,
    B2EventCursor,
    DivisionRecord,
    FrameState,
    apply_lineage_step,
    build_training_set,
    encode_frame,
    t0_attrs_b1,
    t0_attrs_b2,
)
from embryo4d.models.migration import (
    TIME_WINDOW_WEIGHTING, MigrationNet, MigrationOperator, _moving_cells_by_frame, time_window_weights,
)
from embryo4d.models.repulsion import (
    ALPHA_BOOT_SEED,
    ALPHA_N_BOOT,
    REPULSION_FORM,
    RepulsionFit,
    RepulsionStop,
    _pairs_from_neighbors,
    fit_inputs,
    fit_repulsion,
    r0_at,
    repulsion_displacement,
    residual_deviation,
    undirected_knn_pairs,
)
from embryo4d.models.noise_prior import NOISE_PRIOR_FORM, W_CUT, fit_lambda
from embryo4d.models.reversion import REVERSION_FORM, WINDOWS, fit_kappa, reversion_displacement, reversion_residual

if TYPE_CHECKING:
    from embryo4d.models.exclusion import ExclusionParams

V107_MIG_META_KEYS = {
    "t0_birth", "pi", "noise_prior", "edge_geometry", "reversion",
    "loss_weighting_table", "seed_config", "cv_seed_base",
}
V107_DIV_META_KEYS = {"division_base", "head", "dropped", "seed_config", "cv_seed_base"}

_STAGE_B_SWITCH_VALUES = {
    "pi": ("none", "short_range_exclusion_v1"),
    "noise_prior": ("none", "bond_precision_v1"),
    "edge_geometry": ("static", "dynamic_proposal_v1"),
    "division_base": ("mother_pos", "anchor_midpoint_v1", "anchor_midpoint_sep_prior_v1"),
    "reversion": ("none", "kappa_piecewise_v1"),
}


class _L2VelocityMigration:
    def __init__(self, l2: L2Generator) -> None:
        self.l2 = l2

    def displacement(self, keys: Sequence[str], cell_lifespans: dict[str, dict[str, Any]]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for key in keys:
            lifespan = cell_lifespans[str(key)]
            velocity = self.l2._get_vel(
                str(key), str(lifespan["founder"]), int(lifespan["generation"])
            )
            rows.append(np.asarray(velocity, dtype=np.float64) * DT_MIN)
        if not rows:
            return np.empty((0, 3), dtype=np.float64)
        return np.stack(rows, axis=0)


@dataclass
class _SampleRngs:
    torch_rng: torch.Generator
    np_rng: np.random.Generator
    mig_rng: torch.Generator | None


class _M2B1Handler:
    def __init__(
        self,
        generator: "M2Generator",
        t0_state: dict[str, np.ndarray],
        t0_generations: dict[str, int],
        M: int,
        seeds: list[int],
    ) -> None:
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")
        self._generator = generator
        attrs, pos = t0_attrs_b1(t0_state, t0_generations)
        pos -= pos.mean(axis=0)
        frame0 = FrameState("B1", 0, 0.0, attrs, pos)
        self._frames = [frame0 for _ in range(int(M))]
        self._rngs = [generator._make_rngs(int(seed)) for seed in seeds]
        self._k = 0
        self._buffer_div: list[DivisionRecord] = []
        self._buffer_dis: list[str] = []
        self._last_t = 0.0

    def _project_attrs(self, target_frame: int):
        attrs = self._frames[0].attrs
        divisions = self._buffer_div
        disappear = self._buffer_dis
        for _ in range(self._k, int(target_frame)):
            attrs, _ = apply_lineage_step(attrs, divisions, disappear)
            divisions = []
            disappear = []
        return attrs

    @staticmethod
    def _metadata_error(detail: str) -> None:
        raise ValueError(f"event metadata: {detail}")

    def _validate_disappear(self, ev: CausalDisappearEvent, attrs) -> None:
        if ev.cell_key not in attrs.keys:
            self._metadata_error(f"unknown disappear cell {ev.cell_key!r}")
        if ev.cell_key in self._buffer_dis or any(
            record.mother_key == ev.cell_key for record in self._buffer_div
        ):
            self._metadata_error(f"duplicate disappear cell {ev.cell_key!r}")

    def _validate_division(self, ev: CausalDivisionEvent, attrs) -> None:
        buffer_mothers = {record.mother_key for record in self._buffer_div}
        if ev.mother_key not in attrs.keys:
            self._metadata_error(f"unknown division mother {ev.mother_key!r}")
        if ev.mother_key in buffer_mothers or ev.mother_key in self._buffer_dis:
            self._metadata_error(f"duplicate division mother {ev.mother_key!r}")
        mother_idx = attrs.keys.index(ev.mother_key)
        mother_generation = int(attrs.generation[mother_idx])
        if int(ev.mother_generation) != mother_generation:
            self._metadata_error(
                f"mother generation {ev.mother_generation} != {mother_generation}"
            )
        if int(ev.daughter_generation) != mother_generation + 1:
            self._metadata_error("daughter generation is not mother generation + 1")
        expected_fixed = ev.mother_key in FIXED_IDENTITY_DIVISIONS
        if bool(ev.is_fixed_identity) != expected_fixed:
            self._metadata_error("is_fixed_identity does not match the mother key")
        if expected_fixed:
            expected_daughters = tuple(sorted(FIXED_IDENTITY_DIVISIONS[ev.mother_key]))
        else:
            expected_daughters = (ev.mother_key + ".c0", ev.mother_key + ".c1")
        if tuple(ev.daughter_keys) != expected_daughters:
            self._metadata_error(
                f"daughter keys {tuple(ev.daughter_keys)!r} != {expected_daughters!r}"
            )

    def _advance(self) -> None:
        t_lo = self._k * DT_MIN
        t_hi = (self._k + 1) * DT_MIN
        assert all(t_lo < record.t_min <= t_hi + 1e-9 for record in self._buffer_div)
        divisions, disappear = self._buffer_div, self._buffer_dis
        for m in range(len(self._frames)):
            self._frames[m] = self._generator._step(
                self._frames[m], divisions, disappear, self._rngs[m]
            )
        self._buffer_div, self._buffer_dis = [], []
        self._k += 1

    def on_event(self, ev: CausalEvent) -> pd.DataFrame | None:
        if not isinstance(ev, (CausalDivisionEvent, CausalDisappearEvent, CausalEvalQuery)):
            raise TypeError(f"Unknown causal event type: {type(ev).__name__}")
        t = float(ev.t_min)
        if not np.isfinite(t) or t < 0.0:
            raise ValueError("event time must be finite and >= 0")
        if t < self._last_t - 1e-12:
            raise RuntimeError("non-monotonic causal event stream")

        if isinstance(ev, (CausalDivisionEvent, CausalDisappearEvent)):
            if t <= self._k * DT_MIN + 1e-9:
                raise RuntimeError("event falls in an interval already advanced past")
            interval = max(0, int(np.ceil((t - 1e-9) / DT_MIN)) - 1)
            projected_attrs = self._project_attrs(interval)
            if isinstance(ev, CausalDivisionEvent):
                self._validate_division(ev, projected_attrs)
            else:
                self._validate_disappear(ev, projected_attrs)
            self._last_t = t
            while self._k < interval:
                self._advance()
            if isinstance(ev, CausalDivisionEvent):
                self._buffer_div.append(
                    DivisionRecord(t, ev.mother_key, tuple(ev.daughter_keys))
                )
            else:
                self._buffer_dis.append(ev.cell_key)
            return None

        grid = round(t / DT_MIN)
        if abs(t - grid * DT_MIN) > 1e-6:
            raise ValueError("query time is not on the DT_MIN grid")
        if grid < self._k:
            raise RuntimeError("query is earlier than the current frame")
        projected_attrs = self._project_attrs(grid)
        if any(key not in projected_attrs.keys for key in ev.active_keys):
            missing = next(key for key in ev.active_keys if key not in projected_attrs.keys)
            raise KeyError(missing)
        self._last_t = t
        while self._k < grid:
            self._advance()
        rows: list[tuple[int, str, float, float, float, float]] = []
        for sample_id, frame in enumerate(self._frames):
            positions = {key: frame.pos[i] for i, key in enumerate(frame.attrs.keys)}
            for key in ev.active_keys:
                point = positions[key]
                rows.append((sample_id, key, t, float(point[0]), float(point[1]), float(point[2])))
        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))


class M2Generator(BaseGenerator):
    """B2 generator using an M2 or L2 division source and M2/L2 migration."""

    name = "M2"
    last_fit_seconds: dict[tuple[str, str], float] = {}
    last_sample_seconds: dict[tuple[str, str], float] = {}
    last_loss_curves: dict[tuple[str, str], list[float]] = {}

    def __init__(
        self,
        group: str,
        division: str,
        migration: str,
        fold_id: int,
        c: int,
        all_embryos: Sequence[str],
        sigma_aug_um: float = 0.5,
        migration_target: str = "clean",
        sigma_aug_mig_um: float | None = None,
        epochs_div: int = 200,
        hidden: int = 128,
        division_weights: str | None = None,
        migration_weights: str | None = None,
        epochs_mig: int = 20,
        multistep: bool = False,
        base_c: int | None = None,
        sampling_mode: str = "full",
        migration_input: str = "position",
        edge_deviation: bool = False,
        repulsion: str = "none",
        loss_weighting: str = "row",
        repulsion_fit: str | None = None,
        t0_birth: str = "zero",
        pi: str = "none",
        noise_prior: str = "none",
        edge_geometry: str = "static",
        division_base: str = "mother_pos",
        reversion: str = "none",
        seed_config: int | None = None,
        cv_seed_base: int | None = None,
        expected_train_embryos: Sequence[str] | None = None,
    ) -> None:
        self.group = str(group)
        self.division = str(division)
        self.migration = str(migration)
        self.fold_id = int(fold_id)
        self.c = int(c)
        self.all_embryos = tuple(sorted(str(x) for x in all_embryos))
        self.sigma_aug_um = float(sigma_aug_um)
        self.migration_target = str(migration_target)
        self.sigma_aug_mig_um = float(self.sigma_aug_um if sigma_aug_mig_um is None else sigma_aug_mig_um)
        self.epochs_div = int(epochs_div)
        self.hidden = int(hidden)
        self.division_weights = division_weights
        self.migration_weights = migration_weights
        self.epochs_mig = int(epochs_mig)
        self.multistep = bool(multistep)
        self.base_c = self.c if base_c is None else int(base_c)
        self.sampling_mode = str(sampling_mode)
        self.migration_input = str(migration_input)
        self.edge_deviation = bool(edge_deviation)
        self.repulsion = str(repulsion)
        self.loss_weighting = str(loss_weighting)
        self.repulsion_fit = repulsion_fit
        self.t0_birth = str(t0_birth)
        self.pi = str(pi)
        self.noise_prior = str(noise_prior)
        self.edge_geometry = str(edge_geometry)
        self.division_base = str(division_base)
        self.reversion = str(reversion)
        if seed_config is not None and cv_seed_base is not None:
            raise ValueError("seed_config and cv_seed_base are mutually exclusive")
        self.seed_config = None if seed_config is None else int(seed_config)
        self.cv_seed_base = None if cv_seed_base is None else int(cv_seed_base)
        self.expected_train_embryos = (
            None if expected_train_embryos is None else tuple(sorted(str(x) for x in expected_train_embryos))
        )
        self.repulsion_fit_result: RepulsionFit | None = None
        self.anchor: CausalAnchor | None = None
        self.pi_params: ExclusionParams | None = None
        self.noise_prior_fit: dict | None = None
        self.kappa_fit_result: dict | None = None
        self.l2: L2Generator | None = None
        self.division_op: DivisionOperator | None = None
        self.division_anchor_set: DivisionAnchorSet | None = None
        self.migration_plug: _L2VelocityMigration | None = None
        self.migration_op: MigrationOperator | None = None
        self.division_loss_curve: list[float] = []
        self.migration_loss_curve: list[float] = []
        self.finetune_result: dict[str, object] | None = None
        self.envelope_axes = np.ones(3, dtype=np.float64)
        self.fit_stage_seconds: dict[str, float] = {}

    def _stage_b_switches(self) -> list[str]:
        active = [name for name, values in _STAGE_B_SWITCH_VALUES.items() if getattr(self, name) != values[0]]
        if self.loss_weighting == "time_window_equal_v1":
            active.append("loss_weighting")
        return active

    def _validate_fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> tuple[list[str], dict[str, Any]]:
        if self.group not in GROUPS:
            raise ValueError(f"unknown group: {self.group!r}")
        expected_mode = GROUPS[self.group].mode
        if mode != expected_mode:
            raise ValueError(f"group {self.group} requires mode {expected_mode}, got {mode}")
        if frame != "centered":
            raise ValueError(f"M2Generator requires frame='centered', got {frame!r}")
        if self.migration not in {"l2_velocity", "m2"}:
            raise ValueError(f"unsupported migration: {self.migration!r}")
        if self.migration_target not in {"clean", "noisy_current"}:
            raise ValueError(f"unsupported migration_target: {self.migration_target!r}")
        if self.migration_input not in {"position", "anchor_deviation"}:
            raise ValueError(f"unsupported migration_input: {self.migration_input!r}")
        if self.t0_birth not in T0_BIRTH_RULES:
            raise ValueError(f"unsupported t0_birth: {self.t0_birth!r}")
        for name, values in _STAGE_B_SWITCH_VALUES.items():
            value = getattr(self, name)
            if value not in values:
                raise ValueError(f"unsupported {name}: {value!r}")
        if self.t0_birth == "zero" and not self._stage_b_switches() and self.loss_weighting in {"row", "frame"}:
            if (self.edge_deviation, self.repulsion, self.loss_weighting) not in {
                (False, "none", "row"),
                (True, "none", "row"),
                (True, REPULSION_FORM, "row"),
                (True, REPULSION_FORM, "frame"),
            }:
                raise ValueError("unsupported combination of edge_deviation, repulsion, and loss_weighting")
        else:
            if self.t0_birth != "median_beff_v1":
                raise ValueError("v1.0.7 model switches require t0_birth='median_beff_v1'")
            if self.repulsion != REPULSION_FORM:
                raise ValueError(f"v1.0.7 model switches require repulsion={REPULSION_FORM!r}")
            if not (
                self.group == "C2" and self.migration_input == "anchor_deviation" and self.edge_deviation
                and self.loss_weighting in {"frame", "time_window_equal_v1"}
            ):
                raise ValueError(
                    "v1.0.7 model switches require group C2, migration_input='anchor_deviation', "
                    "edge_deviation=True, and loss_weighting='frame' or 'time_window_equal_v1'"
                )
        if self.edge_deviation and (self.group != "C2" or self.migration_input != "anchor_deviation"):
            raise ValueError("edge_deviation requires group C2 and migration_input='anchor_deviation'")
        if self.repulsion_fit is not None and self.repulsion == "none":
            raise ValueError("repulsion_fit requires repulsion")
        if self.migration_input == "anchor_deviation":
            if self.group not in {"B2", "C2"}:
                raise ValueError("anchor_deviation requires group B2 or C2")
            if self.migration != "m2":
                raise ValueError("anchor_deviation requires migration='m2'")
            if self.multistep:
                raise ValueError("anchor_deviation does not support multistep")
            if self.migration_target != "clean":
                raise ValueError("anchor_deviation requires migration_target='clean'")
        if self.division not in {"m2", "l2"}:
            raise ValueError(f"unsupported division: {self.division!r}")
        if self.division_base != "mother_pos" and self.division != "m2":
            raise ValueError("anchor-based division requires division='m2'")
        if expected_mode == "B1" and (self.division != "m2" or self.migration != "m2"):
            raise ValueError("B1-mode groups require division='m2' and migration='m2'")
        if expected_mode == "B2" and self.division == "m2" and self.group not in {"B2", "C2"}:
            raise ValueError(f"M2 division requires group B2 or C2, got {self.group!r}")
        if self.migration == "l2_velocity" and self.division == "l2" and self.group != "B2":
            raise ValueError("L2 division with l2_velocity is only available for group B2")
        if expected_mode == "B2" and self.migration == "m2" and self.group not in {"B2", "C2"}:
            raise ValueError(f"M2 migration requires group B2 or C2, got {self.group!r}")
        if self.multistep and self.division != "m2" and self.migration_weights is None:
            raise ValueError("multistep finetune requires division='m2'")
        if self.multistep and self.migration_target != "clean":
            raise ValueError("noisy_current migration_target cannot use multistep finetune")
        if not self.multistep and self.base_c != self.c and self.migration_target == "clean" and self.migration_input == "position":
            raise ValueError("base_c must equal c when multistep is False")
        if self.sampling_mode not in {"full", "migration_mean", "all_mean", "no_delta_g2_5"}:
            raise ValueError(f"unsupported sampling_mode: {self.sampling_mode!r}")
        if self.sampling_mode == "no_delta_g2_5" and self.division != "m2":
            raise ValueError("no_delta_g2_5 requires division='m2'")
        train_from_tables = sorted(train_tables.trajectories["embryo"].astype(str).unique().tolist())
        registered = sorted(str(x) for x in registration.get("train_embryos", []))
        envelopes = registration.get("train_envelopes")
        if not isinstance(envelopes, dict):
            raise ValueError("registration must contain train_envelopes")
        envelope_embryos = sorted(str(x) for x in envelopes)
        if self.expected_train_embryos is None:
            _, inner_embryos, _ = build_inner_split(self.fold_id, list(self.all_embryos))
            expected = sorted(str(x) for x in inner_embryos)
        else:
            from embryo4d.eval.cv_inner import CV_I0

            expected = list(self.expected_train_embryos)
            outside_i0 = set(expected) - set(CV_I0)
            if outside_i0:
                raise ValueError(f"expected_train_embryos must be a subset of CV_I0: {sorted(outside_i0)}")
            # Cells, events and last-frame maps can also affect the fitted anchor.
            for source, embryos in (
                ("cells", train_tables.cells["embryo"]),
                ("events", train_tables.events["embryo"]),
                ("last_frames", train_tables.last_frames),
            ):
                extras = set(map(str, embryos)) - set(expected)
                if extras:
                    raise ValueError(f"training embryo sets do not match: {source} contains {sorted(extras)}")
        if not (train_from_tables == registered == envelope_embryos == expected):
            raise ValueError(
                "training embryo sets do not match: "
                f"tables={train_from_tables}, registration={registered}, "
                f"envelopes={envelope_embryos}, inner={expected}"
            )
        return train_from_tables, envelopes

    @staticmethod
    def _weight_metadata_path(weights: str | Path) -> Path:
        path = Path(weights)
        return path.with_suffix(".json")

    def _expected_weight_metadata(self, train_embryos: Sequence[str]) -> dict[str, Any]:
        metadata = {
            "group": self.group,
            "seed": self._division_seed(),
            "epochs": self.epochs_div,
            "sigma_aug_um": self.sigma_aug_um,
            "train_embryos": sorted(str(x) for x in train_embryos),
            "hidden": self.hidden,
        }
        if self.cv_seed_base is not None:
            metadata["cv_seed_base"] = self.cv_seed_base
        if self.division_base != "mother_pos":
            if self.division_anchor_set is None:
                raise ValueError("division_base metadata requires the fitted division anchors")
            metadata.update(division_base=self.division_base, head=self._division_head(),
                            dropped=self.division_anchor_set.dropped)
        return metadata

    def _division_head(self) -> str:
        return "sep_gauss" if self.division_base == "anchor_midpoint_sep_prior_v1" else "vmf"

    def _seed(self, config: int) -> int:
        return 20261130 + 10000 * GROUPS[self.group].generator_idx + 100 * self.fold_id + int(config)

    def _division_seed(self) -> int:
        return self._seed(self.base_c) if self.cv_seed_base is None else self.cv_seed_base + 2

    def _migration_seed(self, config: int) -> int:
        if self.cv_seed_base is not None:
            return self.cv_seed_base + 1
        return self._seed(config if self.seed_config is None else self.seed_config)

    def _expected_migration_metadata(
        self, train_embryos: Sequence[str], sigma_z: np.ndarray, repulsion_fit: RepulsionFit | None = None,
    ) -> dict[str, Any]:
        finetune = None
        if self.multistep:
            finetune = {
                "seed": self._migration_seed(self.c),
                "steps": 2000,
                "n_start": 4,
                "horizon": 4,
                "lr": 1e-4,
                "division_seed": self._division_seed(),
                "division_epochs": self.epochs_div,
            }
        metadata = {
            "group": self.group,
            "seed": self._migration_seed(self.c if self.migration_input == "anchor_deviation" else self.base_c),
            "epochs": self.epochs_mig,
            "sigma_aug_um": self.sigma_aug_mig_um,
            "train_embryos": sorted(str(x) for x in train_embryos),
            "hidden": self.hidden,
            "sigma_z": [float(x) for x in np.asarray(sigma_z, dtype=np.float64)],
            "multistep": self.multistep,
            "finetune": finetune,
            "migration_target": self.migration_target,
            "migration_input": self.migration_input,
            "extra_dim": MigrationNet(
                self.group, hidden=self.hidden, deviation_input=self.migration_input == "anchor_deviation",
                edge_deviation=self.edge_deviation,
            ).extra_dim,
            "edge_deviation": self.edge_deviation,
            "loss_weighting": self.loss_weighting,
            "repulsion": None if repulsion_fit is None else repulsion_fit.metadata(),
            "pos_scale_um": POS_SCALE_UM,
            "anchor": None if self.migration_input == "position" else {
                "kind": "l0_causal",
                "train": "leave_one_embryo_out",
                "inference": "full_table",
            },
        }
        if self.t0_birth != "zero":
            if self.anchor is None or self.anchor.t0_birth is None:
                raise ValueError("t0_birth metadata requires the fitted anchor")
            metadata["t0_birth"] = {
                "rule": self.t0_birth,
                "table": dict(self.anchor.t0_birth),
                "info": self.anchor.t0_birth_info,
            }
        if self.seed_config is not None:
            metadata["seed_config"] = self.seed_config
        if self.cv_seed_base is not None:
            metadata["cv_seed_base"] = self.cv_seed_base
        if self.pi != "none":
            if self.pi_params is None:
                raise ValueError("pi metadata requires the fitted exclusion parameters")
            metadata["pi"] = self.pi_params.metadata()
        if self.noise_prior != "none":
            if self.noise_prior_fit is None:
                raise ValueError("noise_prior metadata requires a fitted lambda")
            metadata["noise_prior"] = {
                "form": NOISE_PRIOR_FORM, "lambda": self.noise_prior_fit["lambda"],
                "rho_target": self.noise_prior_fit["rho_target"], "lambda_curve": self.noise_prior_fit["curve"],
                "n_zero_variance_frames": self.noise_prior_fit["n_zero_variance_frames"],
                "knn": KNN_K, "w_cut": W_CUT, "graph": "full_frame_filtered",
            }
        if self.edge_geometry != "static":
            metadata["edge_geometry"] = self.edge_geometry
        if self.reversion != "none":
            if self.kappa_fit_result is None:
                raise ValueError("reversion metadata requires fitted kappa")
            metadata["reversion"] = {
                "form": REVERSION_FORM, "kappa_table": self.kappa_fit_result["kappa_table"],
                "windows": [list(window) for window in WINDOWS],
            }
        if self.loss_weighting == TIME_WINDOW_WEIGHTING:
            if self.migration_op is None or self.migration_op.loss_weighting_table is None:
                raise ValueError("time-window metadata requires the fitted frame weights")
            metadata["loss_weighting_table"] = self.migration_op.loss_weighting_table
        return metadata

    @staticmethod
    def _validate_v107_weight_metadata(
        operator: str, keys: set[str], metadata: dict[str, Any], expected: dict[str, Any],
    ) -> None:
        for key in sorted(keys):
            if key not in expected:
                if key in metadata:
                    raise ValueError(f"{operator} weight metadata mismatch for {key}: unexpected key")
                continue
            value = json.loads(json.dumps(expected[key]))
            if key not in metadata or metadata[key] != value:
                raise ValueError(f"{operator} weight metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")

    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
        *,
        fit_operators: frozenset[str] | None = None,
        on_epoch_end: Callable[[str, int, torch.nn.Module], None] | None = None,
    ) -> None:
        fit_start = time.perf_counter()
        known_operators = {"migration", "division"}
        if fit_operators is not None and (not fit_operators or not fit_operators <= known_operators):
            raise ValueError("fit_operators must be a nonempty subset of migration and division")
        selected = known_operators if fit_operators is None else fit_operators
        fit_migration = "migration" in selected
        fit_division = "division" in selected
        if self.multistep and selected != known_operators:
            raise ValueError("multistep requires fitting both operators")
        self.fit_stage_seconds = {}
        self.repulsion_fit_result = None
        train_embryos, envelopes = self._validate_fit(train_tables, registration, mode, frame)
        self.l2 = None
        self.migration_plug = None
        self.anchor = None
        self.pi_params = None
        self.noise_prior_fit = None
        self.kappa_fit_result = None
        self.division_anchor_set = None
        if self.division == "l2" or self.migration == "l2_velocity":
            self.l2 = L2Generator()
            self.l2.fit(train_tables, registration, mode, frame)
            self.migration_plug = _L2VelocityMigration(self.l2)
        self.division_loss_curve = []
        self.migration_loss_curve = []
        self.finetune_result = None

        stage_start = time.perf_counter()
        training = build_training_set(train_tables, envelopes)
        self.fit_stage_seconds["training_tables"] = time.perf_counter() - stage_start
        self.envelope_axes = training.envelope_axes.copy()
        deviation_train = None
        if self.migration_input == "anchor_deviation" and (fit_migration or self.division_base != "mother_pos"):
            stage_start = time.perf_counter()
            self.anchor = CausalAnchor.fit(train_tables, self.t0_birth)
            loo = loo_causal_anchors(train_tables, self.t0_birth)
            self.fit_stage_seconds["anchors"] = time.perf_counter() - stage_start
        if fit_migration and self.migration_input == "anchor_deviation":
            deviation_train = build_deviation_set(training, loo)
            if self.repulsion != "none":
                stage_start = time.perf_counter()
                inputs = fit_inputs(training, loo, train_tables.events)
                boot_seed = ALPHA_BOOT_SEED if self.cv_seed_base is None else self.cv_seed_base + 5
                if self.repulsion_fit is None:
                    result = fit_repulsion(inputs) if self.cv_seed_base is None else fit_repulsion(inputs, seed=boot_seed)
                else:
                    payload = json.loads(Path(self.repulsion_fit).read_text(encoding="utf-8"))
                    expected_fit = {
                        "form": REPULSION_FORM,
                        "train_embryos": list(inputs.train_embryos),
                        "input_sha256": inputs.input_sha256,
                        "n_boot": ALPHA_N_BOOT,
                        "boot_seed": boot_seed,
                    }
                    for key, value in expected_fit.items():
                        if payload.get(key) != value:
                            raise ValueError(f"repulsion_fit mismatch for {key}: {payload.get(key)!r} != {value!r}")
                    result = RepulsionFit.from_json(payload)
                if result.stop_reasons:
                    raise RepulsionStop(", ".join(result.stop_reasons))
                self.fit_stage_seconds["repulsion"] = time.perf_counter() - stage_start
                self.repulsion_fit_result = result
                if self.reversion != "none":
                    from embryo4d.eval.cv_inner import load_cv_rules

                    stage_start = time.perf_counter()
                    deviation_train = residual_deviation(training, deviation_train, result.params(), recompute_sigma=False)
                    self.kappa_fit_result = fit_kappa(training, loo, reversion_rules=load_cv_rules()["reversion"])
                    deviation_train = reversion_residual(
                        training, deviation_train, self.kappa_fit_result["kappa_table"], loo, result.params(),
                    )
                    self.fit_stage_seconds["reversion"] = time.perf_counter() - stage_start
                else:
                    deviation_train = residual_deviation(training, deviation_train, result.params())
                if self.pi != "none":
                    from embryo4d.models.exclusion import exclusion_params_from_fit

                    self.pi_params = exclusion_params_from_fit(result)
        seed = self._division_seed()
        if self.division != "m2" or not fit_division:
            self.division_op = None
        else:
            stage_start = time.perf_counter()
            self.division_op = DivisionOperator(self.group, hidden=self.hidden)
            division_options = {}
            if self.division_base != "mother_pos":
                self.division_anchor_set = build_division_anchor_set(training, train_tables, loo)
                division_options.update(anchor_set=self.division_anchor_set, head=self._division_head())
            if self.division_weights is not None:
                weight_path = Path(self.division_weights)
                metadata_path = self._weight_metadata_path(weight_path)
                if not weight_path.is_file() or not metadata_path.is_file():
                    raise ValueError(f"division_weights requires .pt and matching metadata: {weight_path}")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                expected = self._expected_weight_metadata(train_embryos)
                self._validate_v107_weight_metadata("division", V107_DIV_META_KEYS, metadata, expected)
                for key, value in expected.items():
                    if key in V107_DIV_META_KEYS:
                        continue
                    if metadata.get(key) != value:
                        raise ValueError(f"division weight metadata mismatch for {key}: {metadata.get(key)!r} != {value!r}")
                state_dict = torch.load(weight_path, map_location="cpu")
                model_options = {"head": self._division_head()} if division_options else {}
                self.division_op.net = DivisionNet(self.group, hidden=self.hidden, **model_options)
                self.division_op.net.load_state_dict(state_dict)
                self.division_op.net.eval()
            else:
                if on_epoch_end is not None:
                    division_options["on_epoch_end"] = partial(on_epoch_end, "division")
                self.division_loss_curve = self.division_op.fit(
                    training,
                    sigma_aug_um=self.sigma_aug_um,
                    epochs=self.epochs_div,
                    seed=seed,
                    **division_options,
                )
            self.fit_stage_seconds["division"] = time.perf_counter() - stage_start

        if self.migration == "m2" and fit_migration:
            self.migration_op = MigrationOperator(
                self.group,
                hidden=self.hidden,
                deviation_input=self.migration_input == "anchor_deviation",
                edge_deviation=self.edge_deviation,
            )
            self.migration_op.dynamic_edges = self.edge_geometry != "static"
            if self.noise_prior != "none":
                stage_start = time.perf_counter()
                assert deviation_train is not None
                self.noise_prior_fit = fit_lambda(training, deviation_train, _moving_cells_by_frame(training))
                self.migration_op.noise_lambda = self.noise_prior_fit["lambda"]
                self.fit_stage_seconds["noise_prior"] = time.perf_counter() - stage_start
            if self.pi_params is not None:
                from embryo4d.models.exclusion import sisters_by_train_frame

                self.migration_op.exclusion = self.pi_params
                self.migration_op.sisters_by_frame = sisters_by_train_frame(training, train_tables)
            stage_start = time.perf_counter()
            if self.migration_weights is not None:
                weight_path = Path(self.migration_weights)
                metadata_path = self._weight_metadata_path(weight_path)
                if not weight_path.is_file() or not metadata_path.is_file():
                    raise ValueError(f"migration_weights requires .pt and matching metadata: {weight_path}")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if self.loss_weighting == TIME_WINDOW_WEIGHTING:
                    self.migration_op.frame_weight, self.migration_op.loss_weighting_table = time_window_weights(
                        training, deviation_train,
                    )
                expected = self._expected_migration_metadata(
                    train_embryos, training.sigma_z if deviation_train is None else deviation_train.sigma_z,
                    self.repulsion_fit_result,
                )
                self._validate_v107_weight_metadata("migration", V107_MIG_META_KEYS, metadata, expected)
                defaults = {"edge_deviation": False, "loss_weighting": "row", "repulsion": None}
                if self.migration_input == "position":
                    defaults.update({
                        "migration_input": "position",
                        "extra_dim": 5 if GROUPS[self.group].graph else 4,
                        "pos_scale_um": POS_SCALE_UM,
                        "anchor": None,
                    })
                for key, value in expected.items():
                    if key == "migration_target" or key in V107_MIG_META_KEYS:
                        continue
                    actual = metadata.get(key, defaults.get(key))
                    if actual != value:
                        raise ValueError(f"migration weight metadata mismatch for {key}: {actual!r} != {value!r}")
                metadata_target = metadata.get("migration_target", "clean")
                if metadata_target != self.migration_target:
                    raise ValueError(
                        f"migration weight metadata mismatch for migration_target: "
                        f"{metadata_target!r} != {self.migration_target!r}"
                    )
                self.migration_op.sigma_z = np.asarray(metadata["sigma_z"], dtype=np.float64)
                self.migration_op.net = MigrationNet(
                    self.group, hidden=self.hidden, deviation_input=self.migration_input == "anchor_deviation",
                    edge_deviation=self.edge_deviation,
                )
                self.migration_op.net.load_state_dict(torch.load(weight_path, map_location="cpu"))
                self.migration_op.net.eval()
                self.migration_loss_curve = list(metadata.get("loss_curve", []))
                self.finetune_result = metadata.get("finetune_result")
            else:
                self.migration_loss_curve = self.migration_op.fit(
                    training,
                    sigma_aug_um=self.sigma_aug_mig_um,
                    epochs=self.epochs_mig,
                    seed=self._migration_seed(self.c if self.migration_input == "anchor_deviation" else self.base_c),
                    target_mode=self.migration_target,
                    deviation=deviation_train,
                    loss_weighting=self.loss_weighting,
                    **({"on_epoch_end": partial(on_epoch_end, "migration")} if on_epoch_end is not None else {}),
                )
                if self.multistep:
                    assert self.division_op is not None
                    self.finetune_result = self.migration_op.finetune(
                        train_tables,
                        training,
                        self.division_op,
                        steps=2000,
                        n_start=4,
                        horizon=4,
                        seed=self._migration_seed(self.c),
                        lr=1e-4,
                        weight_decay=1e-4,
                    )
            self.fit_stage_seconds["migration"] = time.perf_counter() - stage_start
        else:
            self.migration_op = None
        self.last_fit_seconds[(self.group, self.division)] = time.perf_counter() - fit_start
        self.last_loss_curves[(self.group, self.division)] = list(self.division_loss_curve)

    def _check_grid(self, test_inputs: B2TestInputs) -> tuple[dict[int, list[tuple[int | None, int, float, tuple[str, ...]]]], int]:
        by_grid: dict[int, list[tuple[int | None, int, float, tuple[str, ...]]]] = {}
        max_grid = 0
        for query in test_inputs.eval_schedule:
            t_min = float(query[2])
            grid = int(round(t_min / DT_MIN))
            if t_min < -1e-6 or abs(t_min - grid * DT_MIN) > 1e-6:
                raise ValueError(f"query time {t_min!r} is not on the DT_MIN grid")
            by_grid.setdefault(grid, []).append(query)
            max_grid = max(max_grid, grid)
        return by_grid, max_grid

    @staticmethod
    def _append_queries(
        rows: list[tuple[int, str, float, float, float, float]],
        sample_id: int,
        queries: Sequence[tuple[int | None, int, float, tuple[str, ...]]],
        attrs_keys: Sequence[str],
        pos: np.ndarray,
    ) -> None:
        positions = {str(key): pos[i] for i, key in enumerate(attrs_keys)}
        for _, _, t_min, active in queries:
            for key in active:
                point = positions[str(key)]
                rows.append((sample_id, str(key), float(t_min), float(point[0]), float(point[1]), float(point[2])))

    def _sample_m2_divisions(
        self,
        frame: FrameState,
        divisions,
        envelope_axes: np.ndarray,
        generator: torch.Generator,
        features=None,
        *,
        base_shift: np.ndarray | None = None,
        sep_prior: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.division_op is not None
        mothers = np.asarray([frame.attrs.keys.index(record.mother_key) for record in divisions], dtype=np.int64)
        mother_pos = frame.pos[mothers]
        if base_shift is not None:
            mother_pos = mother_pos + base_shift
        if features is None:
            features = encode_frame(frame, self.group, envelope_axes, pos=frame.pos)
        mean = self.sampling_mode == "all_mean"
        delta_mask = None
        if self.sampling_mode == "no_delta_g2_5":
            delta_mask = np.asarray([int(frame.attrs.generation[idx]) not in {2, 3, 4, 5} for idx in mothers], dtype=bool)
        fixed_identity = None
        if GROUPS[self.group].mode == "B1":
            fixed_identity = np.asarray(
                [record.mother_key in FIXED_IDENTITY_DIVISIONS for record in divisions],
                dtype=bool,
            )
        options = {"fixed_identity": fixed_identity} if fixed_identity is not None else {}
        if sep_prior is not None:
            options["sep_prior"] = sep_prior
        if not mean and delta_mask is None:
            return self.division_op.sample(features, mothers, mother_pos, generator, **options)
        return self.division_op.sample(
            features,
            mothers,
            mother_pos,
            generator,
            mean=mean,
            delta_noise_mask=delta_mask,
            **options,
        )

    def _next_anchor(self, frame: FrameState, new_attrs, t_next: float) -> np.ndarray:
        next_state = FrameState(
            frame.embryo, frame.frame + 1, t_next, new_attrs,
            np.zeros((len(new_attrs.keys), 3), dtype=np.float64),
        )
        return centered_anchor(self.anchor, next_state)[0]

    def _division_anchor_options(self, frame, divisions, anchor_k, anchor_k1, n_kept):
        mothers = [frame.attrs.keys.index(record.mother_key) for record in divisions]
        a_mother = anchor_k[mothers]
        a_first = anchor_k1[n_kept::2]
        a_second = anchor_k1[n_kept + 1::2]
        options = {"base_shift": 0.5 * ((a_first - a_mother) + (a_second - a_mother))}
        if self.division_base == "anchor_midpoint_sep_prior_v1":
            options["sep_prior"] = a_second - a_first
        return options

    def sample_divisions_from_state(
        self, state: FrameState, divisions: list[DivisionRecord], seed: int, *,
        mean: bool = False, disappear: Sequence[str] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score only the causal division placement, before centering or projection."""
        options = {}
        if self.division_base != "mother_pos":
            new_attrs, kept_idx = apply_lineage_step(state.attrs, divisions, list(disappear))
            anchor_k = centered_anchor(self.anchor, state)[0]
            anchor_k1 = self._next_anchor(state, new_attrs, state.t_min + DT_MIN)
            options = self._division_anchor_options(state, divisions, anchor_k, anchor_k1, len(kept_idx))
        original_mode = self.sampling_mode
        try:
            if mean:
                self.sampling_mode = "all_mean"
            return self._sample_m2_divisions(state, divisions, self.envelope_axes, self._make_rngs(seed).torch_rng, **options)
        finally:
            self.sampling_mode = original_mode

    def _sample_l2_divisions(
        self,
        test_inputs: B2TestInputs,
        frame: FrameState,
        divisions,
        rng: np.random.Generator,
        *,
        mean: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.l2 is not None
        key_to_idx = {key: i for i, key in enumerate(frame.attrs.keys)}
        letter_axis = {str(ev[1]): str(ev[4]) for ev in test_inputs.lineage_events}
        first: list[np.ndarray] = []
        second: list[np.ndarray] = []
        for record in divisions:
            mother = record.mother_key
            d1, d2 = record.daughter_keys
            lifespan = test_inputs.cell_lifespans[mother]
            params = self.l2._get_div_params(
                mother,
                str(lifespan["founder"]),
                int(lifespan["generation"]),
                letter_axis[mother],
            )
            mother_pos = frame.pos[key_to_idx[mother]]
            direction = np.asarray(params["mu"], dtype=np.float64).reshape(1, 3) if mean else sample_vmf_3d(params["mu"], params["kappa"], rng, size=1)
            dists = params["dists"]
            distance = float(np.mean(dists)) if mean else float(dists[int(rng.integers(0, len(dists)))])
            midpoint = mother_pos + params["mid_offset"]
            positive = midpoint + 0.5 * distance * direction
            negative = midpoint - 0.5 * distance * direction
            if _positive_daughter_is_d1(d1, d2, letter_axis[mother]):
                first.append(positive)
                second.append(negative)
            else:
                first.append(negative)
                second.append(positive)
        return np.asarray(first, dtype=np.float64).reshape((-1, 3)), np.asarray(second, dtype=np.float64).reshape((-1, 3))

    def _make_rngs(self, seed: int) -> _SampleRngs:
        torch_rng = torch.Generator().manual_seed(int(seed))
        np_rng = np.random.default_rng(int(seed))
        mig_rng = None
        if self.migration == "m2":
            mig_seed = int(np.random.SeedSequence([int(seed), 1]).generate_state(1)[0])
            mig_rng = torch.Generator().manual_seed(mig_seed)
        return _SampleRngs(torch_rng, np_rng, mig_rng)

    def _deterministic_displacement(
        self, frame: FrameState, moving_idx: np.ndarray, anchor: np.ndarray,
    ) -> np.ndarray | None:
        if self.repulsion_fit_result is None:
            return None
        params = self.repulsion_fit_result.params()
        displacement, _ = repulsion_displacement(frame.pos, frame.t_min, moving_idx, params)
        if self.kappa_fit_result is not None:
            displacement = displacement + reversion_displacement(
                frame.pos, anchor, frame.t_min, moving_idx, self.kappa_fit_result["kappa_table"],
                r0_at(params, frame.t_min),
            )
        return displacement

    def _step(
        self,
        frame: FrameState,
        divisions: list[DivisionRecord],
        disappear: list[str],
        rngs: _SampleRngs,
        test_inputs: B2TestInputs | None = None,
        trace: dict | None = None,
    ) -> FrameState:
        """Advance one frame, reading all lineage and positions from frame k."""
        anchor_k = None
        if self.migration_input == "anchor_deviation":
            if self.anchor is None:
                raise RuntimeError("anchor_deviation generator is not fitted")
            anchor_k, _ = centered_anchor(self.anchor, frame)
        features = None
        if divisions or len(frame.attrs.keys) > len(disappear):
            features = encode_frame(frame, self.group, self.envelope_axes, pos=frame.pos)
        anchored_division = bool(divisions) and self.division_base != "mother_pos"
        anchor_k1 = None
        division_options = {}
        if anchored_division:
            new_attrs, kept_idx = apply_lineage_step(frame.attrs, divisions, disappear)
            anchor_k1 = self._next_anchor(frame, new_attrs, (frame.frame + 1) * DT_MIN)
            division_options = self._division_anchor_options(frame, divisions, anchor_k, anchor_k1, len(kept_idx))
        if divisions:
            if self.division == "m2":
                first, second = self._sample_m2_divisions(
                    frame, divisions, self.envelope_axes, rngs.torch_rng, features=features, **division_options,
                )
            else:
                if test_inputs is None:
                    raise ValueError("test_inputs is required for l2 division")
                first, second = self._sample_l2_divisions(
                    test_inputs, frame, divisions, rngs.np_rng, mean=self.sampling_mode == "all_mean"
                )
        else:
            first = np.empty((0, 3), dtype=np.float64)
            second = np.empty((0, 3), dtype=np.float64)

        if not anchored_division:
            new_attrs, kept_idx = apply_lineage_step(frame.attrs, divisions, disappear)
        kept_pos = frame.pos[kept_idx]
        if trace is not None:
            trace.update(
                kept_idx=kept_idx.copy(), kept_new_idx=np.arange(len(kept_idx)),
                z=np.zeros_like(kept_pos), delta_a=np.zeros_like(kept_pos),
                dd_flow=np.zeros_like(kept_pos), dd_det=np.zeros_like(kept_pos),
                edge_miss=float("nan"), pi_stats=None,
            )
        if len(kept_idx):
            if self.migration == "l2_velocity":
                if test_inputs is None:
                    raise ValueError("test_inputs is required for l2_velocity migration")
                assert self.migration_plug is not None
                kept_keys = [frame.attrs.keys[int(i)] for i in kept_idx]
                dd = self.migration_plug.displacement(kept_keys, test_inputs.cell_lifespans)
                kept_pos = kept_pos + dd
                if trace is not None:
                    trace["dd_flow"] = dd.copy()
            else:
                assert self.migration_op is not None and rngs.mig_rng is not None and features is not None
                z_scale = 0.0 if self.sampling_mode in {"migration_mean", "all_mean"} else 1.0
                if self.migration_input == "anchor_deviation":
                    t_next = (frame.frame + 1) * DT_MIN
                    assert anchor_k is not None
                    if anchor_k1 is None:
                        anchor_k1 = self._next_anchor(frame, new_attrs, t_next)
                    anchor_delta = anchor_k1[:len(kept_idx)] - anchor_k[kept_idx]
                    deterministic = None
                    base_disp = None
                    options = {}
                    if self.edge_geometry != "static":
                        deterministic = self._deterministic_displacement(frame, kept_idx, anchor_k)
                        assert deterministic is not None
                        base_disp = deterministic.copy()
                        base_disp[kept_idx] = anchor_delta + deterministic[kept_idx]
                        options["base_disp"] = base_disp
                    if self.noise_prior != "none":
                        options["pos_full"] = frame.pos
                    if trace is not None:
                        options["return_z"] = True
                    dd = self.migration_op.sample(
                        features,
                        kept_idx,
                        rngs.mig_rng,
                        z_scale=z_scale,
                        anchor_cen=anchor_k,
                        **options,
                    )
                    if trace is not None:
                        dd, z = dd
                        trace.update(z=z.copy(), delta_a=anchor_delta.copy(), dd_flow=dd.copy())
                        if base_disp is not None:
                            proposal = features.x_rel + base_disp
                            proposal[kept_idx] += dd
                            proposed_edges = undirected_knn_pairs(proposal)
                            fixed_edges = set(map(tuple, _pairs_from_neighbors(features.nbr)))
                            if len(proposed_edges):
                                missed = sum(tuple(pair) not in fixed_edges for pair in proposed_edges)
                                trace["edge_miss"] = missed / len(proposed_edges)
                    if deterministic is None and self.repulsion_fit_result is not None:
                        deterministic = self._deterministic_displacement(frame, kept_idx, anchor_k)
                    if deterministic is not None:
                        dd = dd + deterministic[kept_idx]
                        if trace is not None:
                            trace["dd_det"] = deterministic[kept_idx].copy()
                    kept_pos = kept_pos + anchor_delta + dd
                else:
                    dd = self.migration_op.sample(
                        features, kept_idx, rngs.mig_rng, z_scale=z_scale,
                        **({"return_z": True} if trace is not None else {}),
                    )
                    if trace is not None:
                        dd, z = dd
                        trace.update(z=z.copy(), dd_flow=dd.copy())
                    kept_pos = kept_pos + dd
        daughter_pos = (
            np.stack([first, second], axis=1).reshape((-1, 3))
            if divisions
            else np.empty((0, 3), dtype=np.float64)
        )
        raw_pos = np.concatenate([kept_pos, daughter_pos], axis=0)
        pos = raw_pos - raw_pos.mean(axis=0, keepdims=True)
        t_next = (frame.frame + 1) * DT_MIN
        if trace is not None:
            trace["pos_pre_pi"] = pos.copy()
        if self.pi_params is not None:
            from embryo4d.models.exclusion import apply_exclusion, birth_sister_pairs_sampled

            skip = birth_sister_pairs_sampled(len(kept_idx), len(divisions))
            pos, stats = apply_exclusion(pos, t_next, self.pi_params, skip)
            if trace is not None:
                trace["pi_stats"] = stats
        if trace is not None:
            trace["pos_post_pi"] = pos.copy()
        return FrameState(frame.embryo, frame.frame + 1, t_next, new_attrs, pos)

    def rollout_from(
        self, start_state: FrameState, test_inputs: B2TestInputs, n_steps: int, seed: int,
        sampling_mode: str | None = None, *, traces: list[dict] | None = None,
    ) -> list[FrameState]:
        """Start a new rollout at a true frame, using grid indices for generated frames."""
        grid0 = int(round(start_state.t_min / DT_MIN))
        start_time = grid0 * DT_MIN
        if abs(start_state.t_min - start_time) > 1e-6:
            raise ValueError("rollout_from start time must lie on the DT_MIN grid")
        if n_steps < 0:
            raise ValueError("rollout_from requires nonnegative n_steps")
        frame = FrameState(
            start_state.embryo, grid0, start_time, start_state.attrs,
            start_state.pos - start_state.pos.mean(axis=0),
        )
        trajectory = [frame]
        rngs = self._make_rngs(seed)
        cursor = B2EventCursor(test_inputs)
        cursor.pop_until(start_time)
        original_mode = self.sampling_mode
        try:
            if sampling_mode is not None:
                self.sampling_mode = sampling_mode
            for grid in range(grid0, grid0 + n_steps):
                divisions, disappear = cursor.pop_until((grid + 1) * DT_MIN)
                if traces is None:
                    frame = self._step(frame, divisions, disappear, rngs, test_inputs)
                else:
                    trace = {}
                    frame = self._step(frame, divisions, disappear, rngs, test_inputs, trace=trace)
                    traces.append(trace)
                trajectory.append(frame)
        finally:
            self.sampling_mode = original_mode
        return trajectory

    def rollout_trajectory(self, test_inputs: B2TestInputs, seed: int) -> list[FrameState]:
        if self.group not in GROUPS:
            raise ValueError(f"unknown group: {self.group!r}")
        if GROUPS[self.group].mode == "B1":
            raise TypeError("B1-mode groups use start_b1(...).on_event(...)")
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("M2Generator requires B2TestInputs")
        if self.migration == "l2_velocity":
            if self.l2 is None or self.migration_plug is None:
                raise RuntimeError("fit must be called before rollout_trajectory")
        elif self.migration_op is None:
            raise RuntimeError("fit must be called before rollout_trajectory")
        if self.division == "m2" and self.division_op is None:
            raise RuntimeError("m2 division operator is not fitted")
        _, max_grid = self._check_grid(test_inputs)
        rngs = self._make_rngs(seed)
        attrs, pos = t0_attrs_b2(test_inputs)
        pos = pos - pos.mean(axis=0, keepdims=True)
        frame = FrameState(test_inputs.embryo, 0, 0.0, attrs, pos)
        trajectory = [frame]
        cursor = B2EventCursor(test_inputs)
        for grid in range(max_grid):
            t_next = (grid + 1) * DT_MIN
            divisions, disappear = cursor.pop_until(t_next)
            frame = self._step(frame, divisions, disappear, rngs, test_inputs)
            trajectory.append(frame)
        return trajectory

    def sample(self, test_inputs: B2TestInputs, M: int, seeds: list[int]) -> pd.DataFrame:
        sample_start = time.perf_counter()
        if self.group not in GROUPS:
            raise ValueError(f"unknown group: {self.group!r}")
        if GROUPS[self.group].mode == "B1":
            raise TypeError("B1-mode groups use start_b1(...).on_event(...)")
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")
        queries_by_grid, _ = self._check_grid(test_inputs)
        rows: list[tuple[int, str, float, float, float, float]] = []
        for sample_id, seed in enumerate(seeds):
            for grid, frame in enumerate(self.rollout_trajectory(test_inputs, int(seed))):
                if grid in queries_by_grid:
                    self._append_queries(rows, sample_id, queries_by_grid[grid], frame.attrs.keys, frame.pos)
        output = pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
        self.last_sample_seconds[(self.group, self.division)] = (
            self.last_sample_seconds.get((self.group, self.division), 0.0)
            + time.perf_counter() - sample_start
        )
        return output

    def start_b1(
        self,
        t0_state: dict[str, np.ndarray],
        t0_generations: dict[str, int],
        M: int,
        seeds: list[int],
    ) -> _M2B1Handler:
        if self.group not in GROUPS:
            raise ValueError(f"unknown group: {self.group!r}")
        if GROUPS[self.group].mode != "B1":
            raise TypeError("start_b1 is only available for B1-mode groups")
        if (
            self.division_op is None
            or self.migration_op is None
            or (hasattr(self.division_op, "net") and self.division_op.net is None)
            or (hasattr(self.migration_op, "net") and self.migration_op.net is None)
        ):
            raise RuntimeError("fit must be called before start_b1")
        return _M2B1Handler(self, t0_state, t0_generations, M, seeds)

