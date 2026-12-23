"""M2 conditional-flow-matching migration operator."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, Mapping

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from embryo4d.baselines.base import TrainTables
from embryo4d.models.anchor import CVDataStop, DeviationSet
from embryo4d.models.features import (
    GROUPS,
    POS_SCALE_UM,
    DivisionRecord,
    FrameFeatures,
    FrameState,
    TrainingSet,
    apply_lineage_step,
    encode_frame,
    torch_frame_features,
)
from embryo4d.models.networks import HIDDEN_DIM, Backbone, TorchFeatures, collate_frames

if TYPE_CHECKING:
    from embryo4d.models.exclusion import ExclusionParams


MIGRATION_BATCH_SIZE = 4096
C_MIGRATION_BATCH_FRAMES = 8
EULER_STEPS = 8
MIGRATION_TARGETS = frozenset({"clean", "noisy_current"})
TIME_WINDOW_WEIGHTING = "time_window_equal_v1"


def _validate_target_mode(target_mode: str) -> str:
    if target_mode not in MIGRATION_TARGETS:
        raise ValueError(f"target_mode must be one of {sorted(MIGRATION_TARGETS)!r}, got {target_mode!r}")
    return target_mode


class MigrationNet(nn.Module):
    def __init__(
        self, group: str, hidden: int = HIDDEN_DIM, deviation_input: bool = False, edge_deviation: bool = False,
    ) -> None:
        super().__init__()
        if group not in GROUPS:
            raise KeyError(group)
        self.group = group
        self.deviation_input = bool(deviation_input)
        if edge_deviation and (not self.deviation_input or not GROUPS[group].graph):
            raise ValueError("edge_deviation requires deviation_input and a graph group")
        self.extra_dim = (5 if GROUPS[group].graph else 4) + (3 if self.deviation_input else 0)
        self.backbone = Backbone(group, out_dim=3, hidden=hidden, extra_dim=self.extra_dim, edge_deviation=edge_deviation)

    def forward(
        self, tf: TorchFeatures, extra: torch.Tensor, edge_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.backbone(tf, extra) if edge_pos is None else self.backbone(tf, extra, edge_pos=edge_pos)


def _sigma_tensor(sigma_z: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    sigma = torch.as_tensor(np.asarray(sigma_z, dtype=np.float32), dtype=torch.float32, device=device)
    return sigma.clamp(min=1e-12)


def _torch_features_from_numpy(feat: FrameFeatures) -> TorchFeatures:
    def optional_int(value: np.ndarray | None) -> torch.Tensor | None:
        return None if value is None else torch.as_tensor(value, dtype=torch.int64)

    return TorchFeatures(
        x_rel=torch.as_tensor(feat.x_rel, dtype=torch.float32),
        scalars=torch.as_tensor(feat.scalars, dtype=torch.float32),
        b1_ancestor=optional_int(feat.b1_ancestor),
        b2_root=optional_int(feat.b2_root),
        b2_letters=optional_int(feat.b2_letters),
        b2_special=optional_int(feat.b2_special),
        nbr=optional_int(feat.nbr),
    )


def _migration_rows_by_frame(train: TrainingSet) -> dict[int, dict[int, int]]:
    result: dict[int, dict[int, int]] = {}
    for row, (frame, cell) in enumerate(zip(train.migration.frame_idx, train.migration.cell_idx, strict=True)):
        result.setdefault(int(frame), {})[int(cell)] = int(row)
    return result


def _moving_cells_by_frame(train: TrainingSet) -> dict[int, np.ndarray]:
    rows = _migration_rows_by_frame(train)
    return {frame: np.asarray(sorted(cells), dtype=np.int64) for frame, cells in rows.items()}


def _make_extra(
    tau: torch.Tensor,
    z: torch.Tensor,
    delta: torch.Tensor,
    sigma_z: np.ndarray,
    is_moving: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sigma = _sigma_tensor(sigma_z, z.device)
    y_tau = (1.0 - tau[:, None]) * z + tau[:, None] * delta
    y_scaled = y_tau / sigma[None, :]
    if is_moving is None:
        return torch.cat([y_scaled, tau[:, None]], dim=1), y_tau
    extra = torch.cat([y_scaled, tau[:, None], is_moving[:, None].to(torch.float32)], dim=1)
    return extra, y_tau


_MigrationBatch = tuple[TorchFeatures, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def proposal_edge_positions(
    x_rel: torch.Tensor, moving_idx: np.ndarray, base_disp: torch.Tensor, y: torch.Tensor,
) -> torch.Tensor:
    """Displace moving rows by the deterministic base and the current flow bridge."""
    y_full = torch.zeros_like(base_disp)
    y_full[moving_idx] = y.to(dtype=base_disp.dtype)
    return x_rel + (base_disp + y_full).to(dtype=x_rel.dtype)


def make_migration_batch(
    train: TrainingSet,
    batch: np.ndarray,
    group: str,
    sigma_aug_um: float,
    rng: np.random.Generator,
    *,
    target_mode: str = "clean",
    deviation: DeviationSet | None = None,
    return_row_frame: bool = False,
    exclusion: ExclusionParams | None = None,
    sisters_by_frame: Mapping[int, np.ndarray] | None = None,
    noise_lambda: float = 0.0,
    dynamic_edges: bool = False,
    return_edge_pos: bool = False,
) -> _MigrationBatch | tuple[*_MigrationBatch, torch.Tensor] | tuple[*_MigrationBatch, torch.Tensor, torch.Tensor]:
    """Construct one deterministic migration batch.

    A/B batches contain migration sample indices; C batches contain frame indices.
    Graph batches can also return each supervised row's sorted batch frame index.
    """
    target_mode = _validate_target_mode(target_mode)
    if deviation is not None and target_mode != "clean":
        raise ValueError("deviation input requires target_mode='clean'")
    if train.mode != GROUPS[group].mode:
        raise ValueError(f"group {group} requires mode {GROUPS[group].mode}, got {train.mode}")
    if return_row_frame and not GROUPS[group].graph:
        raise ValueError("return_row_frame requires a graph group")
    if exclusion is not None and not GROUPS[group].graph:
        raise ValueError("exclusion requires a graph group")
    if noise_lambda != 0.0 and not GROUPS[group].graph:
        raise ValueError("bond noise requires a graph group")
    if dynamic_edges and (not GROUPS[group].graph or deviation is None
                          or deviation.delta_a is None or deviation.det_disp is None):
        raise ValueError("dynamic edges require a graph group and deviation delta_a and det_disp")
    if return_edge_pos and not dynamic_edges:
        raise ValueError("return_edge_pos requires dynamic edges")
    batch = np.asarray(batch, dtype=np.int64)
    sigma_z = train.sigma_z if deviation is None else deviation.sigma_z
    if GROUPS[group].graph:
        frames = np.sort(batch)
        moving_by_frame = _moving_cells_by_frame(train)
        rows_by_frame = _migration_rows_by_frame(train)
        feats: list[FrameFeatures] = []
        extras: list[torch.Tensor] = []
        edge_positions: list[torch.Tensor] = []
        moving_rows: list[int] = []
        row_frame: list[int] = []
        deltas: list[np.ndarray] = []
        taus: list[float] = []
        zs: list[np.ndarray] = []
        noise_rows: list[np.ndarray] = []
        offset = 0
        for batch_frame, frame_idx in enumerate(frames):
            state = train.frames[int(frame_idx)]
            if sigma_aug_um > 0.0:
                noise = rng.normal(0.0, sigma_aug_um, size=state.pos.shape)
                pos = state.pos + noise
            else:
                noise = np.zeros_like(state.pos)
                pos = state.pos
            if exclusion is not None:
                from embryo4d.models.exclusion import apply_exclusion

                pos = pos - pos.mean(axis=0)
                skip = None if sisters_by_frame is None else sisters_by_frame.get(int(frame_idx))
                pos, _ = apply_exclusion(pos, state.t_min, exclusion, skip)
            feat = encode_frame(state, group, train.envelope_axes, pos=pos)
            feats.append(feat)
            cells = moving_by_frame.get(int(frame_idx), np.empty(0, dtype=np.int64))
            if len(cells) == 0:
                raise ValueError(f"C group batch contains frame without migration samples: {frame_idx}")
            tau_f = float(rng.uniform(0.0, 1.0))
            if noise_lambda == 0.0:
                z_f = rng.normal(0.0, 1.0, size=(len(cells), 3)) * sigma_z[None, :]
            else:
                from embryo4d.models.noise_prior import bond_noise

                eps = rng.normal(0.0, 1.0, size=(len(cells), 3))
                z_f = bond_noise(pos, cells, sigma_z, noise_lambda, eps)
            delta_f = np.stack([
                (train.migration.delta if deviation is None else deviation.delta_d)[rows_by_frame[int(frame_idx)][int(cell)]]
                for cell in cells
            ])
            if target_mode == "noisy_current":
                delta_f = delta_f - noise[cells]
            tau_f_t = torch.full((len(state.attrs.keys),), tau_f, dtype=torch.float32)
            z_full = torch.zeros((len(state.attrs.keys), 3), dtype=torch.float32)
            delta_full = torch.zeros((len(state.attrs.keys), 3), dtype=torch.float32)
            is_moving = torch.zeros(len(state.attrs.keys), dtype=torch.bool)
            z_full[cells] = torch.as_tensor(z_f, dtype=torch.float32)
            delta_full[cells] = torch.as_tensor(delta_f, dtype=torch.float32)
            is_moving[cells] = True
            extra_f, y_tau_full = _make_extra(tau_f_t, z_full, delta_full, sigma_z, is_moving)
            if dynamic_edges:
                rows_f = [rows_by_frame[int(frame_idx)][int(cell)] for cell in cells]
                assert deviation.delta_a is not None and deviation.det_disp is not None
                base = torch.zeros((len(feat.x_rel), 3), dtype=torch.float64)
                base[cells] = torch.as_tensor(deviation.delta_a[rows_f] + deviation.det_disp[rows_f])
                x_copy = torch.from_numpy(feat.x_rel.copy())
                proposal = proposal_edge_positions(x_copy, cells, base, y_tau_full[cells])
                edge_positions.append(proposal.to(dtype=torch.float32))
            if deviation is not None:
                d = (feat.x_rel - deviation.anchor_cen[int(frame_idx)]) / POS_SCALE_UM
                extra_f = torch.cat([extra_f, torch.as_tensor(d, dtype=torch.float32)], dim=1)
            extras.append(extra_f)
            if deviation is None:
                supervised_cells = cells
            else:
                supervised = deviation.supervised[
                    [rows_by_frame[int(frame_idx)][int(cell)] for cell in cells]
                ]
                supervised_cells = cells[supervised]
            moving_rows.extend((offset + supervised_cells).tolist())
            if return_row_frame:
                row_frame.extend([batch_frame] * len(supervised_cells))
            deltas.append(delta_f)
            taus.extend([tau_f] * len(cells))
            zs.append(z_f)
            noise_rows.append(noise[cells])
            offset += len(state.attrs.keys)
        tf = collate_frames(feats)
        extra = torch.cat(extras, dim=0)
        selected = np.concatenate(
            [deviation.supervised[
                [rows_by_frame[int(frame_idx)][int(cell)] for cell in moving_by_frame.get(int(frame_idx), np.empty(0, dtype=np.int64))]
            ] for frame_idx in frames]
        ) if deviation is not None else None
        all_delta = torch.as_tensor(np.concatenate(deltas, axis=0), dtype=torch.float32)
        all_tau = torch.as_tensor(taus, dtype=torch.float32)
        all_z = torch.as_tensor(np.concatenate(zs, axis=0), dtype=torch.float32)
        if selected is not None:
            all_delta = all_delta[selected]
            all_tau = all_tau[selected]
            all_z = all_z[selected]
        result = (tf, extra, torch.as_tensor(moving_rows, dtype=torch.int64), all_delta, all_tau, all_z)
        if return_row_frame:
            result = (*result, torch.as_tensor(row_frame, dtype=torch.int64))
        if return_edge_pos:
            result = (*result, torch.cat(edge_positions, dim=0))
        return result

    ordered = np.lexsort((batch, train.migration.frame_idx[batch]))
    sample_idx = batch[ordered]
    frame_idx = train.migration.frame_idx[sample_idx]
    frames = np.unique(frame_idx)
    feats: list[FrameFeatures] = []
    rows: list[np.ndarray] = []
    noise_rows: list[np.ndarray] = []
    for frame in frames:
        state = train.frames[int(frame)]
        if sigma_aug_um > 0.0:
            noise = rng.normal(0.0, sigma_aug_um, size=state.pos.shape)
            pos = state.pos + noise
        else:
            noise = np.zeros_like(state.pos)
            pos = state.pos
        feats.append(encode_frame(state, group, train.envelope_axes, pos=pos))
        cells = train.migration.cell_idx[sample_idx[frame_idx == frame]]
        rows.append(cells)
        noise_rows.append(noise[cells])
    tf = collate_frames(feats, rows=rows)
    tau = torch.as_tensor(rng.uniform(0.0, 1.0, len(sample_idx)), dtype=torch.float32)
    z = torch.as_tensor(rng.normal(0.0, 1.0, size=(len(sample_idx), 3)), dtype=torch.float32) * _sigma_tensor(sigma_z)
    delta_np = (train.migration.delta if deviation is None else deviation.delta_d)[sample_idx]
    if target_mode == "noisy_current":
        delta_np = delta_np - np.concatenate(noise_rows, axis=0)
    delta = torch.as_tensor(delta_np, dtype=torch.float32)
    extra, _ = _make_extra(tau, z, delta, sigma_z)
    if deviation is not None:
        d = np.concatenate([
            (feat.x_rel - deviation.anchor_cen[int(frame_idx)])[cells] / POS_SCALE_UM
            for feat, frame_idx, cells in zip(feats, frames, rows, strict=True)
        ], axis=0)
        extra = torch.cat([extra, torch.as_tensor(d, dtype=torch.float32)], dim=1)
        keep = deviation.supervised[sample_idx]
        return tf, extra, torch.arange(len(sample_idx), dtype=torch.int64)[keep], delta[keep], tau[keep], z[keep]
    return tf, extra, torch.arange(len(sample_idx), dtype=torch.int64), delta, tau, z


def division_daughter_keys(tables: TrainTables) -> dict[tuple[str, int, str], tuple[str, str]]:
    required = {"embryo", "mother", "daughter_1", "daughter_2", "mother_end_frame", "t_div_min"}
    missing = required - set(tables.events.columns)
    if missing:
        raise ValueError(f"events table is missing columns: {sorted(missing)}")
    result: dict[tuple[str, int, str], tuple[str, str]] = {}
    for row in tables.events.itertuples(index=False):
        if not np.isfinite(float(row.t_div_min)) or float(row.t_div_min) <= 0.0:
            continue
        key = (str(row.embryo), int(row.mother_end_frame), str(row.mother))
        daughters = (str(row.daughter_1), str(row.daughter_2))
        if key in result and result[key] != daughters:
            raise ValueError(f"duplicate division event for {key}")
        result[key] = daughters
    return result


def _division_records_by_frame(tables: TrainTables) -> dict[tuple[str, int], list[DivisionRecord]]:
    result: dict[tuple[str, int], list[DivisionRecord]] = {}
    for row in tables.events.itertuples(index=False):
        if not np.isfinite(float(row.t_div_min)) or float(row.t_div_min) <= 0.0:
            continue
        record = DivisionRecord(
            float(row.t_div_min),
            str(row.mother),
            (str(row.daughter_1), str(row.daughter_2)),
        )
        result.setdefault((str(row.embryo), int(row.mother_end_frame)), []).append(record)
    for records in result.values():
        records.sort(key=lambda record: (record.t_min, record.mother_key, record.daughter_keys))
    return result


def _assert_is_moving_consistent(train: TrainingSet, tables: TrainTables | None = None) -> None:
    division_mothers: dict[tuple[str, int], set[str]] = {}
    if tables is not None:
        for key in division_daughter_keys(tables):
            division_mothers.setdefault((key[0], key[1]), set()).add(key[2])
    else:
        for frame_idx, mother_idx in zip(train.division.frame_idx, train.division.mother_idx, strict=True):
            state = train.frames[int(frame_idx)]
            division_mothers.setdefault((state.embryo, state.frame), set()).add(state.attrs.keys[int(mother_idx)])
    observed = _moving_cells_by_frame(train)
    for frame_idx, state in enumerate(train.frames):
        next_state = next(
            (candidate for candidate in train.frames if candidate.embryo == state.embryo and candidate.frame == state.frame + 1),
            None,
        )
        if next_state is None:
            continue
        next_keys = set(next_state.attrs.keys)
        mothers = division_mothers.get((state.embryo, state.frame), set())
        expected = {i for i, key in enumerate(state.attrs.keys) if key in next_keys and key not in mothers}
        actual = set(observed.get(frame_idx, np.empty(0, dtype=np.int64)).tolist())
        if actual != expected:
            missing = sorted(state.attrs.keys[i] for i in expected - actual)
            unexpected = sorted(state.attrs.keys[i] for i in actual - expected)
            raise ValueError(
                f"{state.embryo} frame {state.frame}: is_moving mismatch; "
                f"missing={missing}, unexpected={unexpected}"
            )


def time_window_weights(train: TrainingSet, deviation: DeviationSet | None = None) -> tuple[np.ndarray, dict]:
    """Give each of four time windows the same aggregate supervised-frame weight."""
    rows = train.migration.frame_idx
    frame_ids = np.unique(rows if deviation is None else rows[deviation.supervised])
    starts = (0.0, 20.0, 40.0, 100.0)
    bins = np.searchsorted(starts[1:], [train.frames[int(i)].t_min for i in frame_ids], side="right")
    counts = np.bincount(bins, minlength=len(starts))
    if np.any(counts == 0):
        labels = ("[0, 20)", "[20, 40)", "[40, 100)", "[100, inf)")
        empty = [label for label, count in zip(labels, counts, strict=True) if count == 0]
        raise CVDataStop(f"time windows without supervised migration frames: {', '.join(empty)}")
    window_weight = (len(frame_ids) / len(starts)) / counts
    weights = np.zeros(len(train.frames), dtype=np.float32)
    weights[frame_ids] = window_weight[bins]
    return weights, {"window_starts_min": list(starts), "n_frames": counts.tolist(), "weights": window_weight.tolist()}


def _migration_loss(
    velocity: torch.Tensor,
    delta: torch.Tensor,
    z: torch.Tensor,
    row_frame: torch.Tensor | None,
    weighting: str,
    *,
    frame_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    sq = (velocity - (delta - z)) ** 2
    if weighting == "row":
        return sq.mean()
    if weighting in {"frame", TIME_WINDOW_WEIGHTING}:
        if row_frame is None or len(row_frame) == 0:
            raise CVDataStop("frame-weighted migration batch has no supervised rows")
        per_row = sq.mean(dim=1)
        frames = torch.unique(row_frame)
        per_frame = torch.stack([per_row[row_frame == frame].mean() for frame in frames])
        if weighting == TIME_WINDOW_WEIGHTING:
            if frame_weight is None or frame_weight.shape != per_frame.shape:
                raise ValueError("time-window weights must align with supervised batch frames")
            return (per_frame * frame_weight).mean()
        return per_frame.mean()
    raise ValueError(f"unsupported loss_weighting: {weighting!r}")


class MigrationOperator:
    def __init__(
        self, group: str, hidden: int = HIDDEN_DIM, deviation_input: bool = False, edge_deviation: bool = False,
    ) -> None:
        if group not in GROUPS:
            raise KeyError(group)
        self.group = group
        self.hidden = int(hidden)
        self.deviation_input = bool(deviation_input)
        self.edge_deviation = bool(edge_deviation)
        if self.edge_deviation and (not self.deviation_input or not GROUPS[group].graph):
            raise ValueError("edge_deviation requires deviation_input and a graph group")
        self.net: MigrationNet | None = None
        self.sigma_z = np.zeros(3, dtype=np.float64)
        self.epoch_seconds: list[float] = []
        self.exclusion: ExclusionParams | None = None
        self.sisters_by_frame: Mapping[int, np.ndarray] | None = None
        self.noise_lambda = 0.0
        self.dynamic_edges = False
        self.frame_weight: np.ndarray | None = None
        self.loss_weighting_table: dict | None = None

    def fit(
        self,
        train: TrainingSet,
        sigma_aug_um: float,
        epochs: int,
        seed: int,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        weight_decay: float = 1e-4,
        on_epoch_end: Callable[[int, MigrationNet], None] | None = None,
        validation_tables: TrainTables | None = None,
        target_mode: str = "clean",
        deviation: DeviationSet | None = None,
        loss_weighting: str = "row",
    ) -> list[float]:
        target_mode = _validate_target_mode(target_mode)
        if loss_weighting not in {"row", "frame", TIME_WINDOW_WEIGHTING}:
            raise ValueError(f"unsupported loss_weighting: {loss_weighting!r}")
        if loss_weighting == "frame" and not GROUPS[self.group].graph:
            raise ValueError("loss_weighting='frame' requires a graph group")
        if loss_weighting == TIME_WINDOW_WEIGHTING and not GROUPS[self.group].graph:
            raise ValueError(f"loss_weighting={TIME_WINDOW_WEIGHTING!r} requires a graph group")
        if train.mode != GROUPS[self.group].mode:
            raise ValueError(f"group {self.group} requires mode {GROUPS[self.group].mode}, got {train.mode}")
        if len(train.migration.delta) == 0:
            raise CVDataStop("migration training set is empty")
        if self.deviation_input and deviation is None:
            raise ValueError("deviation input requires a DeviationSet")
        if not self.deviation_input and deviation is not None:
            raise ValueError("position input does not accept a DeviationSet")
        _assert_is_moving_consistent(train, validation_tables)
        self.frame_weight, self.loss_weighting_table = (
            time_window_weights(train, deviation) if loss_weighting == TIME_WINDOW_WEIGHTING else (None, None)
        )
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.sigma_z = np.asarray(train.sigma_z if deviation is None else deviation.sigma_z, dtype=np.float64).copy()
        self.net = MigrationNet(
            self.group, hidden=self.hidden, deviation_input=self.deviation_input, edge_deviation=self.edge_deviation,
        )
        optimizer = AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        if GROUPS[self.group].graph:
            batch_count = len(np.unique(train.migration.frame_idx))
            batch_size = C_MIGRATION_BATCH_FRAMES
        else:
            batch_count = len(train.migration.frame_idx)
            batch_size = MIGRATION_BATCH_SIZE
        steps_per_epoch = int(np.ceil(batch_count / batch_size))
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=lr_min)
        losses: list[float] = []
        self.epoch_seconds = []
        self.net.train()
        frame_candidates = np.unique(train.migration.frame_idx)
        batch_options = {}
        if self.exclusion is not None:
            batch_options.update(exclusion=self.exclusion, sisters_by_frame=self.sisters_by_frame)
        if self.noise_lambda != 0.0:
            batch_options["noise_lambda"] = self.noise_lambda
        if self.dynamic_edges:
            batch_options.update(dynamic_edges=True, return_edge_pos=True)
        for epoch in range(int(epochs)):
            epoch_start = time.perf_counter()
            perm = rng.permutation(frame_candidates if GROUPS[self.group].graph else len(train.migration.frame_idx))
            batches = [perm[i:i + batch_size] for i in range(0, len(perm), batch_size)]
            total = 0.0
            count = 0
            for batch in batches:
                if loss_weighting != "row":
                    packed = make_migration_batch(
                        train, batch, self.group, sigma_aug_um, rng, target_mode=target_mode,
                        deviation=deviation, return_row_frame=True, **batch_options,
                    )
                    row_frame = packed[6]
                else:
                    packed = make_migration_batch(
                        train, batch, self.group, sigma_aug_um, rng, target_mode=target_mode,
                        deviation=deviation, **batch_options,
                    )
                    row_frame = None
                tf, extra, moving_rows, delta, tau, z = packed[:6]
                del tau
                network_output = self.net(tf, extra, edge_pos=packed[-1]) if self.dynamic_edges else self.net(tf, extra)
                raw = network_output[moving_rows]
                velocity = raw * _sigma_tensor(self.sigma_z)
                if self.frame_weight is None:
                    loss = _migration_loss(velocity, delta, z, row_frame, loss_weighting)
                else:
                    weights = torch.as_tensor(self.frame_weight[np.sort(batch)], dtype=torch.float32)
                    w_batch = weights[torch.unique(row_frame)]
                    loss = _migration_loss(velocity, delta, z, row_frame, loss_weighting, frame_weight=w_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                n = len(moving_rows)
                total += float(loss.detach()) * n
                count += n
            losses.append(total / count)
            self.epoch_seconds.append(time.perf_counter() - epoch_start)
            if on_epoch_end is not None:
                self.net.eval()
                try:
                    on_epoch_end(epoch + 1, self.net)
                finally:
                    self.net.train()
        return losses

    def _extra_for_state(
        self,
        y: torch.Tensor,
        tau: float,
        moving_idx: np.ndarray,
        n_cells: int,
        device: torch.device,
        anchor_cen: np.ndarray | torch.Tensor | None = None,
        x_rel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        moving_idx = np.asarray(moving_idx, dtype=np.int64)
        y_full = torch.zeros((n_cells, 3), dtype=torch.float64, device=device)
        y_full[moving_idx] = y
        tau_full = torch.full((n_cells,), float(tau), dtype=torch.float32, device=device)
        sigma = _sigma_tensor(self.sigma_z, device)
        extra = torch.cat([(y_full.to(torch.float32) / sigma[None, :]), tau_full[:, None]], dim=1)
        if GROUPS[self.group].graph:
            moving = torch.zeros(n_cells, dtype=torch.float32, device=device)
            moving[moving_idx] = 1.0
            extra = torch.cat([extra, moving[:, None]], dim=1)
        if self.deviation_input:
            if anchor_cen is None:
                raise ValueError("anchor_cen is required for deviation input")
            anchor = torch.as_tensor(anchor_cen, dtype=torch.float32, device=device)
            if tuple(anchor.shape) != (n_cells, 3):
                raise ValueError(f"anchor_cen must have shape ({n_cells}, 3)")
            if x_rel is None or tuple(x_rel.shape) != (n_cells, 3):
                raise ValueError("x_rel is required for deviation input")
            extra = torch.cat([extra, (x_rel - anchor) / POS_SCALE_UM], dim=1)
        return extra

    def _sample_torch(
        self,
        tf: TorchFeatures,
        moving_idx: np.ndarray,
        generator: torch.Generator,
        *,
        z_scale: float = 1.0,
        differentiable: bool = False,
        anchor_cen: np.ndarray | torch.Tensor | None = None,
        pos_full: np.ndarray | None = None,
        base_disp: np.ndarray | None = None,
        return_z: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.net is None:
            raise RuntimeError("fit must be called before sample")
        moving_idx = np.asarray(moving_idx, dtype=np.int64)
        n_cells = int(tf.x_rel.shape[0])
        if self.noise_lambda != 0.0 and (pos_full is None or pos_full.shape != (n_cells, 3)):
            raise ValueError(f"pos_full must have shape ({n_cells}, 3) for bond noise")
        eps = torch.randn((len(moving_idx), 3), generator=generator, dtype=torch.float64)
        if self.noise_lambda == 0.0:
            z = eps * torch.as_tensor(self.sigma_z, dtype=torch.float64)
        else:
            from embryo4d.models.noise_prior import bond_noise

            z = torch.as_tensor(
                bond_noise(pos_full, moving_idx, self.sigma_z, self.noise_lambda, eps.numpy()), dtype=torch.float64,
            )
        y = float(z_scale) * z
        if return_z:
            input_z = y
        base = None
        if base_disp is not None:
            if not GROUPS[self.group].graph or base_disp.shape != (n_cells, 3):
                raise ValueError("base_disp must align with all nodes of a graph group")
            base = torch.as_tensor(base_disp, dtype=torch.float64, device=tf.x_rel.device)
        for i in range(EULER_STEPS):
            tau = i / EULER_STEPS
            extra = self._extra_for_state(
                y, tau, moving_idx, n_cells, tf.x_rel.device,
                anchor_cen=anchor_cen, x_rel=tf.x_rel,
            )
            if base is None:
                raw = self.net(tf, extra)
            else:
                edge_pos = proposal_edge_positions(tf.x_rel, moving_idx, base, y)
                raw = self.net(tf, extra, edge_pos=edge_pos)
            velocity = raw[moving_idx] * _sigma_tensor(self.sigma_z, raw.device).to(raw.dtype)
            y = y + velocity.to(torch.float64) / EULER_STEPS
        return (y, input_z) if return_z else y

    def sample(
        self,
        feats: FrameFeatures,
        moving_idx: np.ndarray,
        generator: torch.Generator,
        *,
        z_scale: float = 1.0,
        anchor_cen: np.ndarray | None = None,
        pos_full: np.ndarray | None = None,
        base_disp: np.ndarray | None = None,
        return_z: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        if self.net is None:
            raise RuntimeError("fit must be called before sample")
        moving_idx = np.asarray(moving_idx, dtype=np.int64)
        if self.deviation_input:
            if anchor_cen is None:
                raise ValueError("anchor_cen is required for deviation input")
            anchor_cen = np.asarray(anchor_cen, dtype=np.float64)
            if anchor_cen.shape != (len(feats.x_rel), 3):
                raise ValueError(f"anchor_cen must have shape ({len(feats.x_rel)}, 3)")
        elif anchor_cen is not None:
            raise ValueError("anchor_cen is only valid for deviation input")
        if GROUPS[self.group].graph:
            tf = _torch_features_from_numpy(feats)
            sample_anchor = anchor_cen
        else:
            tf = _torch_features_from_numpy(
                FrameFeatures(
                    feats.x_rel[moving_idx],
                    feats.scalars[moving_idx],
                    None if feats.b1_ancestor is None else feats.b1_ancestor[moving_idx],
                    None if feats.b2_root is None else feats.b2_root[moving_idx],
                    None if feats.b2_letters is None else feats.b2_letters[moving_idx],
                    None if feats.b2_special is None else feats.b2_special[moving_idx],
                    None,
                )
            )
            sample_anchor = None if anchor_cen is None else anchor_cen[moving_idx]
        self.net.eval()
        options = {}
        if self.noise_lambda != 0.0:
            options["pos_full"] = pos_full
        if base_disp is not None:
            options["base_disp"] = base_disp
        if return_z:
            options["return_z"] = True
        with torch.no_grad():
            y = self._sample_torch(
                tf,
                np.arange(len(moving_idx), dtype=np.int64) if not GROUPS[self.group].graph else moving_idx,
                generator,
                z_scale=z_scale,
                anchor_cen=sample_anchor,
                **options,
            )
        if return_z:
            flow, z = y
            return flow.detach().cpu().numpy(), z.detach().cpu().numpy()
        return y.detach().cpu().numpy()

    @staticmethod
    def _legal_starts(train: TrainingSet, tables: TrainTables) -> tuple[list[tuple[str, int]], int]:
        frame_map = {(state.embryo, state.frame): state for state in train.frames}
        events = _division_records_by_frame(tables)
        legal: list[tuple[str, int]] = []
        candidates = [(state.embryo, state.frame) for state in train.frames]
        for embryo, frame in candidates:
            states = [frame_map.get((embryo, frame + h)) for h in range(5)]
            if any(state is None for state in states):
                continue
            ok = True
            for h in range(4):
                current = states[h]
                following = states[h + 1]
                assert current is not None and following is not None
                records = events.get((embryo, current.frame), [])
                daughters = {key for record in records for key in record.daughter_keys}
                new_keys = set(following.attrs.keys) - set(current.attrs.keys)
                if not new_keys.issubset(daughters):
                    ok = False
                    break
            if ok:
                legal.append((embryo, frame))
        return legal, len(candidates) - len(legal)

    def _rollout_window(
        self,
        train: TrainingSet,
        tables: TrainTables,
        start: tuple[str, int],
        division_op,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, list[FrameState]]:
        if self.deviation_input:
            raise ValueError("deviation input does not support finetune")
        embryo, frame_no = start
        frame_map = {(state.embryo, state.frame): state for state in train.frames}
        true_states = [frame_map[(embryo, frame_no + h)] for h in range(5)]
        current = true_states[0]
        pos_t = torch.as_tensor(current.pos, dtype=torch.float32).clone().requires_grad_(True)
        generated = [FrameState(current.embryo, current.frame, current.t_min, current.attrs, current.pos.copy())]
        event_map = _division_records_by_frame(tables)
        losses: list[torch.Tensor] = []
        stable = set(true_states[0].attrs.keys)
        for state in true_states[1:]:
            stable &= set(state.attrs.keys)
        for h in range(4):
            next_true = true_states[h + 1]
            records = event_map.get((embryo, current.frame), [])
            next_keys = set(next_true.attrs.keys)
            divisions = [record for record in records if record.mother_key in current.attrs.keys and set(record.daughter_keys).issubset(next_keys)]
            daughter_keys = {key for record in divisions for key in record.daughter_keys}
            unexpected = next_keys - set(current.attrs.keys) - daughter_keys
            if unexpected:
                raise ValueError(f"{embryo} frame {current.frame}: unexpected new cells {sorted(unexpected)}")
            disappear = [key for key in current.attrs.keys if key not in next_keys and all(key != record.mother_key for record in divisions)]
            division_idx = np.asarray([current.attrs.keys.index(record.mother_key) for record in divisions], dtype=np.int64)
            current_state_for_features = FrameState(current.embryo, current.frame, current.t_min, current.attrs, pos_t.detach().cpu().numpy())
            if divisions:
                d_first, d_second = division_op.sample(
                    encode_frame(current_state_for_features, division_op.group, train.envelope_axes, pos=current_state_for_features.pos),
                    division_idx,
                    current_state_for_features.pos[division_idx],
                    generator,
                )
            else:
                d_first = np.empty((0, 3), dtype=np.float64)
                d_second = np.empty((0, 3), dtype=np.float64)
            new_attrs, kept_idx = apply_lineage_step(current.attrs, divisions, disappear)
            tf = torch_frame_features(current.attrs, current.t_min, pos_t, self.group, train.envelope_axes)
            displacement = self._sample_torch(tf, kept_idx, generator)
            kept_pos = pos_t[kept_idx] + displacement.to(pos_t.dtype)
            daughters = torch.as_tensor(np.stack([d_first, d_second], axis=1).reshape((-1, 3)), dtype=torch.float32)
            raw_pos = torch.cat([kept_pos, daughters], dim=0)
            pos_t = raw_pos - raw_pos.mean(dim=0)
            current = FrameState(embryo, current.frame + 1, next_true.t_min, new_attrs, pos_t.detach().cpu().numpy())
            generated.append(current)
            if stable:
                generated_by_key = {key: pos_t[i] for i, key in enumerate(new_attrs.keys)}
                true_by_key = {key: torch.as_tensor(next_true.pos[i], dtype=torch.float32) for i, key in enumerate(next_true.attrs.keys)}
                values = [((generated_by_key[key] - true_by_key[key]) ** 2).mean() for key in stable]
                losses.append(torch.stack(values).mean())
            # Keep the graph through all four steps; ``current.pos`` is only
            # the detached view used for division features on the next step.
        return torch.stack(losses).mean(), generated

    def finetune(
        self,
        train_tables: TrainTables,
        train: TrainingSet,
        division_op,
        steps: int = 2000,
        n_start: int = 4,
        horizon: int = 4,
        seed: int = 0,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
    ) -> dict[str, object]:
        if self.deviation_input:
            raise ValueError("deviation input does not support finetune")
        if horizon != 4:
            raise ValueError("3b-1 finetune requires horizon=4")
        if self.net is None:
            raise RuntimeError("fit must be called before finetune")
        legal, excluded = self._legal_starts(train, train_tables)
        if len(legal) < n_start:
            raise ValueError(f"only {len(legal)} legal starts available, need {n_start}")
        if division_op.net is None:
            raise RuntimeError("division operator must be fitted before finetune")
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        for parameter in division_op.net.parameters():
            parameter.requires_grad_(False)
        division_op.net.eval()
        self.net.train()
        optimizer = AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        generator = torch.Generator().manual_seed(seed)
        losses: list[float] = []
        legal_counts: list[int] = []
        excluded_counts: list[int] = []
        for _ in range(int(steps)):
            selected = rng.choice(len(legal), size=n_start, replace=False)
            window_losses: list[torch.Tensor] = []
            for selected_idx in selected:
                loss, _ = self._rollout_window(train, train_tables, legal[int(selected_idx)], division_op, generator)
                window_losses.append(loss)
            loss = torch.stack(window_losses).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            legal_counts.append(len(legal))
            excluded_counts.append(excluded)
        return {
            "loss": losses,
            "losses": losses,
            "n_legal_starts": len(legal),
            "legal_starts": legal_counts,
            "excluded_windows": excluded,
            "excluded_windows_by_step": excluded_counts,
            "n_steps": int(steps),
            "n_start": int(n_start),
            "horizon": int(horizon),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
        }
