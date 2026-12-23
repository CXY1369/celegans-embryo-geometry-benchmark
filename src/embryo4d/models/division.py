"""M2 level-1 probabilistic division operator."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from embryo4d.baselines.base import TrainTables
from embryo4d.eval.anonymize import FIXED_IDENTITY_DIVISIONS
from embryo4d.models.anchor import AnchorSource, CVDataStop, centered_anchor
from embryo4d.models.features import (
    GROUPS,
    POS_SCALE_UM,
    DivisionSamples,
    FrameFeatures,
    TrainingSet,
    encode_frame,
)
from embryo4d.models.networks import HIDDEN_DIM, Backbone, TorchFeatures, collate_frames


KAPPA_FLOOR: float = 1e-3
LOGVAR_MIN, LOGVAR_MAX = -12.0, 6.0
DIV_OUT_DIM = 12
DIVISION_BASES = ("mother_pos", "anchor_midpoint_v1", "anchor_midpoint_sep_prior_v1")


@dataclass(frozen=True)
class DivisionAnchorSet:
    base_shift: np.ndarray
    sep_prior: np.ndarray
    supervised: np.ndarray
    dropped: int


def build_division_anchor_set(
    train: TrainingSet, tables: TrainTables, sources: Mapping[str, AnchorSource],
) -> DivisionAnchorSet:
    """Align leave-one-out anchor terms to the ordered daughters of each division sample."""
    events: dict[tuple[str, int, str], list[tuple[str, str]]] = defaultdict(list)
    for event in tables.events.itertuples(index=False):
        event_key = (str(event.embryo), int(event.mother_end_frame), str(event.mother))
        events[event_key].append((str(event.daughter_1), str(event.daughter_2)))

    frame_lookup = {(state.embryo, state.frame): i for i, state in enumerate(train.frames)}
    anchors: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    div = train.division
    base_shift = np.empty((len(div.frame_idx), 3), dtype=np.float64)
    sep_prior = np.empty_like(base_shift)
    supervised = np.empty(len(div.frame_idx), dtype=bool)
    for row, (frame_idx, mother_idx) in enumerate(zip(div.frame_idx, div.mother_idx, strict=True)):
        state = train.frames[frame_idx]
        event_key = (state.embryo, state.frame, state.attrs.keys[mother_idx])
        matches = events.get(event_key, ())
        if len(matches) != 1:
            raise ValueError(f"expected one division event for {event_key}, found {len(matches)}")
        next_idx = frame_lookup.get((state.embryo, state.frame + 1))
        if next_idx is None:
            raise ValueError(f"missing next frame for division event {event_key}")
        next_state = train.frames[next_idx]
        daughter_1, daughter_2 = matches[0]
        try:
            first_idx = next_state.attrs.keys.index(daughter_1)
            second_idx = next_state.attrs.keys.index(daughter_2)
        except ValueError as exc:
            raise ValueError(f"missing next-frame daughter for division event {event_key}") from exc
        expected = next_state.pos[[first_idx, second_idx]]
        if not np.allclose([div.d_first[row], div.d_second[row]], expected, rtol=0.0, atol=1e-9):
            raise ValueError(f"daughter position mismatch for division event {event_key}")

        source = sources[state.embryo]
        if frame_idx not in anchors:
            anchors[frame_idx] = centered_anchor(source, state)
        if next_idx not in anchors:
            anchors[next_idx] = centered_anchor(source, next_state)
        mother_anchor, mother_ok = anchors[frame_idx]
        daughters_anchor, daughters_ok = anchors[next_idx]
        a_m = mother_anchor[mother_idx]
        a_1, a_2 = daughters_anchor[[first_idx, second_idx]]
        base_shift[row] = 0.5 * ((a_1 - a_m) + (a_2 - a_m))
        sep_prior[row] = a_2 - a_1
        supervised[row] = mother_ok[mother_idx] and daughters_ok[first_idx] and daughters_ok[second_idx]

    return DivisionAnchorSet(base_shift, sep_prior, supervised, int((~supervised).sum()))


def vmf_log_normalizer(kappa: torch.Tensor) -> torch.Tensor:
    return torch.log(kappa) - math.log(2.0 * math.pi) - kappa - torch.log(-torch.expm1(-2.0 * kappa))


def vmf_log_prob(u: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    return vmf_log_normalizer(kappa) + kappa * (mu * u).sum(dim=-1)


def symmetric_vmf_log_prob(u: torch.Tensor, mu: torch.Tensor, kappa: torch.Tensor) -> torch.Tensor:
    lp = torch.stack([vmf_log_prob(u, mu, kappa), vmf_log_prob(-u, mu, kappa)], dim=-1)
    return torch.logsumexp(lp, dim=-1) - math.log(2.0)


def _orthonormal_basis(mu: torch.Tensor) -> torch.Tensor:
    z = mu / mu.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    ref = torch.zeros_like(z)
    use_x = z[:, 0].abs() < 0.9
    ref[:, 0] = torch.where(use_x, torch.ones_like(z[:, 0]), torch.zeros_like(z[:, 0]))
    ref[:, 1] = torch.where(use_x, torch.zeros_like(z[:, 0]), torch.ones_like(z[:, 0]))
    x = torch.linalg.cross(ref, z, dim=-1)
    x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    y = torch.linalg.cross(z, x, dim=-1)
    return torch.stack([x, y, z], dim=-1)


def sample_vmf(mu: torch.Tensor, kappa: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    mu = mu.to(dtype=torch.float64)
    kappa = kappa.to(dtype=torch.float64).clamp(min=KAPPA_FLOOR)
    d = mu.shape[0]
    u_rand = torch.rand(d, dtype=torch.float64, generator=generator, device=mu.device)
    theta = torch.rand(d, dtype=torch.float64, generator=generator, device=mu.device) * (2.0 * math.pi)
    w = 1.0 + torch.log(torch.clamp(u_rand, min=1e-15) + (1.0 - u_rand) * torch.exp(-2.0 * kappa)) / kappa
    w = w.clamp(-1.0, 1.0)
    r_xy = torch.sqrt((1.0 - w * w).clamp(min=0.0))
    local = torch.stack([r_xy * torch.cos(theta), r_xy * torch.sin(theta), w], dim=-1)
    samples = torch.bmm(local[:, None, :], _orthonormal_basis(mu).transpose(1, 2)).squeeze(1)
    return samples / samples.norm(dim=-1, keepdim=True).clamp(min=1e-12)


@dataclass
class DivisionParams:
    delta_mu: torch.Tensor
    delta_logvar: torch.Tensor
    logs_mu: torch.Tensor
    logs_logvar: torch.Tensor
    mu: torch.Tensor
    kappa: torch.Tensor


@dataclass
class SepGaussParams:
    delta_mu: torch.Tensor
    delta_logvar: torch.Tensor
    sep_mu: torch.Tensor
    sep_logvar: torch.Tensor


class DivisionNet(nn.Module):
    def __init__(self, group: str, hidden: int = HIDDEN_DIM, head: str = "vmf") -> None:
        super().__init__()
        if head not in ("vmf", "sep_gauss"):
            raise ValueError(f"unsupported division head: {head!r}")
        self.group = group
        self.head = head
        self.backbone = Backbone(group, DIV_OUT_DIM, hidden=hidden)

    def forward(self, tf: TorchFeatures, mother_rows: torch.Tensor) -> DivisionParams | SepGaussParams:
        raw = self.backbone(tf)[mother_rows]
        delta_mu = raw[:, 0:3]
        delta_logvar = raw[:, 3:6].clamp(LOGVAR_MIN, LOGVAR_MAX)
        if self.head == "sep_gauss":
            return SepGaussParams(delta_mu, delta_logvar, raw[:, 6:9], raw[:, 9:12].clamp(LOGVAR_MIN, LOGVAR_MAX))
        logs_mu = raw[:, 6]
        logs_logvar = raw[:, 7].clamp(LOGVAR_MIN, LOGVAR_MAX)
        mu_raw = raw[:, 8:11]
        mu = mu_raw / mu_raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        kappa = F.softplus(raw[:, 11]) + KAPPA_FLOOR
        return DivisionParams(delta_mu, delta_logvar, logs_mu, logs_logvar, mu, kappa)


def division_targets(
    mother_pos: torch.Tensor,
    d_first: torch.Tensor,
    d_second: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    midpoint = 0.5 * (d_first + d_second)
    delta = midpoint - mother_pos
    vector = d_second - d_first
    distance = vector.norm(dim=-1).clamp(min=1e-12)
    return delta, torch.log(distance), vector / distance[:, None]


def fixed_identity_mask(train: TrainingSet, sample_idx: np.ndarray, group: str) -> np.ndarray:
    """Return fixed-identity rows in ``make_division_batch`` order."""
    sample_idx = np.sort(np.asarray(sample_idx, dtype=np.int64))
    if GROUPS[group].mode != "B1":
        return np.zeros(len(sample_idx), dtype=bool)
    return np.asarray(
        [
            train.frames[int(train.division.frame_idx[idx])].attrs.keys[
                int(train.division.mother_idx[idx])
            ]
            in FIXED_IDENTITY_DIVISIONS
            for idx in sample_idx
        ],
        dtype=bool,
    )


def _validate_symmetric(symmetric: bool | torch.Tensor, n: int, u: torch.Tensor) -> bool | torch.Tensor:
    if isinstance(symmetric, bool):
        return symmetric
    if not isinstance(symmetric, torch.Tensor):
        raise ValueError("symmetric must be bool or a torch.bool tensor")
    if symmetric.shape != (n,):
        raise ValueError(f"symmetric tensor must have shape ({n},)")
    if symmetric.dtype is not torch.bool:
        raise ValueError("symmetric tensor must have dtype torch.bool")
    return symmetric.to(device=u.device)


def division_log_prob(
    p: DivisionParams,
    delta: torch.Tensor,
    log_s: torch.Tensor,
    u: torch.Tensor,
    symmetric: bool | torch.Tensor,
) -> torch.Tensor:
    delta_lp = -0.5 * (math.log(2.0 * math.pi) + p.delta_logvar + (delta - p.delta_mu) ** 2 / torch.exp(p.delta_logvar)).sum(dim=-1)
    logs_lp = -0.5 * (math.log(2.0 * math.pi) + p.logs_logvar + (log_s - p.logs_mu) ** 2 / torch.exp(p.logs_logvar))
    symmetric = _validate_symmetric(symmetric, len(u), u)
    directed_lp = vmf_log_prob(u, p.mu, p.kappa)
    if isinstance(symmetric, bool):
        dir_lp = symmetric_vmf_log_prob(u, p.mu, p.kappa) if symmetric else directed_lp
    else:
        symmetric_lp = symmetric_vmf_log_prob(u, p.mu, p.kappa)
        dir_lp = torch.where(symmetric, symmetric_lp, directed_lp)
    return delta_lp + logs_lp + dir_lp


def division_log_prob_parts(
    p: DivisionParams,
    delta: torch.Tensor,
    log_s: torch.Tensor,
    u: torch.Tensor,
    symmetric: bool | torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return the three division log-density terms and their sum."""
    delta_lp = -0.5 * (
        math.log(2.0 * math.pi) + p.delta_logvar + (delta - p.delta_mu) ** 2 / torch.exp(p.delta_logvar)
    ).sum(dim=-1)
    logs_lp = -0.5 * (
        math.log(2.0 * math.pi) + p.logs_logvar + (log_s - p.logs_mu) ** 2 / torch.exp(p.logs_logvar)
    )
    symmetric = _validate_symmetric(symmetric, len(u), u)
    directed_lp = vmf_log_prob(u, p.mu, p.kappa)
    if isinstance(symmetric, bool):
        dir_lp = symmetric_vmf_log_prob(u, p.mu, p.kappa) if symmetric else directed_lp
    else:
        symmetric_lp = symmetric_vmf_log_prob(u, p.mu, p.kappa)
        dir_lp = torch.where(symmetric, symmetric_lp, directed_lp)
    return {"delta": delta_lp, "log_s": logs_lp, "u": dir_lp, "total": delta_lp + logs_lp + dir_lp}


def _division_frame_rows(train: TrainingSet, sample_idx: np.ndarray) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for idx in sample_idx:
        frame_idx = int(train.division.frame_idx[idx])
        result.setdefault(frame_idx, []).append(int(train.division.mother_idx[idx]))
    return {frame: np.asarray(rows, dtype=np.int64) for frame, rows in result.items()}


def make_division_batch(
    train: TrainingSet,
    sample_idx: np.ndarray,
    group: str,
    sigma_aug_um: float,
    rng: np.random.Generator,
    anchor_set: DivisionAnchorSet | None = None,
    head: str = "vmf",
) -> tuple[TorchFeatures, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | tuple[
    TorchFeatures, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    if head == "sep_gauss" and anchor_set is None:
        raise ValueError("sep_gauss requires a division anchor set")
    sample_idx = np.sort(np.asarray(sample_idx, dtype=np.int64))
    frame_rows = _division_frame_rows(train, sample_idx)
    frame_indices = np.array(sorted(frame_rows), dtype=np.int64)
    feats: list[FrameFeatures] = []
    for frame_idx in frame_indices:
        state = train.frames[int(frame_idx)]
        pos = state.pos if sigma_aug_um <= 0.0 else state.pos + rng.normal(0.0, sigma_aug_um, size=state.pos.shape)
        feats.append(encode_frame(state, group, train.envelope_axes, pos=pos))
    if GROUPS[group].graph:
        tf = collate_frames(feats)
        offsets = {int(frame): int(sum(len(feat.x_rel) for feat in feats[:i])) for i, frame in enumerate(frame_indices)}
        mother_rows = torch.as_tensor(
            [offsets[int(frame)] + int(train.division.mother_idx[idx]) for idx in sample_idx for frame in [train.division.frame_idx[idx]]],
            dtype=torch.int64,
        )
    else:
        rows = [frame_rows[int(frame)] for frame in frame_indices]
        tf = collate_frames(feats, rows=rows)
        mother_rows = torch.arange(len(sample_idx), dtype=torch.int64)
    mother = np.asarray([train.frames[int(train.division.frame_idx[idx])].pos[int(train.division.mother_idx[idx])] for idx in sample_idx], dtype=np.float64)
    if anchor_set is not None:
        mother = mother + anchor_set.base_shift[sample_idx]
    d_first = train.division.d_first[sample_idx]
    d_second = train.division.d_second[sample_idx]
    delta, log_s, u = division_targets(
        torch.as_tensor(mother, dtype=torch.float32),
        torch.as_tensor(d_first, dtype=torch.float32),
        torch.as_tensor(d_second, dtype=torch.float32),
    )
    if head == "sep_gauss":
        assert anchor_set is not None
        sep_res = (d_second - d_first) - anchor_set.sep_prior[sample_idx]
        return tf, mother_rows, delta, log_s, u, torch.as_tensor(sep_res, dtype=torch.float32)
    return tf, mother_rows, delta, log_s, u


def division_batches(
    train: TrainingSet, batch_size: int, rng: np.random.Generator, valid_idx: np.ndarray | None = None,
) -> list[np.ndarray]:
    fidx = train.division.frame_idx
    if valid_idx is not None:
        fidx = fidx[valid_idx]
    div_frames = np.unique(fidx)
    fperm = rng.permutation(len(div_frames))
    rank = np.empty(len(div_frames), dtype=np.int64)
    rank[fperm] = np.arange(len(div_frames))
    r = rank[np.searchsorted(div_frames, fidx)]
    order = np.lexsort((np.arange(len(fidx)), r))
    if valid_idx is not None:
        order = valid_idx[order]
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def _diagonal_gaussian_nll(target: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * (math.log(2.0 * math.pi) + logvar + (target - mu) ** 2 / torch.exp(logvar)).sum(dim=-1)


class DivisionOperator:
    def __init__(self, group: str, hidden: int = HIDDEN_DIM) -> None:
        if group not in GROUPS:
            raise KeyError(group)
        self.group = group
        self.hidden = hidden
        self.net: DivisionNet | None = None
        self.epoch_seconds: list[float] = []

    def fit(
        self,
        train: TrainingSet,
        sigma_aug_um: float,
        epochs: int,
        seed: int,
        batch_size: int = 256,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        weight_decay: float = 1e-4,
        on_epoch_end: Callable[[int, DivisionNet], None] | None = None,
        anchor_set: DivisionAnchorSet | None = None,
        head: str = "vmf",
    ) -> list[float]:
        if train.mode != GROUPS[self.group].mode:
            raise ValueError(f"group {self.group} requires mode {GROUPS[self.group].mode}, got {train.mode}")
        if head == "sep_gauss" and anchor_set is None:
            raise ValueError("sep_gauss requires a division anchor set")
        valid_idx = None
        n_samples = len(train.division.frame_idx)
        if anchor_set is not None:
            valid_idx = np.flatnonzero(anchor_set.supervised)
            n_samples = len(valid_idx)
            if n_samples == 0:
                raise CVDataStop("no supervised division samples")
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.net = DivisionNet(self.group, hidden=self.hidden, head=head)
        optimizer = AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        steps_per_epoch = int(np.ceil(n_samples / batch_size))
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs * steps_per_epoch), eta_min=lr_min)
        losses: list[float] = []
        self.epoch_seconds = []
        self.net.train()
        for epoch in range(epochs):
            epoch_start = time.perf_counter()
            total = 0.0
            count = 0
            batches = division_batches(train, batch_size, rng) if valid_idx is None else division_batches(
                train, batch_size, rng, valid_idx=valid_idx,
            )
            for batch in batches:
                if anchor_set is None:
                    inputs = make_division_batch(train, batch, self.group, sigma_aug_um, rng)
                else:
                    inputs = make_division_batch(train, batch, self.group, sigma_aug_um, rng, anchor_set, head)
                tf, mother_rows, delta, log_s, u = inputs[:5]
                params = self.net(tf, mother_rows)
                if isinstance(params, SepGaussParams):
                    sep_res = inputs[5]
                    loss = (
                        _diagonal_gaussian_nll(delta, params.delta_mu, params.delta_logvar)
                        + _diagonal_gaussian_nll(sep_res, params.sep_mu, params.sep_logvar)
                    ).mean()
                else:
                    fixed = fixed_identity_mask(train, batch, self.group)
                    symmetric = torch.as_tensor(
                        GROUPS[self.group].symmetric & ~fixed,
                        dtype=torch.bool,
                    )
                    loss = -division_log_prob(params, delta, log_s, u, symmetric=symmetric).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                n = len(batch)
                total += float(loss.detach()) * n
                count += n
            losses.append(total / count)
            self.epoch_seconds.append(time.perf_counter() - epoch_start)
            if on_epoch_end is not None:
                assert self.net is not None
                on_epoch_end(epoch + 1, self.net)
        return losses

    def sample(
        self,
        feats: FrameFeatures,
        mother_idx: np.ndarray,
        mother_pos: np.ndarray,
        generator: torch.Generator,
        *,
        mean: bool = False,
        delta_noise_mask: np.ndarray | None = None,
        fixed_identity: np.ndarray | None = None,
        sep_prior: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.net is None:
            raise RuntimeError("fit must be called before sample")
        mother_idx = np.asarray(mother_idx, dtype=np.int64)
        if delta_noise_mask is not None:
            delta_noise_mask = np.asarray(delta_noise_mask, dtype=bool)
            if delta_noise_mask.shape != (len(mother_idx),):
                raise ValueError("delta_noise_mask must have one value per mother")
        if fixed_identity is not None:
            fixed_identity = np.asarray(fixed_identity, dtype=bool)
            if fixed_identity.shape != (len(mother_idx),):
                raise ValueError("fixed_identity must have one value per mother")
        if GROUPS[self.group].graph:
            tf = collate_frames([feats])
            mother_rows = torch.as_tensor(mother_idx, dtype=torch.int64)
        else:
            tf = collate_frames([feats], rows=[mother_idx])
            mother_rows = torch.arange(len(mother_idx), dtype=torch.int64)
        with torch.no_grad():
            params = self.net(tf, mother_rows)
            if isinstance(params, SepGaussParams):
                if sep_prior is None or np.shape(sep_prior) != (len(mother_idx), 3):
                    raise ValueError("sep_prior must have shape (n_mothers, 3) for sep_gauss")
                delta = params.delta_mu.to(torch.float64)
                sep = torch.as_tensor(sep_prior, dtype=torch.float64) + params.sep_mu.to(torch.float64)
                eps_delta = torch.randn(delta.shape, dtype=torch.float64, generator=generator)
                eps_sep = torch.randn(sep.shape, dtype=torch.float64, generator=generator)
                if not mean:
                    delta_noise = torch.exp(0.5 * params.delta_logvar.to(torch.float64)) * eps_delta
                    if delta_noise_mask is not None:
                        mask = torch.as_tensor(delta_noise_mask, dtype=torch.bool)
                        delta_noise = torch.where(mask[:, None], delta_noise, 0.0)
                    delta = delta + delta_noise
                    sep = sep + torch.exp(0.5 * params.sep_logvar.to(torch.float64)) * eps_sep
                mid = torch.as_tensor(mother_pos, dtype=torch.float64) + delta
                return (mid - 0.5 * sep).numpy(), (mid + 0.5 * sep).numpy()
            delta_mu = params.delta_mu.to(torch.float64)
            delta_logvar = params.delta_logvar.to(torch.float64)
            logs_mu = params.logs_mu.to(torch.float64)
            logs_logvar = params.logs_logvar.to(torch.float64)
            mu = params.mu.to(torch.float64)
            kappa = params.kappa.to(torch.float64)
            eps_delta = torch.randn((len(mother_idx), 3), dtype=torch.float64, generator=generator)
            eps_s = torch.randn(len(mother_idx), dtype=torch.float64, generator=generator)
            direction = sample_vmf(mu, kappa, generator)
            if GROUPS[self.group].symmetric:
                flip = torch.rand(len(mother_idx), dtype=torch.float64, generator=generator) < 0.5
                if fixed_identity is not None:
                    flip = flip & ~torch.as_tensor(fixed_identity, dtype=torch.bool)
                direction[flip] = -direction[flip]
            if mean:
                delta = delta_mu
                spacing = torch.exp(logs_mu)
                direction = mu
            else:
                delta = delta_mu + torch.exp(0.5 * delta_logvar) * eps_delta
                spacing = torch.exp(logs_mu + torch.exp(0.5 * logs_logvar) * eps_s)
                if delta_noise_mask is not None:
                    mask = torch.as_tensor(delta_noise_mask, dtype=torch.bool)
                    delta = torch.where(mask[:, None], delta, delta_mu)
            mother = torch.as_tensor(np.asarray(mother_pos, dtype=np.float64), dtype=torch.float64)
            first = mother + delta - 0.5 * spacing[:, None] * direction
            second = mother + delta + 0.5 * spacing[:, None] * direction
        return first.numpy(), second.numpy()
