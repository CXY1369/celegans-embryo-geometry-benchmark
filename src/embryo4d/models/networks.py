"""M2 level-1 neural backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import nn

from embryo4d.models.features import (
    B1_ANCESTORS,
    B2_LETTERS,
    B2_ROOTS,
    B2_SPECIAL,
    GROUPS,
    KNN_K,
    MAX_LETTER_DEPTH,
    POS_SCALE_UM,
    FrameFeatures,
)


ID_EMBED_DIM: int = 16
HIDDEN_DIM: int = 128


@dataclass
class TorchFeatures:
    x_rel: torch.Tensor
    scalars: torch.Tensor
    b1_ancestor: torch.Tensor | None
    b2_root: torch.Tensor | None
    b2_letters: torch.Tensor | None
    b2_special: torch.Tensor | None
    nbr: torch.Tensor | None


def _cat_numpy(values: list[np.ndarray], dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(np.concatenate(values, axis=0), dtype=dtype)


def collate_frames(
    feats: Sequence[FrameFeatures],
    rows: Sequence[np.ndarray] | None = None,
) -> TorchFeatures:
    if rows is not None and len(rows) != len(feats):
        raise ValueError("rows must have one index array per frame")
    selected: list[tuple[FrameFeatures, np.ndarray | None]] = []
    for i, feat in enumerate(feats):
        row_idx = None if rows is None else np.asarray(rows[i], dtype=np.int64)
        if row_idx is not None and feat.nbr is not None:
            raise ValueError("row-filtered collation cannot carry graph neighbors")
        selected.append((feat, row_idx))

    def take(array: np.ndarray, row_idx: np.ndarray | None) -> np.ndarray:
        return array if row_idx is None else array[row_idx]

    x_rel = _cat_numpy([take(f.x_rel, r) for f, r in selected], torch.float32)
    scalars = _cat_numpy([take(f.scalars, r) for f, r in selected], torch.float32)

    def optional_int(name: str) -> torch.Tensor | None:
        arrays = [getattr(f, name) for f, _ in selected]
        if any(x is None for x in arrays):
            if not all(x is None for x in arrays):
                raise ValueError(f"inconsistent optional field {name}")
            return None
        return torch.as_tensor(np.concatenate([take(x, r) for x, (_, r) in zip(arrays, selected)], axis=0), dtype=torch.int64)

    nbr_parts: list[np.ndarray] = []
    if rows is None and any(f.nbr is not None for f, _ in selected):
        if not all(f.nbr is not None for f, _ in selected):
            raise ValueError("inconsistent graph fields")
        offset = 0
        for feat, _ in selected:
            assert feat.nbr is not None
            part = feat.nbr.copy()
            mask = part >= 0
            part[mask] += offset
            nbr_parts.append(part)
            offset += len(feat.x_rel)
        nbr = torch.as_tensor(np.concatenate(nbr_parts, axis=0), dtype=torch.int64)
    else:
        if any(f.nbr is not None for f, _ in selected):
            raise ValueError("row-filtered collation cannot carry graph neighbors")
        nbr = None

    return TorchFeatures(
        x_rel=x_rel,
        scalars=scalars,
        b1_ancestor=optional_int("b1_ancestor"),
        b2_root=optional_int("b2_root"),
        b2_letters=optional_int("b2_letters"),
        b2_special=optional_int("b2_special"),
        nbr=nbr,
    )


class CellInputEncoder(nn.Module):
    def __init__(self, group: str) -> None:
        super().__init__()
        if group not in GROUPS:
            raise KeyError(group)
        self.group = group
        spec = GROUPS[group]
        scalar_dim = {"A": 4, "B1": 5, "B2": 4, "C1": 6, "C2": 5}[group]
        self.id_dim = 0 if spec.identity is None else ID_EMBED_DIM
        if spec.identity == "B1":
            self.b1_embedding = nn.Embedding(len(B1_ANCESTORS), ID_EMBED_DIM)
        elif spec.identity == "B2":
            self.b2_root_embedding = nn.Embedding(len(B2_ROOTS), ID_EMBED_DIM)
            self.b2_letter_embedding = nn.Embedding(MAX_LETTER_DEPTH * len(B2_LETTERS), ID_EMBED_DIM)
            self.b2_special_embedding = nn.Embedding(len(B2_SPECIAL), ID_EMBED_DIM)
        self.in_dim = 3 + scalar_dim + self.id_dim

    def forward(self, tf: TorchFeatures) -> torch.Tensor:
        pieces = [tf.x_rel / POS_SCALE_UM, tf.scalars]
        spec = GROUPS[self.group]
        if spec.identity == "B1":
            if tf.b1_ancestor is None:
                raise ValueError("B1 identity tensor is missing")
            pieces.append(self.b1_embedding(tf.b1_ancestor))
        elif spec.identity == "B2":
            if tf.b2_root is None or tf.b2_letters is None or tf.b2_special is None:
                raise ValueError("B2 identity tensors are missing")
            ident = self.b2_root_embedding(tf.b2_root)
            letter_idx = tf.b2_letters.clamp(min=0)
            depth = torch.arange(MAX_LETTER_DEPTH, device=letter_idx.device, dtype=torch.int64)
            letter_emb = self.b2_letter_embedding(letter_idx + depth[None, :] * len(B2_LETTERS))
            ident = ident + (letter_emb * (tf.b2_letters >= 0).unsqueeze(-1)).sum(dim=1)
            special_idx = tf.b2_special.clamp(min=0)
            ident = ident + self.b2_special_embedding(special_idx) * (tf.b2_special >= 0).unsqueeze(-1)
            pieces.append(ident)
        return torch.cat(pieces, dim=-1)


class CellMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MessagePassingNet(nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, hidden: int = HIDDEN_DIM, n_layers: int = 3,
        edge_deviation: bool = False,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.edge_deviation = bool(edge_deviation)
        edge_in = 2 * hidden + (7 if self.edge_deviation else 4)
        self.inp = nn.Linear(in_dim, hidden)
        self.edge_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(edge_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(n_layers)]
        )
        self.node_mlps = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(n_layers)]
        )
        self.out = nn.Linear(hidden, out_dim)

    @staticmethod
    def edge_geometry(
        x_rel: torch.Tensor, nbr: torch.Tensor, node_dev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return neighbor-minus-receiver geometry and already-scaled deviation differences."""
        idx = nbr.clamp(min=0)
        dx = (x_rel[idx] - x_rel[:, None, :]) / POS_SCALE_UM
        dist = dx.norm(dim=-1, keepdim=True)
        ddev = node_dev[idx] - node_dev[:, None, :] if node_dev is not None else None
        return dx, dist, ddev

    def forward(
        self, h0: torch.Tensor, x_rel: torch.Tensor, nbr: torch.Tensor, node_dev: torch.Tensor | None = None,
        edge_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.edge_deviation != (node_dev is not None):
            raise ValueError("node_dev must be given iff edge_deviation is True")
        if nbr.ndim != 2 or nbr.shape[1] != KNN_K:
            raise ValueError(f"nbr must have shape (N, {KNN_K})")
        h = self.inp(h0)
        mask = nbr >= 0
        idx = nbr.clamp(min=0)
        if edge_pos is not None and edge_pos.shape != x_rel.shape:
            raise ValueError("edge_pos must align with node coordinates")
        dx, dist, ddev = self.edge_geometry(x_rel if edge_pos is None else edge_pos, nbr, node_dev)
        k_eff = mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        for edge_mlp, node_mlp in zip(self.edge_mlps, self.node_mlps):
            hi = h[:, None, :].expand(-1, idx.shape[1], -1)
            pieces = [hi, h[idx], dx, dist]
            if ddev is not None:
                pieces.append(ddev)
            m = edge_mlp(torch.cat(pieces, dim=-1)) * mask[..., None]
            agg = m.sum(dim=1) / k_eff
            h = h + node_mlp(torch.cat([h, agg], dim=-1))
        return self.out(h)


class Backbone(nn.Module):
    def __init__(
        self, group: str, out_dim: int, hidden: int = HIDDEN_DIM, extra_dim: int = 0,
        edge_deviation: bool = False,
    ) -> None:
        super().__init__()
        self.group = group
        self.extra_dim = int(extra_dim)
        self.edge_deviation = bool(edge_deviation)
        if self.extra_dim < 0:
            raise ValueError("extra_dim must be non-negative")
        if self.edge_deviation and (not GROUPS[group].graph or self.extra_dim < 3):
            raise ValueError("edge_deviation requires a graph group and at least three extra columns")
        self.encoder = CellInputEncoder(group)
        net_in_dim = self.encoder.in_dim + self.extra_dim
        if GROUPS[group].graph:
            self.net = MessagePassingNet(net_in_dim, out_dim, hidden=hidden, edge_deviation=self.edge_deviation)
        else:
            self.net = CellMLP(net_in_dim, out_dim, hidden=hidden)

    def forward(
        self, tf: TorchFeatures, extra: torch.Tensor | None = None, edge_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h0 = self.encoder(tf)
        if self.extra_dim == 0:
            if extra is not None:
                raise ValueError("extra must be None when extra_dim == 0")
        else:
            if extra is None:
                raise ValueError("extra is required when extra_dim > 0")
            if extra.ndim != 2 or extra.shape != (h0.shape[0], self.extra_dim):
                raise ValueError(f"extra must have shape ({h0.shape[0]}, {self.extra_dim})")
            if extra.dtype != torch.float32:
                raise ValueError("extra must be float32")
            h0 = torch.cat([h0, extra], dim=-1)
        if GROUPS[self.group].graph:
            if tf.nbr is None:
                raise ValueError("graph group requires nbr")
            node_dev = extra[:, -3:] if self.edge_deviation else None
            if edge_pos is None:
                return self.net(h0, tf.x_rel, tf.nbr, node_dev)
            return self.net(h0, tf.x_rel, tf.nbr, node_dev, edge_pos=edge_pos)
        if edge_pos is not None:
            raise ValueError("edge_pos requires a graph group")
        if tf.nbr is not None:
            raise ValueError("non-graph group must not receive nbr")
        return self.net(h0)
