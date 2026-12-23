"""T4 tests for M2 neural backbones."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from embryo4d.models.features import POS_SCALE_UM, CellAttrs, FrameState, encode_frame
from embryo4d.models.networks import (
    Backbone,
    CellInputEncoder,
    MessagePassingNet,
    collate_frames,
)


def _frame(group: str, n: int = 12) -> FrameState:
    rng = np.random.default_rng(12)
    pos = rng.normal(size=(n, 3))
    if group in ("A", "B1", "C1"):
        suffixes = ["c0", "c1", "c0.c0", "c0.c1", "c1.c0", "c1.c1", "c0.c0.c0", "c0.c0.c1"]
        keys = tuple(["ABa", "ABp", "EMS", "P2"] + [f"ABa.{suffix}" for suffix in suffixes[: n - 4]])
    else:
        keys = tuple(["AB", "P1", "EMS", "P2"] + ["ABa", "ABp", "ABal", "ABar", "ABpl", "ABpr", "ABala", "ABalp"][: n - 4])
    return FrameState(
        embryo="syn",
        frame=0,
        t_min=10.0,
        attrs=CellAttrs(keys, np.full(n, 2, dtype=np.int64), np.array([np.nan] * 4 + [5.0] * (n - 4)), np.array([True] * 4 + [False] * (n - 4))),
        pos=pos,
    )


def test_m2_networks_01_output_shapes_and_input_dims() -> None:
    expected_scalars = {"A": 4, "B1": 5, "B2": 4, "C1": 6, "C2": 5}
    for group, scalar_dim in expected_scalars.items():
        state = _frame(group)
        feat = encode_frame(state, group, (20.0, 15.0, 12.0))
        net = Backbone(group, 5)
        out = net(collate_frames([feat]))
        assert out.shape == (12, 5)
        assert net.encoder.in_dim == 3 + scalar_dim + (0 if group == "A" else 16)


def test_m2_networks_02_translation_invariance() -> None:
    for group in ("A", "B1", "B2", "C1", "C2"):
        torch.manual_seed(0)
        net = Backbone(group, 5)
        state = _frame(group)
        base = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0))]))
        shifted = state.pos + np.array([3.7, -12.1, 5.3])
        moved = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0), pos=shifted)]))
        assert float((base - moved).abs().max()) <= 1e-6


def test_m2_networks_03_permutation_equivariance() -> None:
    perm = np.array([5, 0, 7, 2, 4, 1, 6, 3, 10, 8, 11, 9])
    for group in ("A", "B1", "B2", "C1", "C2"):
        torch.manual_seed(1)
        net = Backbone(group, 5)
        state = _frame(group)
        out = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0))]))
        shuffled = FrameState(
            state.embryo,
            state.frame,
            state.t_min,
            CellAttrs(state.attrs.keys, state.attrs.generation, state.attrs.birth_t_min, state.attrs.is_t0),
            state.pos[perm],
        )
        # Reorder attributes with the rows; the keys are identity labels, not a positional sort.
        shuffled = FrameState(
            state.embryo,
            state.frame,
            state.t_min,
            CellAttrs(tuple(state.attrs.keys[i] for i in perm), state.attrs.generation[perm], state.attrs.birth_t_min[perm], state.attrs.is_t0[perm]),
            state.pos[perm],
        )
        shuffled_out = net(collate_frames([encode_frame(shuffled, group, (20.0, 15.0, 12.0))]))
        np.testing.assert_allclose(shuffled_out.detach().numpy(), out.detach().numpy()[perm], atol=1e-6, rtol=0.0)


def test_m2_networks_04_singleton_graph_has_zero_aggregate() -> None:
    for group in ("C1", "C2"):
        state = _frame(group, n=1)
        state = FrameState(state.embryo, state.frame, state.t_min, CellAttrs(("ABa" if group == "C1" else "AB",), np.array([2]), np.array([np.nan]), np.array([True])), np.zeros((1, 3)))
        net = Backbone(group, 3)
        out = net(collate_frames([encode_frame(state, group, (20.0, 15.0, 12.0))]))
        assert torch.isfinite(out).all()

    net = MessagePassingNet(5, 2)
    seen: list[torch.Tensor] = []

    class Recorder(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen.append(x.detach())
            return torch.zeros(x.shape[0], net.hidden, dtype=x.dtype)

    net.node_mlps[0] = Recorder()
    h0 = torch.randn(1, 5)
    x_rel = torch.randn(1, 3)
    nbr = torch.full((1, 6), -1, dtype=torch.int64)
    net(h0, x_rel, nbr)
    assert seen
    torch.testing.assert_close(seen[0][:, net.hidden:], torch.zeros_like(seen[0][:, net.hidden:]))


def test_m2_networks_05_extra_inputs_are_appended_and_validated() -> None:
    state = _frame("C2", n=4)
    tf = collate_frames([encode_frame(state, "C2", (20.0, 15.0, 12.0))])
    net = Backbone("C2", 3, extra_dim=2)
    extra = torch.zeros((4, 2), dtype=torch.float32)
    assert net(tf, extra).shape == (4, 3)
    with pytest.raises(ValueError, match="extra"):
        net(tf)
    with pytest.raises(ValueError, match="float32"):
        net(tf, extra.double())
    with pytest.raises(ValueError, match="extra must be None"):
        Backbone("C2", 3)(collate_frames([encode_frame(state, "C2", (20.0, 15.0, 12.0))]), extra[:, :0])


def test_m2_networks_N1_edge_deviation_direction_and_scale() -> None:
    x_rel = torch.tensor([[0., 0., 0.], [3., 4., 0.], [0., 0., 2.], [0., 0., 3.]])
    nbr = torch.tensor([[1, 2], [0, -1], [3, 0], [2, 1]])
    node_dev = torch.tensor([[1., -2., 0.], [0., 1., 2.], [-2., 0., 1.], [2., 1., -1.]])
    dx, dist, ddev = MessagePassingNet.edge_geometry(x_rel, nbr, node_dev)
    torch.testing.assert_close(dx[0, 0], torch.tensor([3., 4., 0.]) / POS_SCALE_UM)
    torch.testing.assert_close(dist[0, 0], torch.tensor([5. / POS_SCALE_UM]))
    expected = torch.tensor([
        [[-1., 3., 2.], [-3., 2., 1.]],
        [[1., -3., -2.], [1., -3., -2.]],
        [[4., 1., -2.], [3., -2., -1.]],
        [[-4., -1., 2.], [-2., 0., 3.]],
    ])
    torch.testing.assert_close(ddev, expected, rtol=0, atol=0)
    torch.testing.assert_close(ddev[0, 0], -ddev[1, 0], rtol=0, atol=0)


def test_m2_networks_N2_backbone_passes_final_three_columns(monkeypatch) -> None:
    tf = collate_frames([encode_frame(_frame("C2", n=4), "C2", (20., 15., 12.))])
    extra = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    original = MessagePassingNet.forward
    seen = []

    def record(self, h0, x_rel, nbr, node_dev=None):
        seen.append(node_dev)
        return original(self, h0, x_rel, nbr, node_dev)

    monkeypatch.setattr(MessagePassingNet, "forward", record)
    Backbone("C2", 3, extra_dim=8, edge_deviation=True)(tf, extra)
    Backbone("C2", 3, extra_dim=8)(tf, extra)
    assert torch.equal(seen[0], extra[:, -3:])
    assert seen[1] is None


def test_m2_networks_N3_edge_geometry_translation_invariance() -> None:
    x_rel = torch.tensor([[0., 2., 4.], [1., 0., 0.], [-1., 0., 2.]])
    anchor = torch.tensor([[1., 0., 1.], [2., -2., 1.], [2., 2., 2.]])
    nbr = torch.tensor([[1, 2], [0, 2], [0, 1]])
    shift = torch.tensor([3.7, -12.1, 5.3])

    def geometry(pos, a):
        return MessagePassingNet.edge_geometry(pos, nbr, (pos - a) / POS_SCALE_UM)

    for base, shifted in zip(geometry(x_rel, anchor), geometry(x_rel + shift, anchor + shift)):
        torch.testing.assert_close(base, shifted, atol=1e-6, rtol=0)


def test_m2_networks_N4_edge_deviation_dimensions_and_validation() -> None:
    hidden = 8
    plain = MessagePassingNet(5, 3, hidden=hidden)
    assert plain.edge_mlps[0][0].in_features == 2 * hidden + 4
    enabled = MessagePassingNet(5, 3, hidden=hidden, edge_deviation=True)
    assert enabled.edge_mlps[0][0].in_features == 2 * hidden + 7
    h0 = torch.zeros((2, 5))
    pos = torch.zeros((2, 3))
    nbr = torch.full((2, 6), -1, dtype=torch.int64)
    with pytest.raises(ValueError, match="node_dev"):
        enabled(h0, pos, nbr)
    with pytest.raises(ValueError, match="node_dev"):
        plain(h0, pos, nbr, pos)
    with pytest.raises(ValueError, match="edge_deviation"):
        Backbone("B2", 3, extra_dim=8, edge_deviation=True)
    with pytest.raises(ValueError, match="edge_deviation"):
        Backbone("C2", 3, extra_dim=2, edge_deviation=True)


def test_m2_networks_N5_neighbor_output_uses_edge_deviation() -> None:
    torch.manual_seed(42)
    net = MessagePassingNet(5, 3, hidden=8, edge_deviation=True)
    h0 = torch.randn(2, 5)
    x_rel = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    nbr = torch.tensor([[1, -1, -1, -1, -1, -1], [0, -1, -1, -1, -1, -1]])
    node_dev = torch.zeros_like(x_rel)
    baseline = net(h0, x_rel, nbr, node_dev)
    node_dev[1, 0] = 1.
    changed = net(h0, x_rel, nbr, node_dev)
    assert not torch.allclose(baseline[0], changed[0])


def _de_network_inputs():
    x = torch.tensor([[0., 0., 0.], [1., 3., 2.], [3., 0., 1.], [-2., 1., 3.],
                      [0., 2., -1.], [2., -1., 1.], [4., 1., 2.], [0., -2., -1.]])
    h0 = torch.linspace(-1., 1., 8 * 5).reshape(8, 5)
    nbr = torch.tensor([[(i + j) % 8 for j in range(1, 7)] for i in range(8)])
    node_dev = torch.linspace(-0.3, 0.9, 8 * 3).reshape(8, 3)
    return h0, x, nbr, node_dev


def test_DE01_static_edges_match_archived_output():
    from pathlib import Path

    h0, x, nbr, node_dev = _de_network_inputs()
    torch.manual_seed(20261202)
    model = MessagePassingNet(5, 3, hidden=8, edge_deviation=True)
    golden = torch.load(Path(__file__).parent / "fixtures/m2_de01_df0bccf.pt", weights_only=True)
    assert torch.equal(model(h0, x, nbr, node_dev, edge_pos=None), golden)
    assert torch.equal(model(h0, x, nbr, node_dev, edge_pos=x), golden)


def test_DE02_dynamic_geometry_leaves_node_positions_and_deviations_unchanged(monkeypatch):
    h0, x, nbr, node_dev = _de_network_inputs()
    model = MessagePassingNet(5, 3, hidden=8, edge_deviation=True)
    original_x = x.clone()
    proposal = x.clone()
    proposal[0] += torch.tensor([1., 1., -2.])
    seen = []
    geometry = model.edge_geometry

    def record(edge_coord, indices, deviation):
        calc = geometry(edge_coord, indices, deviation)
        seen.append((edge_coord.clone(), indices.clone(), deviation.clone(), calc))
        return calc

    monkeypatch.setattr(model, "edge_geometry", record)
    model(h0, x, nbr, node_dev)
    model(h0, x, nbr, node_dev, edge_pos=proposal)
    assert torch.equal(seen[1][0], proposal)
    assert torch.equal(seen[0][1], seen[1][1])
    assert torch.equal(seen[0][2], seen[1][2])
    assert not torch.equal(seen[0][3][0], seen[1][3][0])
    assert not torch.equal(seen[0][3][1], seen[1][3][1])
    assert torch.equal(seen[0][3][2], seen[1][3][2])
    assert torch.equal(x, original_x)
