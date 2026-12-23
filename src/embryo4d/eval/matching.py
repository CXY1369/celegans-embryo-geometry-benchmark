"""§2.5 [审查新增]: Bottom-up tree DP optimal swap matching pi for B1 evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from embryo4d.eval.anonymize import FIXED_IDENTITY_DIVISIONS, T0_FOUNDERS
from embryo4d.eval.constants import b1_missing_penalty


@dataclass(frozen=True)
class B1MatchResult:
    """Result of bottom-up tree DP matching for one `(test_embryo, sample)` in B1 mode."""

    anon_to_true: dict[str, str]  # global bijection pi reused across P1, P2, P3, P4 and all secondary metrics
    total_sq_err_centered: float
    n_swaps: int
    swapped_true_mothers: tuple[str, ...]
    n_matched_cell_stages: int
    n_true_cell_stages: int
    matched_fraction: float
    matched_true_cells_by_stage: dict[int, int]
    unmatched_true_cells_by_stage: dict[int, int]

    @property
    def dynamic_programming_coverage_by_stage(self) -> dict[int, float]:
        return {
            s: float(self.matched_true_cells_by_stage[s] / (self.matched_true_cells_by_stage[s] + self.unmatched_true_cells_by_stage[s]))
            if (self.matched_true_cells_by_stage[s] + self.unmatched_true_cells_by_stage[s]) > 0 else 1.0
            for s in self.matched_true_cells_by_stage
        }

    @property
    def dynamic_programming_coverage_pooled(self) -> float:
        totals = {
            s: self.matched_true_cells_by_stage[s] + self.unmatched_true_cells_by_stage[s]
            for s in self.matched_true_cells_by_stage
        }
        return pooled_coverage(self.matched_true_cells_by_stage, totals)


def _center_stage_dict(pos_by_cell: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not pos_by_cell:
        return {}
    keys = list(pos_by_cell.keys())
    arr = np.array([pos_by_cell[k] for k in keys], dtype=np.float64)
    arr = arr - arr.mean(axis=0, keepdims=True)
    return {k: arr[i] for i, k in enumerate(keys)}


def compute_b1_padded_cost(
    sample_by_stage: dict[int, dict[str, np.ndarray]],
    true_by_stage: dict[int, dict[str, np.ndarray]],
    pi: dict[str, str],
    rs_by_stage: dict[int, float],
    stages: tuple[int, ...] | list[int],
) -> tuple[float, int]:
    """Independently recompute the padded cost of a B1 assignment ``pi``."""
    inv = {true_name: anon_key for anon_key, true_name in pi.items()}
    if len(inv) != len(pi):
        raise ValueError("pi must be one-to-one")

    total_cost = 0.0
    n_matched = 0
    for s in stages:
        s_i = int(s)
        sample_centered = _center_stage_dict(sample_by_stage.get(s_i, {}))
        true_centered = _center_stage_dict(true_by_stage.get(s_i, {}))
        sample_keys = set(sample_by_stage.get(s_i, {}))
        for true_name, true_pos in true_centered.items():
            anon_key = inv.get(true_name)
            if anon_key is not None and anon_key in sample_keys:
                d = sample_centered[anon_key] - true_pos
                total_cost += float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                n_matched += 1
            else:
                total_cost += b1_missing_penalty(rs_by_stage[s_i])
    return float(total_cost), int(n_matched)


def pooled_coverage(matched_by_stage: dict[int, int], total_by_stage: dict[int, int]) -> float:
    """Return total matched cell-stages divided by total true cell-stages."""
    total = sum(total_by_stage.values())
    return float(sum(matched_by_stage.values()) / total) if total > 0 else 1.0


def solve_b1_tree_dp(
    sample_by_stage: dict[int, dict[str, np.ndarray]],
    true_by_stage: dict[int, dict[str, np.ndarray]],
    anon_children: dict[str, tuple[str, str]],
    true_children: dict[str, tuple[str, str]],
    swappable_true_mothers: frozenset[str],
    rs_by_stage: dict[int, float],
    anon_to_true_orig: dict[str, str] | None = None,
    stages: tuple[int, ...] | list[int] | None = None,
) -> B1MatchResult:
    """Find the unique tree-consistent swap assignment `pi: anon_key -> true_cell_name` minimizing total
    squared position error across all stages in `S` under the primary centered coordinate frame.

    Spec v1.0 §2.5 `[审查新增：细则]`:
      - Swaps allowed ONLY at anonymous divisions (`swappable_true_mothers`, i.e., directional + P4->Z2/Z3).
      - Bottom-up DP minimizing total squared error summed over all `(cell, stage)` in the subtree.
      - One swap decision per division applies permanently to all descendants and all stages.
      - Exact tie -> choose "no swap".
      - A true cell missing from the matched sample at stage `s` contributes
        `4 * R_s(s)^2`; sample-only cells contribute no cost.
      - The resulting single `pi` is reused across P1, P2, P3, P4 and all secondary spatial metrics.
    """
    use_stages = sorted(true_by_stage.keys()) if stages is None else list(stages)
    if rs_by_stage is None:
        raise ValueError("rs_by_stage is required for B1 matching; pass the scoring-frame R_s table")
    rs_map = {int(s): float(v) for s, v in rs_by_stage.items()}
    missing_rs = sorted(set(int(s) for s in use_stages) - set(rs_map))
    if missing_rs:
        raise ValueError(f"rs_by_stage is missing evaluation stages: {missing_rs}")
    orig_map = anon_to_true_orig or {}

    # Center each stage once (centroid over all active cells at stage s is permutation-invariant)
    pred_per_node: dict[str, dict[int, np.ndarray]] = {}
    true_per_node: dict[str, dict[int, np.ndarray]] = {}
    n_true_cs = 0

    for s in use_stages:
        sc = _center_stage_dict(sample_by_stage.get(s, {}))
        tc = _center_stage_dict(true_by_stage.get(s, {}))
        for k, p in sc.items():
            pred_per_node.setdefault(k, {})[s] = p
        for c, p in tc.items():
            true_per_node.setdefault(c, {})[s] = p
            n_true_cs += 1

    def _self_cost(u: str, v: str) -> tuple[float, int]:
        su = pred_per_node.get(u)
        sv = true_per_node.get(v)
        err = 0.0
        matched = 0
        for s, true_pos in (sv or {}).items():
            if su is not None and s in su:
                d = su[s] - true_pos
                err += float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                matched += 1
            else:
                err += b1_missing_penalty(rs_map[int(s)])
        return err, matched

    @lru_cache(maxsize=None)
    def _true_subtree_penalty(v: str) -> float:
        """Penalty for every true (cell, stage) in the subtree rooted at v, v included,
        as if none of them is matched: sum of b1_missing_penalty(R_s(s))."""
        total = 0.0
        for s in true_per_node.get(v, {}):
            total += b1_missing_penalty(rs_map[int(s)])
        for c in true_children.get(v, ()):
            total += _true_subtree_penalty(c)
        return total

    def _ordered_true_children(u: str, v: str) -> tuple[str, str]:
        """Return `(v0, v1)` defining the 'no-swap' pairing with `(u0, u1)`.

        When `v == orig_map.get(u)` and `orig_map.get(u0)` is a child of `v`, align `(v0, v1)`
        with `(orig_map[u0], orig_map[u1])` so 'no-swap' literally preserves the original identity.
        Otherwise use canonical alphabetical `(daughter_1, daughter_2)`.
        """
        v_ch = true_children[v]
        u_ch = anon_children[u]
        if orig_map.get(u) == v:
            o0 = orig_map.get(u_ch[0])
            o1 = orig_map.get(u_ch[1])
            if o0 is not None and o1 is not None and {o0, o1} == set(v_ch):
                return (o0, o1)
        return (v_ch[0], v_ch[1]) if v_ch[0] <= v_ch[1] else (v_ch[1], v_ch[0])

    @lru_cache(maxsize=None)
    def _dp(u: str, v: str) -> tuple[float, bool, int]:
        """Returns `(best_subtree_sq_err, chose_swap, matched_cell_stages)`."""
        own_err, own_n = _self_cost(u, v)
        u_ch = anon_children.get(u)
        v_ch = true_children.get(v)
        if not u_ch or not v_ch:
            extra = 0.0
            if v_ch and not u_ch:
                extra = sum(_true_subtree_penalty(c) for c in v_ch)
            return own_err + extra, False, own_n

        # Fixed-identity divisions (EMS->E/MS, P2->C/P3, P3->D/P4) never swap; match by exact name
        if v in FIXED_IDENTITY_DIVISIONS:
            # Both anon and true children have identical known names
            v_set = set(v_ch)
            u_set = set(u_ch)
            tot_e = own_err
            tot_n = own_n
            for uk in u_ch:
                if uk in v_set:
                    ce, _, cn = _dp(uk, uk)
                    tot_e += ce
                    tot_n += cn
            for vk in v_ch:
                if vk not in u_set:
                    tot_e += _true_subtree_penalty(vk)
            return tot_e, False, tot_n

        u0, u1 = u_ch
        v0, v1 = _ordered_true_children(u, v)

        e00, _, n00 = _dp(u0, v0)
        e11, _, n11 = _dp(u1, v1)
        cost_no_swap = own_err + e00 + e11
        n_no_swap = own_n + n00 + n11

        if v not in swappable_true_mothers:
            return cost_no_swap, False, n_no_swap

        e01, _, n01 = _dp(u0, v1)
        e10, _, n10 = _dp(u1, v0)
        cost_swap = own_err + e01 + e10
        n_swap = own_n + n01 + n10

        # Exact tie -> no swap (require strictly smaller cost to swap, guarded by 1e-12 numerical tie tol)
        if cost_swap < cost_no_swap - 1e-12:
            return cost_swap, True, n_swap
        return cost_no_swap, False, n_no_swap

    pi: dict[str, str] = {}
    swapped_mothers: list[str] = []

    def _reconstruct(u: str, v: str) -> None:
        pi[u] = v
        u_ch = anon_children.get(u)
        v_ch = true_children.get(v)
        if not u_ch or not v_ch:
            return
        if v in FIXED_IDENTITY_DIVISIONS:
            v_set = set(v_ch)
            for uk in u_ch:
                if uk in v_set:
                    _reconstruct(uk, uk)
            return
        _, did_swap, _ = _dp(u, v)
        u0, u1 = u_ch
        v0, v1 = _ordered_true_children(u, v)
        if did_swap:
            swapped_mothers.append(v)
            _reconstruct(u0, v1)
            _reconstruct(u1, v0)
        else:
            _reconstruct(u0, v0)
            _reconstruct(u1, v1)

    total_err = 0.0
    total_matched = 0
    for root in T0_FOUNDERS:
        e_r, _, n_r = _dp(root, root)
        total_err += e_r
        total_matched += n_r
        _reconstruct(root, root)

    inverse_pi = {true_name: anon_key for anon_key, true_name in pi.items()}
    matched_by_stage: dict[int, int] = {}
    unmatched_by_stage: dict[int, int] = {}
    for s in use_stages:
        sample_keys = set(sample_by_stage.get(int(s), {}))
        matched = sum(
            1
            for true_name in true_by_stage.get(int(s), {})
            if inverse_pi.get(true_name) in sample_keys
        )
        total = len(true_by_stage.get(int(s), {}))
        matched_by_stage[int(s)] = int(matched)
        unmatched_by_stage[int(s)] = int(total - matched)

    recomputed, n_match_re = compute_b1_padded_cost(sample_by_stage, true_by_stage, pi, rs_map, use_stages)
    if not math.isclose(recomputed, total_err, rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError(f"B1 DP cost {total_err} != padded cost of its own pi {recomputed}")
    if n_match_re != total_matched or n_match_re != sum(matched_by_stage.values()):
        raise RuntimeError("B1 DP matched counts disagree")

    frac = float(total_matched / n_true_cs) if n_true_cs > 0 else 1.0
    return B1MatchResult(
        anon_to_true=pi,
        total_sq_err_centered=float(total_err),
        n_swaps=len(swapped_mothers),
        swapped_true_mothers=tuple(sorted(swapped_mothers)),
        n_matched_cell_stages=int(total_matched),
        n_true_cell_stages=int(n_true_cs),
        matched_fraction=frac,
        matched_true_cells_by_stage=matched_by_stage,
        unmatched_true_cells_by_stage=unmatched_by_stage,
    )
