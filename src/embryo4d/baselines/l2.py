"""T5 #3: L2 von Mises-Fisher division axis + empirical sister distance + mean midpoint offset + mean velocity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from embryo4d.audit.stereotypy import directed_sister_vectors_all
from embryo4d.baselines.base import B2TestInputs, BaseGenerator, SAMPLE_COLUMNS, TestInputs, TrainTables
from embryo4d.events.lineage import parse_cell_name
from embryo4d.qc.t8_metrics import NEG_LETTER_FOR_AXIS, POS_LETTER_FOR_AXIS

MIN_SAMPLES_CELL_L2: int = 5
VMF_KAPPA_MAX: float = 1e4


def a3_func(kappa: float) -> float:
    """Mean resultant length A_3(kappa) = coth(kappa) - 1/kappa for 3D von Mises-Fisher."""
    if kappa < 1e-6:
        return kappa / 3.0 - (kappa ** 3) / 45.0
    if kappa > 500.0:
        return 1.0 - 1.0 / kappa
    return float(1.0 / np.tanh(kappa) - 1.0 / kappa)


def fit_vmf_3d(unit_vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """MLE fit of 3D von Mises-Fisher distribution `vMF(mu, kappa)` to unit vectors (N, 3)."""
    u = np.asarray(unit_vectors, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 3 or len(u) == 0:
        raise ValueError(f"Expected (N, 3) unit vectors, got shape {u.shape}")
    mean_vec = u.mean(axis=0)
    r_bar = float(np.linalg.norm(mean_vec))
    if r_bar < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    mu = mean_vec / r_bar
    r_clamped = min(r_bar, 1.0 - 1.0 / VMF_KAPPA_MAX)
    if r_clamped <= 1e-6:
        return mu, 0.0
    kappa = float(brentq(lambda k: a3_func(k) - r_clamped, 1e-7, VMF_KAPPA_MAX, xtol=1e-10))
    return mu, kappa


def _orthonormal_basis_with_z(mu: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix whose 3rd column is `mu`."""
    z = mu / float(np.linalg.norm(mu))
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(ref, z)
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def sample_vmf_3d(mu: np.ndarray, kappa: float, rng: np.random.Generator, size: int = 1) -> np.ndarray:
    """Exact closed-form 3D von Mises-Fisher sampler (Wood 1994 / Jakob 2012).

    Returns shape `(3,)` if `size == 1` else `(size, 3)`.
    """
    u_rand = rng.uniform(0.0, 1.0, size=size)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=size)
    if kappa < 1e-6:
        w = 2.0 * u_rand - 1.0
    else:
        # Numerically stable w = 1 + (1/kappa) * log(u + (1-u)*exp(-2*kappa))
        # Using log(u + (1-u)*exp(-2k)) = log1p((u - 1) * (1 - exp(-2k)))? Better:
        # u + (1-u)*e^{-2k} = e^{-2k} + u*(1 - e^{-2k})
        # To avoid log(0) when u=0 and k huge, clamp u to [1e-15, 1.0]
        u_safe = np.clip(u_rand, 1e-15, 1.0)
        exp_m2k = np.exp(-2.0 * kappa) if kappa < 350.0 else 0.0
        w = 1.0 + np.log(u_safe + (1.0 - u_safe) * exp_m2k) / kappa
        w = np.clip(w, -1.0, 1.0)

    r_xy = np.sqrt(np.maximum(0.0, 1.0 - w * w))
    local = np.column_stack([r_xy * np.cos(theta), r_xy * np.sin(theta), w])  # (size, 3)
    rot = _orthonormal_basis_with_z(mu)
    samples = local @ rot.T
    # Normalize against tiny floating drift
    samples = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    return samples[0] if size == 1 else samples


def _positive_daughter_is_d1(d1: str, d2: str, letter_axis: str) -> bool:
    """Return True if directed sister vector `u` points toward `d1` (i.e., `u ~ d1 - d2`),
    False if it points toward `d2` (`u ~ d2 - d1`). Matches `directed_sister_vectors_all`."""
    if letter_axis in POS_LETTER_FOR_AXIS:
        pos_ch = POS_LETTER_FOR_AXIS[letter_axis]
        neg_ch = NEG_LETTER_FOR_AXIS[letter_axis]
        c1, c2 = d1[-1], d2[-1]
        if c1 == pos_ch and c2 == neg_ch:
            return True
        if c2 == pos_ch and c1 == neg_ch:
            return False
        raise ValueError(f"Unexpected daughter names for axis {letter_axis}: {d1}, {d2}")
    return False if d1 <= d2 else True


class L2Generator(BaseGenerator):
    """L2 vMF division-axis distribution + empirical sister distance + mean midpoint offset + mean velocity (B2)."""

    def __init__(self) -> None:
        self.name = "L2"
        self.mode: str = "B2"
        self.frame: str = "centered"

        # Per-mother fitted params (n >= 5): mother -> {mu, kappa, dists, mid_offset}
        self.mother_params: dict[str, dict[str, Any]] = {}
        # Pooled fallbacks for mothers with < 5 training embryos:
        # (founder, gen, letter_axis) -> params, and (founder, gen) -> params, and (gen,) -> params
        self.fga_div_params: dict[tuple[str, int, str], dict[str, Any]] = {}
        self.fg_div_params: dict[tuple[str, int], dict[str, Any]] = {}
        self.gen_div_params: dict[int, dict[str, Any]] = {}
        self.global_div_params: dict[str, Any] = {}

        # Per-cell mean chord velocity (um / min) for n >= 5, plus (founder, gen) & gen fallbacks
        self.cell_vel: dict[str, np.ndarray] = {}
        self.fg_vel: dict[tuple[str, int], np.ndarray] = {}
        self.gen_vel: dict[int, np.ndarray] = {}
        self.global_vel: np.ndarray = np.zeros(3, dtype=np.float64)

    @staticmethod
    def _fit_div_group(units: np.ndarray, dists: np.ndarray, mids: np.ndarray) -> dict[str, Any]:
        mu, kappa = fit_vmf_3d(units)
        return {
            "mu": mu,
            "kappa": float(kappa),
            "dists": dists.astype(np.float64).copy(),
            "mid_offset": mids.mean(axis=0).astype(np.float64),
            "n": int(len(dists)),
        }

    def fit(
        self,
        train_tables: TrainTables,
        registration: dict[str, Any],
        mode: str,
        frame: str,
    ) -> None:
        self.mode = mode
        self.frame = frame

        # 1. Fit division distributions on confirmed post-t0 events
        ev = train_tables.events[
            (~train_tables.events["late_unconfirmed_2f"]) & (train_tables.events["t_div_min"] > 0.0)
        ].reset_index(drop=True)

        vecs = directed_sister_vectors_all(ev)
        dists = np.linalg.norm(vecs, axis=1)
        units = vecs / dists[:, None]

        m_pos = ev[["mother_end_ap", "mother_end_lr", "mother_end_dv"]].to_numpy(dtype=np.float64)
        d1_pos = ev[["d1_birth_ap", "d1_birth_lr", "d1_birth_dv"]].to_numpy(dtype=np.float64)
        d2_pos = ev[["d2_birth_ap", "d2_birth_lr", "d2_birth_dv"]].to_numpy(dtype=np.float64)
        mid_off = 0.5 * (d1_pos + d2_pos) - m_pos

        meta_map = (
            train_tables.cells[["cell", "founder", "generation"]]
            .drop_duplicates(subset=["cell"])
            .set_index("cell")
        )
        ev_founders: list[str] = []
        ev_gens: list[int] = []
        for mom in ev["mother"].astype(str).tolist():
            if mom in meta_map.index:
                f_val = meta_map.loc[mom, "founder"]
                ev_founders.append(str(f_val) if pd.notna(f_val) else "")
                ev_gens.append(int(meta_map.loc[mom, "generation"]))
            else:
                info = parse_cell_name(mom)
                ev_founders.append(info.founder)
                ev_gens.append(info.generation)

        ev_work = pd.DataFrame(
            {
                "idx": np.arange(len(ev), dtype=np.int64),
                "mother": ev["mother"].astype(str).to_numpy(),
                "founder": ev_founders,
                "generation": ev_gens,
                "letter_axis": ev["letter_axis"].astype(str).to_numpy(),
            }
        )

        self.mother_params = {}
        for mom, grp in ev_work.groupby("mother", sort=False):
            idxs = grp["idx"].to_numpy(dtype=np.int64)
            if len(idxs) >= MIN_SAMPLES_CELL_L2:
                self.mother_params[str(mom)] = self._fit_div_group(units[idxs], dists[idxs], mid_off[idxs])

        self.fga_div_params = {}
        for (f, g, ax), grp in ev_work.groupby(["founder", "generation", "letter_axis"], sort=False):
            idxs = grp["idx"].to_numpy(dtype=np.int64)
            self.fga_div_params[(str(f), int(g), str(ax))] = self._fit_div_group(units[idxs], dists[idxs], mid_off[idxs])

        self.fg_div_params = {}
        for (f, g), grp in ev_work.groupby(["founder", "generation"], sort=False):
            idxs = grp["idx"].to_numpy(dtype=np.int64)
            self.fg_div_params[(str(f), int(g))] = self._fit_div_group(units[idxs], dists[idxs], mid_off[idxs])

        self.gen_div_params = {}
        for g, grp in ev_work.groupby("generation", sort=False):
            idxs = grp["idx"].to_numpy(dtype=np.int64)
            self.gen_div_params[int(g)] = self._fit_div_group(units[idxs], dists[idxs], mid_off[idxs])

        self.global_div_params = self._fit_div_group(units, dists, mid_off)

        # 2. Fit per-cell mean chord velocity (and pooled fallbacks)
        t_sorted = train_tables.trajectories.sort_values(["embryo", "cell", "frame"], kind="mergesort")
        grouped = t_sorted.groupby(["embryo", "cell"], sort=False)
        first_df = grouped[["t_min", "ap", "lr", "dv"]].first()
        last_df = grouped[["t_min", "ap", "lr", "dv"]].last()
        dt_arr = (last_df["t_min"] - first_df["t_min"]).to_numpy(dtype=np.float64)
        valid = dt_arr > 1e-9
        vel_xyz = (
            last_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)[valid]
            - first_df[["ap", "lr", "dv"]].to_numpy(dtype=np.float64)[valid]
        ) / dt_arr[valid, None]

        valid_idx = first_df.index[valid]
        cells_v = [str(c) for _, c in valid_idx]
        founders_v: list[str] = []
        gens_v: list[int] = []
        for c in cells_v:
            if c in meta_map.index:
                fv = meta_map.loc[c, "founder"]
                founders_v.append(str(fv) if pd.notna(fv) else "")
                gens_v.append(int(meta_map.loc[c, "generation"]))
            else:
                info = parse_cell_name(c)
                founders_v.append(info.founder)
                gens_v.append(info.generation)

        vdf = pd.DataFrame(
            {
                "cell": cells_v,
                "founder": founders_v,
                "generation": gens_v,
                "vx": vel_xyz[:, 0],
                "vy": vel_xyz[:, 1],
                "vz": vel_xyz[:, 2],
            }
        )
        self.cell_vel = {}
        for c, grp in vdf.groupby("cell", sort=False):
            if len(grp) >= MIN_SAMPLES_CELL_L2:
                self.cell_vel[str(c)] = grp[["vx", "vy", "vz"]].mean().to_numpy(dtype=np.float64)

        self.fg_vel = {
            (str(f), int(g)): grp[["vx", "vy", "vz"]].mean().to_numpy(dtype=np.float64)
            for (f, g), grp in vdf.groupby(["founder", "generation"], sort=False)
        }
        self.gen_vel = {
            int(g): grp[["vx", "vy", "vz"]].mean().to_numpy(dtype=np.float64)
            for g, grp in vdf.groupby("generation", sort=False)
        }
        self.global_vel = vel_xyz.mean(axis=0) if len(vel_xyz) > 0 else np.zeros(3, dtype=np.float64)

    def _get_div_params(self, mother: str, founder: str, generation: int, letter_axis: str) -> dict[str, Any]:
        if mother in self.mother_params:
            return self.mother_params[mother]
        # Prefer pooled (founder, gen, letter_axis) when >= 5 samples, then (founder, gen), then gen
        p_fga = self.fga_div_params.get((founder, generation, letter_axis))
        if p_fga is not None and p_fga["n"] >= MIN_SAMPLES_CELL_L2:
            return p_fga
        p_fg = self.fg_div_params.get((founder, generation))
        if p_fg is not None:
            return p_fg
        if p_fga is not None:
            return p_fga
        p_g = self.gen_div_params.get(generation)
        if p_g is not None:
            return p_g
        return self.global_div_params

    def _get_vel(self, cell: str, founder: str, generation: int) -> np.ndarray:
        if cell in self.cell_vel:
            return self.cell_vel[cell]
        v = self.fg_vel.get((founder, generation))
        if v is not None:
            return v
        v = self.gen_vel.get(generation)
        if v is not None:
            return v
        return self.global_vel

    def start_b1(self, t0_state, t0_generations, M, seeds):
        raise TypeError("L2Generator is a B2 generator and has no causal B1 handler")

    def sample(
        self,
        test_inputs: TestInputs,
        M: int,
        seeds: list[int],
    ) -> pd.DataFrame:
        if not isinstance(test_inputs, B2TestInputs):
            raise TypeError("L2Generator requires B2TestInputs (B1 scoring maps B2 outputs via anonymous keys)")
        if len(seeds) != int(M):
            raise ValueError(f"Expected {M} seeds, got {len(seeds)}")

        max_eval_t = max((t for _, _, t, _ in test_inputs.eval_schedule), default=0.0)
        # Merge chronological timeline of divisions (priority 0) and eval queries (priority 1)
        timeline: list[tuple[float, int, Any]] = []
        for ev in test_inputs.lineage_events:
            if ev[0] <= max_eval_t + 1e-9:
                timeline.append((float(ev[0]), 0, ev))
        for q in test_inputs.eval_schedule:
            timeline.append((float(q[2]), 1, q))
        timeline.sort(key=lambda item: (item[0], item[1]))

        rows: list[tuple[int, str, float, float, float, float]] = []
        for m in range(int(M)):
            rng = np.random.default_rng(int(seeds[m]))
            # alive[cell] = (birth_pos, birth_t, vel)
            alive: dict[str, tuple[np.ndarray, float, np.ndarray]] = {}
            for c, p0 in test_inputs.t0_state.items():
                ls = test_inputs.cell_lifespans[c]
                v = self._get_vel(c, ls["founder"], ls["generation"])
                alive[c] = (p0.copy(), 0.0, v)

            for _, kind, payload in timeline:
                if kind == 0:
                    t_div, mom, d1, d2, l_axis = payload
                    bpos, bt, vel = alive[mom]
                    p_m = bpos + vel * (t_div - bt)
                    ls_m = test_inputs.cell_lifespans[mom]
                    params = self._get_div_params(mom, ls_m["founder"], ls_m["generation"], l_axis)

                    u = sample_vmf_3d(params["mu"], params["kappa"], rng, size=1)
                    dists = params["dists"]
                    d_val = float(dists[int(rng.integers(0, len(dists)))])
                    mid = p_m + params["mid_offset"]
                    p_pos = mid + 0.5 * d_val * u
                    p_neg = mid - 0.5 * d_val * u

                    if _positive_daughter_is_d1(d1, d2, l_axis):
                        p_d1, p_d2 = p_pos, p_neg
                    else:
                        p_d1, p_d2 = p_neg, p_pos

                    del alive[mom]
                    ls1 = test_inputs.cell_lifespans[d1]
                    ls2 = test_inputs.cell_lifespans[d2]
                    alive[d1] = (p_d1, t_div, self._get_vel(d1, ls1["founder"], ls1["generation"]))
                    alive[d2] = (p_d2, t_div, self._get_vel(d2, ls2["founder"], ls2["generation"]))
                else:
                    _, _, t_eval, active = payload
                    for c in active:
                        bpos, bt, vel = alive[c]
                        pos = bpos + vel * (t_eval - bt)
                        rows.append((m, c, float(t_eval), float(pos[0]), float(pos[1]), float(pos[2])))

        return pd.DataFrame(rows, columns=list(SAMPLE_COLUMNS))
