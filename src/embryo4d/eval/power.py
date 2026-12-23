"""T6: Joint 4-endpoint + Holm-Bonferroni empirical shift power simulation."""

from __future__ import annotations

from typing import Any

import numpy as np

from embryo4d.eval.stats import exact_wilcoxon_signed_rank, holm_bonferroni


def _endpoint_power_curve_single_scale(
    centered_diffs: dict[str, np.ndarray],
    directions: dict[str, str],
    target_endpoint: str,
    shift_values: np.ndarray,
    other_shifts: dict[str, float],
    n_sims: int,
    alpha: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Simulate full 4-endpoint + Holm power while shifting `target_endpoint` over `shift_values`.

    Resamples the same 17 embryo indices jointly across all 4 endpoints to preserve cross-endpoint
    embryo correlation.
    """
    ep_names = list(centered_diffs.keys())
    n_emb = int(len(next(iter(centered_diffs.values()))))
    rng = np.random.default_rng(int(seed))
    boot_indices = rng.integers(0, n_emb, size=(int(n_sims), n_emb))

    # Pre-simulate raw Wilcoxon p-values for the OTHER 3 endpoints (they stay fixed across target shift sweep)
    other_p: dict[str, np.ndarray] = {}
    for ep in ep_names:
        if ep == target_endpoint:
            continue
        arr = centered_diffs[ep]
        sh = float(other_shifts.get(ep, 0.0))
        alt = directions[ep]
        p_vec = np.empty(n_sims, dtype=np.float64)
        for b in range(n_sims):
            sample = arr[boot_indices[b]] + sh
            p_vec[b] = exact_wilcoxon_signed_rank(sample, alternative=alt).p_value
        other_p[ep] = p_vec

    target_arr = centered_diffs[target_endpoint]
    target_alt = directions[target_endpoint]
    results: list[dict[str, Any]] = []

    for sh in shift_values:
        sh_f = float(sh)
        n_rej_holm = 0
        n_rej_step1 = 0
        same_dir_counts = np.empty(n_sims, dtype=np.int64)
        zero_fracs = np.empty(n_sims, dtype=np.float64)

        for b in range(n_sims):
            sample = target_arr[boot_indices[b]] + sh_f
            res = exact_wilcoxon_signed_rank(sample, alternative=target_alt)
            same_dir = res.n_neg if target_alt == "less" else res.n_pos
            same_dir_counts[b] = same_dir
            zero_fracs[b] = res.n_zeros / float(res.n_total)

            if res.p_value <= alpha / len(ep_names):
                n_rej_step1 += 1

            p_dict = {ep: float(other_p[ep][b]) for ep in other_p}
            p_dict[target_endpoint] = res.p_value
            hm = holm_bonferroni(p_dict, alpha=alpha)
            if hm["rejected"][target_endpoint]:
                n_rej_holm += 1

        power_holm = n_rej_holm / float(n_sims)
        power_step1 = n_rej_step1 / float(n_sims)
        mc_se_holm = float(np.sqrt(power_holm * (1.0 - power_holm) / float(n_sims)))
        mc_se_step1 = float(np.sqrt(power_step1 * (1.0 - power_step1) / float(n_sims)))

        results.append(
            {
                "shift": sh_f,
                "power_holm": float(power_holm),
                "mc_se_holm": mc_se_holm,
                "power_step1_bonf": float(power_step1),
                "mc_se_step1": mc_se_step1,
                "mean_same_direction_embryos": float(np.mean(same_dir_counts)),
                "median_same_direction_embryos": float(np.median(same_dir_counts)),
                "mean_zero_diff_frac": float(np.mean(zero_fracs)),
            }
        )
    return results


def _interpolate_mde(curve: list[dict[str, Any]], key: str = "power_holm", target_power: float = 0.80) -> dict[str, Any]:
    """Linearly interpolate the minimum shift magnitude achieving `target_power`."""
    # Curve is ordered by increasing effect magnitude |shift|
    for idx, pt in enumerate(curve):
        if pt[key] >= target_power:
            if idx == 0:
                return {
                    "shift_80pct": float(pt["shift"]),
                    "abs_shift_80pct": float(abs(pt["shift"])),
                    "mean_same_dir_at_80pct": float(pt["mean_same_direction_embryos"]),
                    "mc_se_at_80pct": float(pt["mc_se_holm"]),
                    "reached": True,
                }
            prev = curve[idx - 1]
            p0, p1 = float(prev[key]), float(pt[key])
            frac = (target_power - p0) / (p1 - p0) if p1 > p0 else 0.0
            sh = float(prev["shift"]) + frac * (float(pt["shift"]) - float(prev["shift"]))
            sd_emb = float(prev["mean_same_direction_embryos"]) + frac * (
                float(pt["mean_same_direction_embryos"]) - float(prev["mean_same_direction_embryos"])
            )
            return {
                "shift_80pct": float(sh),
                "abs_shift_80pct": float(abs(sh)),
                "mean_same_dir_at_80pct": float(sd_emb),
                "mc_se_at_80pct": float(pt["mc_se_holm"]),
                "reached": True,
            }
    return {
        "shift_80pct": float("nan"),
        "abs_shift_80pct": float("nan"),
        "mean_same_dir_at_80pct": float("nan"),
        "mc_se_at_80pct": float(curve[-1]["mc_se_holm"]) if curve else float("nan"),
        "reached": False,
    }


def run_t6_power_simulation(
    emp_diffs_primary_scale: dict[str, np.ndarray],
    emp_diffs_l2_scale: dict[str, np.ndarray],
    directions: dict[str, str],
    n_sims: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Run full T6 joint 4-endpoint + Holm empirical shift power estimation.

    Spec v1.0 T6:
      - Primary scale contrasts:
          * P1: L0 vs R (on d_e = Delta(e) - 0.25, centered to H0 boundary 0)
          * P2: L2_pooled vs Ancestor
          * P3, P4: R vs L0
      - Secondary (L2) scale for MDE interval:
          * P3, P4: L2 vs L0 (P1/P2 same empirical scale)
      - Simulates BOTH:
          (a) Joint realistic Holm scenario (all 4 endpoints at moderate/observed alternative shifts -> full Holm step-down);
          (b) Conservative Holm scenario (other 3 endpoints at H0 = 0 -> effectively testing Holm step 1 at alpha/4,
              still running full 4-endpoint Holm procedure).
      - Also reports joint all-4-rejected power when all 4 endpoints share standardized effect `d * SD`.
    """
    ep_names = ["P1", "P2", "P3", "P4"]

    def _run_for_scale(diffs_map: dict[str, np.ndarray], scale_seed: int) -> dict[str, Any]:
        centered: dict[str, np.ndarray] = {}
        obs_stats: dict[str, dict[str, float]] = {}
        for ep in ep_names:
            arr = np.asarray(diffs_map[ep], dtype=np.float64).ravel()
            sd = float(np.std(arr, ddof=1))
            mean = float(np.mean(arr))
            centered[ep] = arr - mean
            obs_stats[ep] = {
                "mean": mean,
                "median": float(np.median(arr)),
                "sd": sd,
                "cohen_d": float((-mean if directions[ep] == "less" else mean) / sd) if sd > 0 else float("nan"),
                "zero_frac": float(np.mean(arr == 0.0)),
            }

        # Standardized effect grid d in [0.0, 0.2, ..., 2.0]
        d_grid = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0], dtype=np.float64)

        per_ep_conservative: dict[str, Any] = {}
        per_ep_joint_alt: dict[str, Any] = {}

        # Observed shifts for the other endpoints in the joint-alternative Holm scenario
        obs_shifts_dict = {ep: obs_stats[ep]["mean"] for ep in ep_names}
        zero_shifts_dict = {ep: 0.0 for ep in ep_names}

        for idx, ep in enumerate(ep_names):
            sd = obs_stats[ep]["sd"]
            sign = -1.0 if directions[ep] == "less" else 1.0
            shifts = sign * d_grid * max(sd, 1e-9)

            curve_cons = _endpoint_power_curve_single_scale(
                centered_diffs=centered,
                directions=directions,
                target_endpoint=ep,
                shift_values=shifts,
                other_shifts=zero_shifts_dict,
                n_sims=n_sims,
                alpha=alpha,
                seed=scale_seed + 10 * idx,
            )
            mde_cons = _interpolate_mde(curve_cons, key="power_holm", target_power=0.80)
            mde_cons["cohen_d_80pct"] = float(mde_cons["abs_shift_80pct"] / sd) if sd > 0 else float("nan")
            per_ep_conservative[ep] = {"mde": mde_cons, "curve": curve_cons}

            curve_joint = _endpoint_power_curve_single_scale(
                centered_diffs=centered,
                directions=directions,
                target_endpoint=ep,
                shift_values=shifts,
                other_shifts=obs_shifts_dict,
                n_sims=n_sims,
                alpha=alpha,
                seed=scale_seed + 10 * idx + 1,
            )
            mde_joint = _interpolate_mde(curve_joint, key="power_holm", target_power=0.80)
            mde_joint["cohen_d_80pct"] = float(mde_joint["abs_shift_80pct"] / sd) if sd > 0 else float("nan")
            per_ep_joint_alt[ep] = {"mde": mde_joint, "curve": curve_joint}

        # Simultaneous equal-d sweep across all 4 endpoints under full Holm
        rng = np.random.default_rng(scale_seed + 999)
        n_emb = int(len(centered["P1"]))
        boot_idx = rng.integers(0, n_emb, size=(int(n_sims), n_emb))
        simultaneous_holm: list[dict[str, Any]] = []
        for d_val in [0.5, 0.7, 0.8, 0.85, 0.9, 1.0, 1.2]:
            rej_counts = {ep: 0 for ep in ep_names}
            all4_rej = 0
            for b in range(n_sims):
                p_dict = {}
                for ep in ep_names:
                    sign = -1.0 if directions[ep] == "less" else 1.0
                    sh = sign * float(d_val) * max(obs_stats[ep]["sd"], 1e-9)
                    sample = centered[ep][boot_idx[b]] + sh
                    p_dict[ep] = exact_wilcoxon_signed_rank(sample, alternative=directions[ep]).p_value
                hm = holm_bonferroni(p_dict, alpha=alpha)
                for ep in ep_names:
                    if hm["rejected"][ep]:
                        rej_counts[ep] += 1
                if all(hm["rejected"].values()):
                    all4_rej += 1
            p_all4 = all4_rej / float(n_sims)
            simultaneous_holm.append(
                {
                    "cohen_d": float(d_val),
                    "power_per_endpoint": {ep: rej_counts[ep] / float(n_sims) for ep in ep_names},
                    "power_all_4_simultaneous": float(p_all4),
                    "mc_se_all_4": float(np.sqrt(p_all4 * (1.0 - p_all4) / float(n_sims))),
                }
            )

        return {
            "observed_baseline_diffs": obs_stats,
            "holm_conservative_other_null": per_ep_conservative,
            "holm_with_other_at_baseline_alt": per_ep_joint_alt,
            "simultaneous_equal_d_holm": simultaneous_holm,
        }

    res_r_scale = _run_for_scale(emp_diffs_primary_scale, seed)
    res_l2_scale = _run_for_scale(emp_diffs_l2_scale, seed + 10000)

    # MDE interval combining SD(R - L0) and SD(L2 - L0) scales
    mde_intervals: dict[str, dict[str, Any]] = {}
    for ep in ep_names:
        m_r_cons = res_r_scale["holm_conservative_other_null"][ep]["mde"]
        m_l2_cons = res_l2_scale["holm_conservative_other_null"][ep]["mde"]
        m_r_jnt = res_r_scale["holm_with_other_at_baseline_alt"][ep]["mde"]
        m_l2_jnt = res_l2_scale["holm_with_other_at_baseline_alt"][ep]["mde"]
        abs_vals_cons = [v for v in (m_r_cons["abs_shift_80pct"], m_l2_cons["abs_shift_80pct"]) if np.isfinite(v)]
        abs_vals_jnt = [v for v in (m_r_jnt["abs_shift_80pct"], m_l2_jnt["abs_shift_80pct"]) if np.isfinite(v)]
        mde_intervals[ep] = {
            "r_scale_mde_80pct_conservative": m_r_cons["abs_shift_80pct"],
            "l2_scale_mde_80pct_conservative": m_l2_cons["abs_shift_80pct"],
            "mde_interval_conservative": [min(abs_vals_cons), max(abs_vals_cons)] if abs_vals_cons else [float("nan"), float("nan")],
            "r_scale_mde_80pct_joint_alt": m_r_jnt["abs_shift_80pct"],
            "l2_scale_mde_80pct_joint_alt": m_l2_jnt["abs_shift_80pct"],
            "mde_interval_joint_alt": [min(abs_vals_jnt), max(abs_vals_jnt)] if abs_vals_jnt else [float("nan"), float("nan")],
            "mean_same_dir_embryos_80pct_conservative": m_r_cons["mean_same_dir_at_80pct"],
            "mean_same_dir_embryos_80pct_joint_alt": m_r_jnt["mean_same_dir_at_80pct"],
        }

    return {
        "n_sims": int(n_sims),
        "alpha": float(alpha),
        "seed": int(seed),
        "r_vs_l0_scale": res_r_scale,
        "l2_vs_l0_scale": res_l2_scale,
        "mde_intervals": mde_intervals,
    }
