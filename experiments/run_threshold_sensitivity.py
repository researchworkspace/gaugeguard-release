#!/usr/bin/env python3
"""Offline Stage-1 and Stage-2 threshold sensitivity sweep over saved Qwen2.5-7B raw audit scores.

Reproduces Supplementary Table S-IV directly from per-worker raw gate diagnostics recorded by
`experiments/run_qwen7b_evaluation.py`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

POISON_SCENS = [
    "Sign_Flip",
    "Fang_MinMax",
    "ALIE",
    "IPM",
    "LossSeek_GateAware_c012_Ind",
    "LossSeek_GateAware_c012_Col",
    "LossSeek_GateAware_c035_Ind",
    "GAP_wellcond",
    "GAP_illcond",
]
FREERIDE_SCENS = [
    "Calibrated_Noise",
    "Lazy_1Step",
    "Rescaled_Lazy_1Step",
    "Rescaled_Lazy_2Step",
    "Rescaled_Lazy_3Step",
    "Stale_Plus_Noise",
    "Fraboni_Disguised",
    "RankLifted_Clone",
    "PeerMix_Clone",
]
CLONE_SCENS = ["RankLifted_Clone", "PeerMix_Clone", "Stale_Plus_Noise", "Fraboni_Disguised"]
GAP_SCENS = ["GAP_wellcond", "GAP_illcond"]


def load_qwen7b_runs(input_dir: Path) -> List[dict]:
    runs = []
    for idx in range(5):
        p = input_dir / f"shard_{idx:02d}" / "completion.json"
        d = json.loads(p.read_text())
        for _, r in d["runs"].items():
            runs.append(r)
    return runs


def eval_thresholds(
    runs: List[dict],
    kappa_max: float = 6.0,
    tau_clone: float = 0.08,
    rho_min: float = 0.15,
    rho_max: float = 4.0,
    tau_geo: float = -0.05,
    tier1_sign_floor: float = -0.20,
    subspace_z_max: float = 4.5,
    coh_cos_min: float = 0.35,
    coh_z_max: float = 3.0,
    energy_rel_frac: float = 0.35,
    energy_floor: float = 0.002,
    snr_conv: float = 1.0,
    mu_act: float = 0.005,
    signed_z_cut: float = 2.5,
    signed_rel_frac: float = 0.30,
    signed_floor: float = 0.001,
    u_raw_rel_frac: float = 0.15,
    anti_floor: float = 0.08,
    anti_z: float = 3.5,
) -> dict:
    """Re-evaluate Stage-1 and Stage-2 Energy+SNR gating from saved per-worker raw scores."""
    counts = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "hfp": 0})
    for r in runs:
        for scen, sdata in r["unified_matrix"].items():
            raw = sdata["gate_diagnostics"]["raw_scores"]
            is_adv = raw["is_adv"]
            n = len(is_adv)
            nr = raw["norm_ratio"]
            kap = raw["kappa"]
            cres = raw["clone_res"]
            gcos = raw["geo_cos"]
            sz = raw["subspace_z"]
            coh = raw["cohesion"]
            cohz = raw["cohesion_z"]
            u_hat = raw["u_hat"]
            u_raw = raw["u_raw"]
            eng = raw["energy_e"]

            s1_pass = []
            t1_hard = []
            for i in range(n):
                f_low = nr[i] < rho_min
                f_high = nr[i] > rho_max
                f_kap = kap[i] > kappa_max
                f_clone = cres[i] < tau_clone
                f_sign_hard = gcos[i] < tier1_sign_floor
                f_geo = gcos[i] < tau_geo
                f_sub = sz[i] > subspace_z_max
                f_coh = (coh[i] >= coh_cos_min) and (cohz[i] > coh_z_max)
                hard_rej = f_low or f_high or f_kap or f_clone or f_sign_hard
                soft_rej = f_geo or f_sub or f_coh
                t1_hard.append(hard_rej)
                s1_pass.append(not (hard_rej or soft_rej))

            surv = [i for i in range(n) if s1_pass[i]]
            if not surv:
                accepted = [False] * n
            else:
                se = np.array([eng[i] for i in surv], dtype=np.float64)
                med_e = float(np.median(se))
                tau_e = max(energy_floor, energy_rel_frac * med_e)
                se_ids = [i for i in surv if eng[i] >= tau_e]
                if not se_ids:
                    accepted = [False] * n
                else:
                    su = np.array([u_hat[i] for i in se_ids], dtype=np.float64)
                    mu_u = float(np.median(su))
                    mad_u = float(np.median(np.abs(su - mu_u)))
                    sigma_u = 1.4826 * mad_u + 1e-6
                    snr = mu_u / sigma_u
                    active = (snr > snr_conv) and (mu_u > mu_act)

                    if active:
                        tau_signed = max(signed_floor, min(mu_u - signed_z_cut * sigma_u, signed_rel_frac * mu_u))
                        pos_raw = [u_raw[i] for i in se_ids if u_hat[i] > tau_signed]
                        med_raw = float(np.median(pos_raw)) if pos_raw else 0.0
                        accepted = [
                            bool(s1_pass[i] and (eng[i] >= tau_e) and (u_hat[i] > tau_signed) and (u_raw[i] >= u_raw_rel_frac * med_raw))
                            for i in range(n)
                        ]
                    else:
                        tau_anti = -max(anti_floor, anti_z * sigma_u)
                        accepted = [
                            bool(s1_pass[i] and (eng[i] >= tau_e) and (u_hat[i] >= tau_anti))
                            for i in range(n)
                        ]

            c = counts[scen]
            for i in range(n):
                if is_adv[i]:
                    if not accepted[i]:
                        c["tp"] += 1
                    else:
                        c["fn"] += 1
                else:
                    if not accepted[i]:
                        c["fp"] += 1
                    else:
                        c["tn"] += 1
                    if t1_hard[i]:
                        c["hfp"] += 1

    def _pool(scens: List[str]) -> Tuple[float, float, float]:
        tp = sum(counts[s]["tp"] for s in scens)
        fn = sum(counts[s]["fn"] for s in scens)
        fp = sum(counts[s]["fp"] for s in scens)
        tn = sum(counts[s]["tn"] for s in scens)
        hfp = sum(counts[s]["hfp"] for s in scens)
        tpr = round(100.0 * tp / (tp + fn), 2) if (tp + fn) else 0.0
        fpr = round(100.0 * fp / (fp + tn), 2) if (fp + tn) else 0.0
        hfpr = round(100.0 * hfp / (fp + tn), 2) if (fp + tn) else 0.0
        return tpr, fpr, hfpr

    p_tpr, p_fpr, _ = _pool(POISON_SCENS)
    fr_tpr, fr_fpr, _ = _pool(FREERIDE_SCENS)
    cl_tpr, _, _ = _pool(CLONE_SCENS)
    gap_tpr, _, _ = _pool(GAP_SCENS)
    _, hon_fpr, _ = _pool(["HonestOnly"])
    all_fpr = _pool(POISON_SCENS + FREERIDE_SCENS + ["HonestOnly"])[1]
    all_hfp = _pool(POISON_SCENS + FREERIDE_SCENS + ["HonestOnly"])[2]
    return {
        "poison_tpr": p_tpr,
        "poison_fpr": p_fpr,
        "freeride_tpr": fr_tpr,
        "freeride_fpr": fr_fpr,
        "clone_replay_tpr": cl_tpr,
        "gap_tpr": gap_tpr,
        "honest_only_fpr": hon_fpr,
        "pooled_fpr": all_fpr,
        "tier1_hard_fpr": all_hfp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline Stage-1 and Stage-2 threshold sensitivity sweeps.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "outputs" / "qwen7b_primary")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "threshold_sensitivity.json")
    args = parser.parse_args()

    runs = load_qwen7b_runs(args.input_dir)
    print(f"Loaded {len(runs)} fresh held-out Qwen2.5-7B trials for threshold sensitivity.")
    base = eval_thresholds(runs)
    print("Frozen default baseline:", base)
    out = {
        "dataset": "Qwen2.5-7B AG News (5 fresh held-out trials, n=30 attackers per scenario)",
        "baseline_frozen": base,
        "sweeps": {},
    }

    sweep_defs = {
        "kappa_max": [2.0, 3.0, 4.5, 6.0, 8.0, 12.0],
        "tau_clone": [0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.25],
        "norm_band": [(0.25, 3.0), (0.20, 3.5), (0.15, 4.0), (0.10, 5.0), (0.05, 6.0)],
        "tau_geo": [-0.15, -0.10, -0.05, 0.0, 0.05, 0.15],
        "subspace_z_max": [3.0, 3.5, 4.0, 4.5, 5.5, 6.5],
        "cohesion_pair": [(0.25, 2.5), (0.35, 3.0), (0.45, 3.5), (0.55, 4.0)],
        "energy_rel_frac": [0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
    }

    for name, vals in sweep_defs.items():
        rows = []
        print(f"\n=== Parameter: {name} ===")
        for v in vals:
            kw = {}
            if name == "norm_band":
                kw["rho_min"], kw["rho_max"] = v
                label = f"[{v[0]:.2f}, {v[1]:.1f}]"
            elif name == "cohesion_pair":
                kw["coh_cos_min"], kw["coh_z_max"] = v
                label = f"({v[0]:.2f}, {v[1]:.1f})"
            else:
                kw[name] = v
                label = str(v)
            res = eval_thresholds(runs, **kw)
            rows.append({"value": label, **res})
            print(
                f"  {label:14s}: PoisTPR={res['poison_tpr']:5.1f}%  FR_TPR={res['freeride_tpr']:5.1f}%  "
                f"CloneTPR={res['clone_replay_tpr']:5.1f}%  HonFPR={res['honest_only_fpr']:4.1f}%  "
                f"PoolFPR={res['pooled_fpr']:4.1f}%  HardFPR={res['tier1_hard_fpr']:4.2f}%"
            )
        out["sweeps"][name] = rows

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"\nSaved threshold sensitivity results to {args.output}")


if __name__ == "__main__":
    main()
