#!/usr/bin/env python3
"""100%-burn protocol economics, capped VRF anti-oligopoly, and persistent minority-silo IR/IC evaluation.

Reproduces Table VI and Supplementary Table S-V:
  1. 100%-burn sortition comparison (Top-n Reputation, Linear Stake, Capped VRF) at N in {64, 128}.
  2. Persistent minority-distribution honest silo slashing vs. Theorem 3 renewal prediction.
  3. Partial soft-exclusion reward remedy (gamma_soft in {0.0, 0.25, 0.50}) beyond 35% skew.
  4. Economic parameter sensitivity across worker bond, training cost, strike limit K, and burn fraction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gaugeguard.protocol_econ import EconSimConfig, run_economic_and_sortition_sim


def _run_multi(cfg_kwargs: Dict, policy: str = "capped_vrf", seeds: List[int] | None = None) -> Dict:
    if seeds is None:
        seeds = [42 + 100 * i for i in range(10)]
    runs = []
    for sd in seeds:
        cfg = EconSimConfig(**{**cfg_kwargs, "seed": sd})
        runs.append(run_economic_and_sortition_sim(cfg, committee_policy=policy))
    return {
        "policy": policy,
        "honest_gini_mean": round(float(np.mean([r["committee_gini_honest"] for r in runs])), 4),
        "honest_gini_std": round(float(np.std([r["committee_gini_honest"] for r in runs])), 4),
        "weight_gini_mean": round(float(np.mean([r["selection_weight_gini_honest"] for r in runs])), 4),
        "nakamoto_mean": round(float(np.mean([r["committee_nakamoto_honest_33pct"] for r in runs])), 1),
        "byz_seat_pct": round(float(np.mean([r["byzantine_seat_share"] for r in runs])) * 100.0, 3),
        "byz_capture_pct": round(float(np.mean([r["byzantine_capture_rate"] for r in runs])) * 100.0, 2),
        "max_conservation_err": float(np.max([r["credit_conservation_error"] for r in runs])),
        "profit_honest": round(float(np.mean([r["mean_net_profit_by_role"]["honest"] for r in runs])), 2),
        "profit_majority": round(float(np.mean([r["majority_honest_profit"] for r in runs])), 2),
        "profit_minority": round(float(np.mean([r["minority_honest_profit"] for r in runs])), 2),
        "profit_min_honest": round(float(np.mean([r["min_honest_profit"] for r in runs])), 2),
        "profit_byz": round(float(np.mean([r["mean_net_profit_by_role"]["byzantine_gap"] for r in runs])), 2),
        "profit_lazy": round(float(np.mean([r["mean_net_profit_by_role"]["lazy"] for r in runs])), 2),
        "profit_clone": round(float(np.mean([r["mean_net_profit_by_role"]["gauge_clone"] for r in runs])), 2),
        "honest_slashes_mean": round(float(np.mean([r["honest_slash_events"] for r in runs])), 1),
        "n_minority": int(runs[0]["n_minority"]),
        "minority_worker_rounds_mean": round(float(np.mean([r["minority_worker_rounds"] for r in runs])), 1),
        "minority_slashes_mean": round(float(np.mean([r["minority_slash_events"] for r in runs])), 2),
        "minority_slashes_per_silo_mean": round(float(np.mean([r["minority_slashes_per_silo"] for r in runs])), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GaugeGuard 100%-burn protocol economic simulations.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "protocol_economics.json")
    parser.add_argument("--num-rounds", type=int, default=1000)
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (200 rounds, 2 trials).")
    args = parser.parse_args()

    n_rounds = 200 if args.quick else args.num_rounds
    n_trials = 2 if args.quick else args.num_trials
    seeds = [42 + 100 * i for i in range(n_trials)]

    out: Dict[str, List[dict]] = {
        "burn100_cohort_aligned": [],
        "minority_silo_persistence": [],
        "soft_reward_remedy": [],
        "parameter_sensitivity": [],
    }

    print(f"=== 1. 100% Slash-Burn Sortition ({n_rounds} rounds, {n_trials} trials) ===", flush=True)
    for n_srv, m_w, n_c in [(64, 24, 7), (64, 16, 13), (128, 24, 7), (128, 16, 13)]:
        for pol in ["neuraledge_topn", "flock_linear_stake", "capped_vrf"]:
            base = dict(
                num_servers=n_srv,
                num_rounds=n_rounds,
                workers_per_round=m_w,
                committee_size=n_c,
                task_train_reward=5.0 * m_w,
                task_val_reward=20.0,
                slash_burn_frac=1.0,
                two_tier_slashing=True,
                honest_fpr_stage1_hard=0.002,
                honest_fpr_stage2_soft=0.048,
                soft_strike_limit=3,
                soft_slash_frac=0.5,
            )
            res = _run_multi(base, policy=pol, seeds=seeds)
            out["burn100_cohort_aligned"].append({"N": n_srv, "m": m_w, "n": n_c, **res})
            print(
                f"  N={n_srv:3d} m={m_w:2d} n={n_c:2d} {pol:18s}: seatGini={res['honest_gini_mean']:.4f} "
                f"wtGini={res['weight_gini_mean']:.4f} Nak={res['nakamoto_mean']:4.1f} "
                f"Cap={res['byz_capture_pct']:4.2f}% Hon={res['profit_honest']:+6.1f}",
                flush=True,
            )

    print("\n=== 2. Persistent Minority-Distribution Honest Silos (N=64, m=24, n=7) ===", flush=True)
    for min_fp in [0.15, 0.25, 0.35, 0.50]:
        for two_tier, k_lim in [(False, 1), (True, 3), (True, 4), (True, 5)]:
            base = dict(
                num_servers=64,
                num_rounds=n_rounds,
                workers_per_round=24,
                committee_size=7,
                task_train_reward=120.0,
                task_val_reward=20.0,
                slash_burn_frac=1.0,
                two_tier_slashing=two_tier,
                honest_fpr_stage1_hard=0.002,
                honest_fpr_stage2_soft=0.040,
                minority_silo_frac=0.15,
                minority_fp_soft_rate=min_fp,
                soft_strike_limit=k_lim,
                soft_slash_frac=0.5,
            )
            res = _run_multi(base, policy="capped_vrf", seeds=seeds)
            q_k = min_fp if not two_tier else ((1.0 - min_fp) * (min_fp ** k_lim)) / (1.0 - (min_fp ** k_lim))
            pred_cohort = round(res["minority_worker_rounds_mean"] * q_k, 2)
            pred_per_silo = round(pred_cohort / max(res["n_minority"], 1), 3)
            out["minority_silo_persistence"].append(
                {
                    "minority_fp": min_fp,
                    "two_tier": two_tier,
                    "K": k_lim,
                    "thm3_q_k": round(q_k, 6),
                    "thm3_pred_cohort_slashes": pred_cohort,
                    "thm3_pred_per_silo_slashes": pred_per_silo,
                    **res,
                }
            )
            print(
                f"  minFP={min_fp:.2f} 2tier={str(two_tier):5s} K={k_lim}: MinSilo={res['profit_minority']:+6.1f} "
                f"SimPerSilo={res['minority_slashes_per_silo_mean']:5.2f} (Thm3={pred_per_silo:5.2f})",
                flush=True,
            )

    print("\n=== 3. Partial Soft-Exclusion Reward Sweep (N=64, m=24, n=7, K=5) ===", flush=True)
    for min_fp in [0.35, 0.50]:
        for s_rew in [0.0, 0.25, 0.50]:
            base = dict(
                num_servers=64,
                num_rounds=n_rounds,
                workers_per_round=24,
                committee_size=7,
                task_train_reward=120.0,
                task_val_reward=20.0,
                slash_burn_frac=1.0,
                two_tier_slashing=True,
                honest_fpr_stage1_hard=0.002,
                honest_fpr_stage2_soft=0.040,
                minority_silo_frac=0.15,
                minority_fp_soft_rate=min_fp,
                soft_strike_limit=5,
                soft_slash_frac=0.5,
                soft_reward_frac=s_rew,
            )
            res = _run_multi(base, policy="capped_vrf", seeds=seeds)
            out["soft_reward_remedy"].append({"minority_fp": min_fp, "soft_reward_frac": s_rew, "K": 5, **res})
            print(
                f"  minFP={min_fp:.2f} softRew={s_rew:.2f}: MinSilo={res['profit_minority']:+6.1f} "
                f"Lazy={res['profit_lazy']:+6.1f}",
                flush=True,
            )

    print("\n=== 4. Parameter Sensitivity Sweep (N=64, m=24, n=7, beta=1.0) ===", flush=True)
    sens_grid = [
        ("bond_20", dict(worker_bond=20.0)),
        ("bond_35_default", dict(worker_bond=35.0)),
        ("bond_50", dict(worker_bond=50.0)),
        ("cost_2.0", dict(honest_train_cost=2.0)),
        ("cost_5.0", dict(honest_train_cost=5.0)),
        ("K_2", dict(soft_strike_limit=2)),
        ("K_4", dict(soft_strike_limit=4)),
        ("K_5", dict(soft_strike_limit=5)),
        ("soft_slash_0.25", dict(soft_slash_frac=0.25)),
        ("burn_0.5_legacy", dict(slash_burn_frac=0.50)),
    ]
    for tag, overrides in sens_grid:
        base = dict(
            num_servers=64,
            num_rounds=n_rounds,
            workers_per_round=24,
            committee_size=7,
            task_train_reward=120.0,
            task_val_reward=20.0,
            slash_burn_frac=1.0,
            two_tier_slashing=True,
            honest_fpr_stage1_hard=0.002,
            honest_fpr_stage2_soft=0.050,
            minority_silo_frac=0.15,
            minority_fp_soft_rate=0.25,
            soft_strike_limit=3,
            soft_slash_frac=0.50,
        )
        base.update(overrides)
        res = _run_multi(base, policy="capped_vrf", seeds=seeds)
        out["parameter_sensitivity"].append({"setting": tag, **overrides, **res})
        print(
            f"  {tag:18s}: Maj={res['profit_majority']:+6.1f} MinSilo={res['profit_minority']:+6.1f} "
            f"Lazy={res['profit_lazy']:+6.1f} Gini={res['honest_gini_mean']:.4f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {args.output}", flush=True)


if __name__ == "__main__":
    main()
