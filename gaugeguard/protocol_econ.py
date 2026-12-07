"""500-round multi-provider economic IC/IR & anti-oligopoly capped VRF sortition simulator (Gate G4)."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def gini_coefficient(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    if np.all(x == 0):
        return 0.0
    x = np.sort(np.maximum(x, 0.0))
    n = len(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x)) / (n * np.sum(x)) - (n + 1.0) / n)


def nakamoto_coefficient(shares: np.ndarray, threshold: float = 0.3334) -> int:
    """Minimum number of top nodes controlling >= threshold (e.g., 1/3 BFT safety) of committee seats."""
    x = np.sort(np.asarray(shares, dtype=np.float64))[::-1]
    total = float(np.sum(x))
    if total <= 0:
        return 0
    cumsum = np.cumsum(x) / total
    return int(np.searchsorted(cumsum, threshold) + 1)


def _selection_weight(rep_v: float, cfg: "EconSimConfig") -> float:
    """Capped sublinear selection weight w = min(max(R, R_min)^gamma, R_max), Eq. (1)."""
    return min(max(float(rep_v), cfg.rep_floor) ** cfg.rep_gamma, cfg.rep_cap)


@dataclass
class EconSimConfig:
    num_servers: int = 64
    num_rounds: int = 500
    workers_per_round: int = 16
    committee_size: int = 13
    byzantine_frac: float = 0.20  # 13 of 64
    lazy_frac: float = 0.10       # 6 of 64
    clone_frac: float = 0.10      # 6 of 64
    initial_credits: float = 200.0
    task_train_reward: float = 80.0
    task_val_reward: float = 20.0
    worker_bond: float = 35.0
    honest_train_cost: float = 3.5
    lazy_train_cost: float = 0.35
    slash_burn_frac: float = 1.0  # 100% burn eliminates validator false-accusation incentive!
    rep_ema_lambda: float = 0.15
    rep_gamma: float = 0.50
    rep_cap: float = 2.0  # R_max: cap on the sublinear selection weight, Eq. (1)
    rep_floor: float = 0.20  # Strict positive floor R_min > 0 ensures bounded selection-weight ratio
    p_det_byz: float = 0.96
    p_det_clone: float = 0.99
    p_det_lazy: float = 0.92
    honest_fpr_stage1_hard: float = 0.0
    honest_fpr_stage2_soft: float = 0.0
    minority_silo_frac: float = 0.0  # Fraction of honest silos with persistently elevated non-IID soft FPR
    minority_fp_soft_rate: float = 0.0  # Per-round soft FPR for persistent minority-distribution honest silos
    two_tier_slashing: bool = False
    soft_strike_limit: int = 3
    soft_slash_frac: float = 0.50
    soft_reward_frac: float = 0.0  # Partial reward share on Tier-2 soft exclusion (0.0 = default full withhold)
    seed: int = 42


def run_economic_and_sortition_sim(
    cfg: EconSimConfig,
    committee_policy: str = "capped_vrf",  # 'capped_vrf' | 'neuraledge_topn' | 'flock_linear_stake'
) -> Dict[str, object]:
    """Simulate 500 collaborative rounds comparing committee policies and agent strategies.

    Uses real Ed25519 signatures over round beacons for cryptographic VRF-style sortition timing.
    """
    rng = np.random.default_rng(cfg.seed)
    N = cfg.num_servers

    # Assign server types: honest, byzantine_gap, lazy_free_rider, gauge_clone
    n_byz = int(round(N * cfg.byzantine_frac))
    n_lazy = int(round(N * cfg.lazy_frac))
    n_clone = int(round(N * cfg.clone_frac))
    n_honest = N - n_byz - n_lazy - n_clone

    roles = (
        ["honest"] * n_honest
        + ["byzantine_gap"] * n_byz
        + ["lazy"] * n_lazy
        + ["gauge_clone"] * n_clone
    )

    # Heterogeneous initial resources/wealth (realistic multi-provider skew: top 20% have 3x initial credits/capacity)
    credits = np.full(N, cfg.initial_credits, dtype=np.float64)
    credits[: N // 5] *= 3.0
    initial_total_credits = float(np.sum(credits))
    burned_total = 0.0

    # Assign persistent per-silo soft FP rates (modeling minority-distribution honest silos!)
    n_minority = int(round(n_honest * cfg.minority_silo_frac)) if cfg.minority_silo_frac > 0 else 0
    silo_fp_soft = np.zeros(N, dtype=np.float64)
    for i in range(n_honest):
        if i < n_minority:
            silo_fp_soft[i] = cfg.minority_fp_soft_rate
        else:
            silo_fp_soft[i] = cfg.honest_fpr_stage2_soft

    # Reputation initialized uniformly at 1.0
    rep = np.ones(N, dtype=np.float64)
    soft_strikes = np.zeros(N, dtype=np.int64)
    net_profit = np.zeros(N, dtype=np.float64)
    committee_counts = np.zeros(N, dtype=np.int64)
    weight_snapshots: List[float] = []
    byz_committee_captures = 0
    total_slash_events = 0
    honest_slash_events = 0
    minority_slash_events = 0
    minority_worker_rounds = 0
    minority_soft_exclusions = 0

    # Generate real Ed25519 keys for authentic cryptographic VRF sortition microbenchmark
    # Keys are derived from the seed so that a seed reproduces the same VRF tickets and committees.
    priv_keys = [
        Ed25519PrivateKey.from_private_bytes(hashlib.sha256(f"vrf-key:{cfg.seed}:{i}".encode()).digest())
        for i in range(N)
    ]
    vrf_eval_times_ms: List[float] = []

    for r_idx in range(cfg.num_rounds):
        beacon = hashlib.sha256(f"round:{r_idx}:{cfg.seed}".encode()).digest()

        # Choose publisher among solvent nodes
        solvent = np.where(credits >= (cfg.task_train_reward + cfg.task_val_reward))[0]
        if len(solvent) == 0:
            break
        pub = int(rng.choice(solvent))
        escrow = cfg.task_train_reward + cfg.task_val_reward
        credits[pub] -= escrow

        # Select m workers from remaining solvent nodes
        eligible_workers = [i for i in range(N) if i != pub and credits[i] >= cfg.worker_bond]
        m = min(cfg.workers_per_round, len(eligible_workers))
        workers = list(rng.choice(eligible_workers, size=m, replace=False))
        worker_set = set(workers)

        # Committee election from non-worker nodes
        candidates = [i for i in range(N) if i not in worker_set and i != pub]
        n_comm = min(cfg.committee_size, len(candidates))

        t0 = time.perf_counter()
        if committee_policy == "neuraledge_topn":
            # Deterministic top-n highest reputation (publicly predictable oligopoly!)
            ranked = sorted(candidates, key=lambda idx: (-rep[idx], idx))
            committee = ranked[:n_comm]
        elif committee_policy == "flock_linear_stake":
            # Linear stake-weighted selection (wealth plutocracy!)
            stakes = np.maximum(credits[candidates], 1.0)
            probs = stakes / np.sum(stakes)
            committee = list(rng.choice(candidates, size=n_comm, replace=False, p=probs))
        elif committee_policy == "capped_vrf":
            # Capped sublinear reputation-weighted VRF sortition, Eq. (1) of the paper:
            # nodes below R_probation (0.65) are quarantined from validator duty, and eligible nodes
            # draw with weight w = min(max(R, R_min)^gamma, R_max).
            r_probation = 0.65
            eligible_comm = [idx for idx in candidates if rep[idx] >= r_probation]
            if len(eligible_comm) < n_comm:
                eligible_comm = candidates
            scored: List[Tuple[float, int]] = []
            for idx in eligible_comm:
                sig = priv_keys[idx].sign(beacon)
                h_val = int.from_bytes(hashlib.sha256(sig).digest()[:8], "big") / float(1 << 64)
                w_i = _selection_weight(rep[idx], cfg)
                u = max(h_val, 1e-12)
                key = -np.log(u) / w_i
                scored.append((key, idx))
            scored.sort(key=lambda x: x[0])
            committee = [idx for _, idx in scored[:n_comm]]
        else:
            raise ValueError(f"Unknown committee_policy: {committee_policy}")
        vrf_eval_times_ms.append((time.perf_counter() - t0) * 1000.0)

        for c_id in committee:
            committee_counts[c_id] += 1

        byz_in_comm = sum(1 for c_id in committee if roles[c_id] == "byzantine_gap")
        if byz_in_comm >= (n_comm / 3.0):
            byz_committee_captures += 1

        # Simulate dual-audit detection outcomes per worker
        accepted_workers: List[int] = []
        soft_excluded_workers: List[int] = []
        slashed_pool = 0.0
        for w_id in workers:
            role = roles[w_id]
            if role == "honest":
                net_profit[w_id] -= cfg.honest_train_cost
                if w_id < n_minority:
                    minority_worker_rounds += 1
                u_fp = rng.random()
                if u_fp < cfg.honest_fpr_stage1_hard:
                    # Tier-1 hard forensic false positive -> bond slashed
                    credits[w_id] -= cfg.worker_bond
                    net_profit[w_id] -= cfg.worker_bond
                    burned = cfg.worker_bond * cfg.slash_burn_frac
                    burned_total += burned
                    slashed_pool += cfg.worker_bond - burned
                    rep[w_id] *= 0.4
                    soft_strikes[w_id] = 0
                    total_slash_events += 1
                    honest_slash_events += 1
                elif u_fp < (cfg.honest_fpr_stage1_hard + silo_fp_soft[w_id]):
                    if w_id < n_minority:
                        minority_soft_exclusions += 1
                    if cfg.two_tier_slashing:
                        # Tier-2 soft Stage-2 utility exclusion: bond refunded unless K consecutive misses
                        soft_strikes[w_id] += 1
                        if soft_strikes[w_id] >= cfg.soft_strike_limit:
                            slash_amt = cfg.soft_slash_frac * cfg.worker_bond
                            credits[w_id] -= slash_amt
                            net_profit[w_id] -= slash_amt
                            burned = slash_amt * cfg.slash_burn_frac
                            burned_total += burned
                            slashed_pool += slash_amt - burned
                            rep[w_id] = max(cfg.rep_floor, rep[w_id] * 0.7)
                            soft_strikes[w_id] = 0
                            total_slash_events += 1
                            honest_slash_events += 1
                            if w_id < n_minority:
                                minority_slash_events += 1
                        else:
                            soft_excluded_workers.append(w_id)
                    else:
                        # Naive single-tier slashing: full bond slash on every false positive
                        credits[w_id] -= cfg.worker_bond
                        net_profit[w_id] -= cfg.worker_bond
                        burned = cfg.worker_bond * cfg.slash_burn_frac
                        burned_total += burned
                        slashed_pool += cfg.worker_bond - burned
                        rep[w_id] = max(cfg.rep_floor, rep[w_id] * 0.4)
                        total_slash_events += 1
                        honest_slash_events += 1
                        if w_id < n_minority:
                            minority_slash_events += 1
                else:
                    soft_strikes[w_id] = 0
                    accepted_workers.append(w_id)
                    rep[w_id] = (1.0 - cfg.rep_ema_lambda) * rep[w_id] + cfg.rep_ema_lambda * 1.5
            elif role == "byzantine_gap":
                detected = (rng.random() < cfg.p_det_byz) and (byz_in_comm < n_comm / 3.0)
                if detected:
                    credits[w_id] -= cfg.worker_bond
                    net_profit[w_id] -= cfg.worker_bond
                    burned = cfg.worker_bond * cfg.slash_burn_frac
                    burned_total += burned
                    slashed_pool += cfg.worker_bond - burned
                    rep[w_id] *= 0.4
                    soft_strikes[w_id] = 0
                    total_slash_events += 1
                else:
                    accepted_workers.append(w_id)
            elif role == "gauge_clone":
                detected = (rng.random() < cfg.p_det_clone) and (byz_in_comm < n_comm / 3.0)
                if detected:
                    credits[w_id] -= cfg.worker_bond
                    net_profit[w_id] -= cfg.worker_bond
                    burned = cfg.worker_bond * cfg.slash_burn_frac
                    burned_total += burned
                    slashed_pool += cfg.worker_bond - burned
                    rep[w_id] *= 0.4
                    soft_strikes[w_id] = 0
                    total_slash_events += 1
                else:
                    accepted_workers.append(w_id)
            elif role == "lazy":
                net_profit[w_id] -= cfg.lazy_train_cost
                detected = (rng.random() < cfg.p_det_lazy) and (byz_in_comm < n_comm / 3.0)
                if detected:
                    if cfg.two_tier_slashing:
                        # Identical Tier-2 rule as honest soft misses (zero role oracle!)
                        soft_strikes[w_id] += 1
                        if soft_strikes[w_id] >= cfg.soft_strike_limit:
                            slash_amt = cfg.soft_slash_frac * cfg.worker_bond
                            credits[w_id] -= slash_amt
                            net_profit[w_id] -= slash_amt
                            burned = slash_amt * cfg.slash_burn_frac
                            burned_total += burned
                            slashed_pool += slash_amt - burned
                            rep[w_id] = max(cfg.rep_floor, rep[w_id] * 0.7)
                            soft_strikes[w_id] = 0
                            total_slash_events += 1
                        else:
                            soft_excluded_workers.append(w_id)
                    else:
                        slash_amt = cfg.soft_slash_frac * cfg.worker_bond
                        credits[w_id] -= slash_amt
                        net_profit[w_id] -= slash_amt
                        burned = slash_amt * cfg.slash_burn_frac
                        burned_total += burned
                        slashed_pool += slash_amt - burned
                        rep[w_id] = max(cfg.rep_floor, rep[w_id] * 0.7)
                        total_slash_events += 1
                else:
                    soft_strikes[w_id] = 0
                    accepted_workers.append(w_id)

        # Inactivity decay on non-participating nodes (gentle decay bounded below by rep_floor > 0)
        active = worker_set.union(committee)
        for i in range(N):
            if i not in active:
                rep[i] = max(cfg.rep_floor, rep[i] * 0.995)

        if committee_policy == "capped_vrf" and r_idx >= cfg.num_rounds // 2:
            hon_w = np.array(
                [_selection_weight(rep[i], cfg) for i in range(n_honest)],
                dtype=np.float64,
            )
            weight_snapshots.append(gini_coefficient(hon_w))

        # Budget-balanced payouts (strict conservation: circulating + burned == initial_total_credits!)
        total_shares = float(len(accepted_workers)) + cfg.soft_reward_frac * float(len(soft_excluded_workers))
        if total_shares > 0.0:
            unit_reward = cfg.task_train_reward / total_shares
            for w_id in accepted_workers:
                credits[w_id] += unit_reward
                net_profit[w_id] += unit_reward
            if cfg.soft_reward_frac > 0.0:
                soft_pay = cfg.soft_reward_frac * unit_reward
                for w_id in soft_excluded_workers:
                    credits[w_id] += soft_pay
                    net_profit[w_id] += soft_pay
        else:
            # Refund publisher if zero workers accepted
            credits[pub] += cfg.task_train_reward

        val_payout = (cfg.task_val_reward + slashed_pool) / max(len(committee), 1)
        for c_id in committee:
            credits[c_id] += val_payout
            if roles[c_id] == "honest":
                rep[c_id] = (1.0 - cfg.rep_ema_lambda) * rep[c_id] + cfg.rep_ema_lambda * 1.2

    final_total_credits = float(np.sum(credits))
    conservation_err = abs((final_total_credits + burned_total) - initial_total_credits)

    # Aggregate mean net profit by role
    profit_by_role: Dict[str, float] = {}
    for rname in ["honest", "byzantine_gap", "lazy", "gauge_clone"]:
        idxs = [i for i, r in enumerate(roles) if r == rname]
        profit_by_role[rname] = float(np.mean(net_profit[idxs])) if idxs else 0.0

    # Decentralization metrics: both overall and specifically among HONEST servers
    # (overall Gini has an artificial floor = frac_adversaries when adversaries are rightly banned from committees!)
    honest_idxs = [i for i, r in enumerate(roles) if r == "honest"]
    byz_idxs = [i for i, r in enumerate(roles) if r == "byzantine_gap"]
    honest_counts = committee_counts[honest_idxs]
    comm_gini_all = gini_coefficient(committee_counts)
    comm_gini_honest = gini_coefficient(honest_counts)
    comm_nakamoto_honest = nakamoto_coefficient(honest_counts, threshold=1.0 / 3.0)
    top5_honest_share = float(np.sum(np.sort(honest_counts)[-5:]) / max(np.sum(honest_counts), 1))
    byz_seat_share = float(np.sum(committee_counts[byz_idxs]) / max(np.sum(committee_counts), 1))

    minority_profit = float(np.mean(net_profit[:n_minority])) if n_minority > 0 else float(np.mean(net_profit[honest_idxs]))
    majority_profit = float(np.mean(net_profit[n_minority:n_honest])) if n_honest > n_minority else minority_profit
    min_honest_profit = float(np.min(net_profit[honest_idxs])) if honest_idxs else 0.0

    return {
        "policy": committee_policy,
        "rounds_completed": cfg.num_rounds,
        "committee_gini_all": comm_gini_all,
        "committee_gini_honest": comm_gini_honest,
        "selection_weight_gini_honest": float(np.mean(weight_snapshots)) if weight_snapshots else comm_gini_honest,
        "committee_nakamoto_honest_33pct": comm_nakamoto_honest,
        "top5_honest_share": top5_honest_share,
        "byzantine_seat_share": byz_seat_share,
        "byzantine_capture_rate": byz_committee_captures / cfg.num_rounds,
        "credit_conservation_error": conservation_err,
        "total_slash_events": total_slash_events,
        "honest_slash_events": honest_slash_events,
        "n_minority": n_minority,
        "minority_worker_rounds": minority_worker_rounds,
        "minority_soft_exclusions": minority_soft_exclusions,
        "minority_slash_events": minority_slash_events,
        "minority_slashes_per_silo": minority_slash_events / max(n_minority, 1),
        "mean_net_profit_by_role": profit_by_role,
        "minority_honest_profit": minority_profit,
        "majority_honest_profit": majority_profit,
        "min_honest_profit": min_honest_profit,
        "mean_vrf_sortition_ms": float(np.mean(vrf_eval_times_ms)),
    }
