"""Gauge-aware subspace-projected robust aggregation + rank-compatible SVD readout, and local (eps, delta)-DP."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch

from .lora_ops import AdapterDict, canonical_qr_rebalance


def compute_phase5_robust_weights(
    accepted: Dict[int, bool],
    norms: Dict[int, float],
    residual_cohesion: Dict[int, float],
    cohesion_zscore: Dict[int, float],
    clip_mult: float = 1.5,
    cohesion_damp_min: float = 1.0,
    cohesion_z_start: float = 99.0,
    cohesion_lambda: float = 0.0,
    util_weights: Dict[int, float] | None = None,
) -> Dict[int, float]:
    """Phase-5 product-space norm clipping with optional utility or cohesion weighting.

    Default configuration (cohesion_lambda = 0.0, clip_mult = 1.5) applies product-space
    norm clipping w_i = min(1.0, clip_mult * M_med_surv / ||Phi_i||_F) * u_w_i, bounding
    norm-inflated backdoors without penalizing legitimately aligned majority-class silos.
    Setting cohesion_lambda > 0 enables optional legacy cohesion damping for ablation studies.
    """
    surv = [w for w, ok in accepted.items() if ok and norms.get(w, 0.0) > 1e-12]
    if not surv:
        return {w: 0.0 for w in accepted}
    med_n = float(sorted(norms[w] for w in surv)[len(surv) // 2]) + 1e-12
    weights: Dict[int, float] = {}
    for w, ok in accepted.items():
        if not ok or norms.get(w, 0.0) <= 1e-12:
            weights[w] = 0.0
            continue
        c_clip = min(1.0, (clip_mult * med_n) / norms[w])
        if residual_cohesion.get(w, 0.0) >= cohesion_damp_min:
            z_ex = max(0.0, cohesion_zscore.get(w, 0.0) - cohesion_z_start)
            c_coh = math.exp(-cohesion_lambda * z_ex)
        else:
            c_coh = 1.0
        c_util = float(util_weights.get(w, 1.0)) if util_weights is not None else 1.0
        weights[w] = float(c_clip * c_coh * c_util)
    return weights


def aggregate_gauge_aware_lora(
    adapters: Dict[int, AdapterDict],
    weights: Dict[int, float],
    target_ranks: Dict[int, int] | int,
    subspace_clip_percentile: float = 1.0,
) -> Dict[int, AdapterDict] | AdapterDict:
    """Aggregate surviving heterogeneous-rank adapters in effective product space DeltaW = sum w_i B_i A_i,
    then factorize via exact/randomized SVD to emit rank-compatible (B, A) per server capacity.
    """
    active_ids = [w for w, wt in weights.items() if wt > 0.0 and w in adapters]
    if not active_ids:
        raise ValueError("No accepted adapters with positive weight to aggregate.")

    w_sum = sum(weights[w] for w in active_ids)
    norm_w = {w: weights[w] / w_sum for w in active_ids}
    layer_names = sorted(adapters[active_ids[0]].keys())

    # Compute exact low-rank aggregated product per layer:
    # sum_i w_i B_i A_i = [sqrt(w_1)B_1, ..., sqrt(w_k)B_k] @ [sqrt(w_1)A_1; ...; sqrt(w_k)A_k]
    # QR on concatenated slim factors avoids forming d_out x d_in dense matrix!
    layer_svd: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for lname in layer_names:
        device = adapters[active_ids[0]][lname][0].device
        dtype = adapters[active_ids[0]][lname][0].dtype
        B_blocks = []
        A_blocks = []
        for wid in active_ids:
            sw = norm_w[wid] ** 0.5
            B, A = adapters[wid][lname]
            B_blocks.append(B.detach().float() * sw)
            A_blocks.append(A.detach().float() * sw)
        B_cat = torch.cat(B_blocks, dim=1)  # (d_out, sum r_i)
        A_cat = torch.cat(A_blocks, dim=0)  # (sum r_i, d_in)

        # Slim QR-SVD: O((d_out + d_in) R^2) where R = sum r_i << d
        QB, RB = torch.linalg.qr(B_cat, mode="reduced")
        QA, RA = torch.linalg.qr(A_cat.T, mode="reduced")
        core = RB @ RA.T  # (R, R)
        U_c, S, Vt_c = torch.linalg.svd(core, full_matrices=False)
        U = (QB @ U_c).to(dtype=dtype, device=device)
        Vt = (Vt_c @ QA.T).to(dtype=dtype, device=device)
        layer_svd[lname] = (U, S.to(dtype=dtype, device=device), Vt)

    def _readout(rank: int) -> AdapterDict:
        out: AdapterDict = {}
        for lname, (U, S, Vt) in layer_svd.items():
            r = min(rank, S.shape[0])
            sqrt_S = torch.sqrt(S[:r].clamp_min(0.0))
            B_r = U[:, :r] * sqrt_S.unsqueeze(0)
            A_r = sqrt_S.unsqueeze(1) * Vt[:r, :]
            out[lname] = (B_r, A_r)
        return out

    if isinstance(target_ranks, int):
        return _readout(target_ranks)
    return {wid: _readout(r) for wid, r in target_ranks.items()}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def calibrate_analytic_gaussian_sigma(
    epsilon: float,
    delta: float,
    sensitivity: float,
    tol: float = 1e-12,
) -> float:
    """Exact Analytic Gaussian Mechanism calibration (Balle & Wang, ICML 2018).

    Returns the minimal per-coordinate standard deviation sigma such that adding
    N(0, sigma^2 I_D) to a vector of L2 sensitivity `sensitivity` satisfies (epsilon, delta)-DP
    for any epsilon > 0 and delta in (0, 1).
    """
    if math.isinf(epsilon):
        return 0.0
    if epsilon <= 0.0 or not (0.0 < delta < 1.0):
        raise ValueError(f"Require epsilon > 0 and 0 < delta < 1, got ({epsilon}, {delta})")

    def _delta_at_sigma(sig: float) -> float:
        a = sensitivity / (2.0 * sig)
        b = (epsilon * sig) / sensitivity
        return _norm_cdf(a - b) - math.exp(epsilon) * _norm_cdf(-a - b)

    # Bracket sigma cleanly
    lo = 1e-9
    hi = max(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon, sensitivity)
    while _delta_at_sigma(hi) > delta:
        hi *= 2.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _delta_at_sigma(mid) > delta:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, hi):
            break
    return hi


def apply_local_dp_to_adapter(
    adapter: AdapterDict,
    clip_norm: float,
    epsilon: float,
    delta: float = 1e-5,
    seed: int = 0,
) -> AdapterDict:
    """Apply silo-level (epsilon, delta)-DP clipping + Analytic Gaussian noise in canonical LoRA space.

    Clips the global L2 norm of the canonicalized factor vector to `clip_norm` (L2 sensitivity = clip_norm
    under zero-replacement adjacency, or 2*clip_norm under add/remove substitution if caller doubles clip_norm)
    and adds i.i.d. N(0, sigma^2) to EVERY coordinate using Balle & Wang (2018) calibration.
    """
    if math.isinf(epsilon):
        return adapter

    gen = torch.Generator(device="cpu").manual_seed(seed)
    balanced = {k: canonical_qr_rebalance(B, A) for k, (B, A) in adapter.items()}

    # Global L2 norm across all balanced factors
    total_sq = sum(float((B.float() ** 2).sum().item() + (A.float() ** 2).sum().item()) for B, A in balanced.values())
    total_norm = total_sq ** 0.5 + 1e-12
    scale = min(1.0, clip_norm / total_norm)

    # True per-coordinate standard deviation sigma (NO division by sqrt(D)!)
    sigma = calibrate_analytic_gaussian_sigma(epsilon=epsilon, delta=delta, sensitivity=clip_norm)

    noisy: AdapterDict = {}
    for k, (B, A) in balanced.items():
        nB = torch.randn(B.shape, generator=gen, dtype=torch.float32).to(B.device) * sigma
        nA = torch.randn(A.shape, generator=gen, dtype=torch.float32).to(A.device) * sigma
        noisy[k] = ((B.float() * scale + nB).to(B.dtype), (A.float() * scale + nA).to(A.dtype))
    return noisy
