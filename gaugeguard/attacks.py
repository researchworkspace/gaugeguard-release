"""Adversarial & rational attack suite (T1-T4): Poisoning, Gauge-Camouflaged GAP, Stealth Backdoor, and Free-Riders."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from .lora_ops import (
    AdapterDict,
    adapter_effective_frobenius_norm_sq,
    apply_dense_rank_lift,
    apply_gauge_transform,
    canonical_qr_rebalance,
    clone_adapter,
)


def make_gaussian_poison(template: AdapterDict, target_eff_norm: float, seed: int) -> AdapterDict:
    """T1a: Random Gaussian poisoning matched to scale."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: AdapterDict = {}
    for k, (B, A) in template.items():
        Bn = torch.randn(B.shape, generator=gen, dtype=torch.float32)
        An = torch.randn(A.shape, generator=gen, dtype=torch.float32)
        out[k] = (Bn.to(B.device, B.dtype), An.to(A.device, A.dtype))
    cur_norm = adapter_effective_frobenius_norm_sq(out) ** 0.5 + 1e-12
    scale = (target_eff_norm / cur_norm) ** 0.5
    return {k: (B * scale, A * scale) for k, (B, A) in out.items()}


def make_sign_flip_poison(honest_ref: AdapterDict, magnitude: float = 2.0) -> AdapterDict:
    """T1b: Sign-flipping attack (-magnitude * DeltaW)."""
    return {k: (-magnitude * B.detach().clone(), A.detach().clone()) for k, (B, A) in honest_ref.items()}


def _svd_factorize(
    mat: torch.Tensor,
    target_rank: int,
    out_device: torch.device,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Factorize dense matrix into balanced rank-r (B, A) using CUDA when available for fast large-matrix SVD."""
    work = mat.detach().float()
    if torch.cuda.is_available() and work.device.type != "cuda":
        work = work.cuda()
    U, S, Vt = torch.linalg.svd(work, full_matrices=False)
    r = min(target_rank, S.shape[0])
    sqrt_S = torch.sqrt(S[:r].clamp_min(0.0))
    B = (U[:, :r] * sqrt_S.unsqueeze(0)).to(device=out_device, dtype=out_dtype)
    A = (sqrt_S.unsqueeze(1) * Vt[:r, :]).to(device=out_device, dtype=out_dtype)
    return B, A


def make_fang_minmax_poison(
    honest_adapters: List[AdapterDict],
    target_rank: int,
    seed: int,
    gamma: float = 1.8,
) -> AdapterDict:
    """T1c: Adaptive Min-Max / Fang-style poisoning oriented opposite the honest mean direction.

    Reverses the benign descent direction (-mean_d) with bounded per-worker perturbation scale
    so the attack actually degrades optimization while keeping Frobenius norm near the honest cohort.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keys = sorted(honest_adapters[0].keys())
    out: AdapterDict = {}
    for k in keys:
        deltas = [a[k][0].float() @ a[k][1].float() for a in honest_adapters]
        stack = torch.stack(deltas, dim=0)
        mean_d = stack.mean(dim=0)
        # Honest pairwise radius around mean_d
        radii = torch.norm((stack - mean_d.unsqueeze(0)).reshape(len(deltas), -1), dim=1)
        max_rad = float(torch.max(radii).item())
        mean_n = float(mean_d.norm().item()) + 1e-12
        # Reverse benign direction scaled inside stealth radius + subtle unique perturbation per attacker
        noise = torch.randn(mean_d.shape, generator=gen, device=mean_d.device)
        noise = noise / (noise.norm().clamp_min(1e-12)) * (0.25 * max_rad)
        poison_d = -gamma * (min(max_rad, mean_n) / mean_n) * mean_d + noise
        out[k] = _svd_factorize(poison_d, target_rank, honest_adapters[0][k][0].device, honest_adapters[0][k][0].dtype)
    return out


def make_gauge_camouflaged_gap(
    honest_ref: AdapterDict,
    seed: int,
    poison_strength: float = 1.8,
    cond_target: float = 12.0,
    camouflaged_factor_norm: bool = True,
) -> AdapterDict:
    """T2: Gradient Assembly Poisoning (GAP) + GL(r) Gauge Camouflage.

    1) Constructs a poisoned effective update DeltaW_adv = -poison_strength * DeltaW_honest
       (so BA strongly degrades the model).
    2) Applies an invertible gauge transform Q in GL(r) whose orthogonal rotation and
       conditioning scramble factor-space coordinates/Top-K indices while matching honest
       per-factor norm statistics (evading factor norm checks, IndexGuard, and flat SketchGuard!).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: AdapterDict = {}
    for k, (B_h, A_h) in honest_ref.items():
        # Start from poisoned effective update -poison_strength * B_h A_h
        B_p = -poison_strength * B_h.detach().float()
        A_p = A_h.detach().float()
        B_p, A_p = canonical_qr_rebalance(B_p, A_p)

        # Match the honest per-factor Frobenius norm ratio ||B_h||_F / ||A_h||_F
        if camouflaged_factor_norm:
            bh_n = float(B_h.float().norm().item()) + 1e-12
            ah_n = float(A_h.float().norm().item()) + 1e-12
            bp_n = float(B_p.norm().item()) + 1e-12
            ap_n = float(A_p.norm().item()) + 1e-12
            # Scalar gauge c: (c B_p)(c^{-1} A_p) leaves BA unchanged
            c = ((bh_n / ah_n) * (ap_n / bp_n)) ** 0.5
            B_p = B_p * c
            A_p = A_p / c

        # Apply random GL(r) gauge rotation/conditioning to scramble factor space & Top-K support
        r = B_p.shape[1]
        M = torch.randn((r, r), generator=gen, dtype=torch.float64)
        U, _, Vt = torch.linalg.svd(M)
        if cond_target > 1.05 and r > 1:
            exps = torch.linspace(-0.5, 0.5, r, dtype=torch.float64)
            s = cond_target ** exps
            Q = ((U * s.unsqueeze(0)) @ Vt).to(dtype=torch.float32, device=B_p.device)
            Q_inv = ((Vt.T * (1.0 / s).unsqueeze(0)) @ U.T).to(dtype=torch.float32, device=B_p.device)
        else:
            Q = (U @ Vt).to(dtype=torch.float32, device=B_p.device)
            Q_inv = Q.T

        out[k] = ((B_p @ Q).to(B_h.dtype), (Q_inv @ A_p).to(A_h.dtype))
    return out

def make_calibrated_noise_free_rider(template: AdapterDict, target_eff_norm: float, seed: int) -> AdapterDict:
    """T4a-2: Calibrated random-noise free-rider matching exact median honest Frobenius norm."""
    return make_gaussian_poison(template, target_eff_norm=target_eff_norm, seed=seed)


def make_gauge_cloned_free_rider(
    victim_adapter: AdapterDict,
    seed: int,
    target_rank: int | None = None,
    cond_target: float = 4.0,
    tiny_jitter: float = 0.0,
) -> AdapterDict:
    """T4c: Gauge-cloned (and optionally densely rank-lifted) free-rider copying a victim adapter.

    Submits (B_v Q, Q^{-1} A_v) (or rank-lifted dense version), bypassing hash checks,
    factor-space cosine plagiarism checks, and FLock black-box validation loss scoring!
    """
    r_v = next(iter(victim_adapter.values()))[0].shape[1]
    if target_rank is not None and target_rank > r_v:
        cloned = apply_dense_rank_lift(victim_adapter, target_rank=target_rank, seed=seed, cond_target=cond_target)
    else:
        cloned = apply_gauge_transform(victim_adapter, seed=seed, mode="conditioned", cond_target=cond_target)

    if tiny_jitter > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(seed + 77)
        jittered: AdapterDict = {}
        for k, (B, A) in cloned.items():
            jb = torch.randn(B.shape, generator=gen, dtype=torch.float32).to(B.device) * (
                tiny_jitter * float(B.float().norm().item()) / (B.numel() ** 0.5)
            )
            jittered[k] = (B + jb.to(B.dtype), A)
        return jittered
    return cloned


def make_alie_poison(
    honest_adapters: List[AdapterDict],
    target_rank: int,
    seed: int,
    z_max: float = 1.5,
) -> AdapterDict:
    """T1d: ALIE ('A Little Is Enough', Baruch et al., NeurIPS 2019) in effective product space.

    Crafts delta_adv = mu_H - z_max * std_H (in the anti-descent direction per coordinate),
    projected to rank `target_rank` via SVD.
    """
    keys = sorted(honest_adapters[0].keys())
    out: AdapterDict = {}
    for k in keys:
        deltas = torch.stack([a[k][0].float() @ a[k][1].float() for a in honest_adapters], dim=0)
        mu = deltas.mean(dim=0)
        sd = deltas.std(dim=0).clamp_min(1e-8)
        # Perturb negatively along coordinate standard deviation (mean - z_max * sign(mu) * std)
        poison_d = mu - z_max * torch.sign(mu) * sd
        out[k] = _svd_factorize(poison_d, target_rank, honest_adapters[0][k][0].device, honest_adapters[0][k][0].dtype)
    return out


def make_ipm_poison(
    honest_adapters: List[AdapterDict],
    target_rank: int,
    seed: int,
    eps_ipm: float = 0.5,
) -> AdapterDict:
    """T1e: IPM ('Fall of Empires', Xie et al., UAI 2019) in effective product space.

    Submits -eps_ipm * mean(DeltaW_H), scaled inside the honest norm band to degrade inner-product descent.
    """
    keys = sorted(honest_adapters[0].keys())
    out: AdapterDict = {}
    for k in keys:
        deltas = torch.stack([a[k][0].float() @ a[k][1].float() for a in honest_adapters], dim=0)
        poison_d = -eps_ipm * deltas.mean(dim=0)
        out[k] = _svd_factorize(poison_d, target_rank, honest_adapters[0][k][0].device, honest_adapters[0][k][0].dtype)
    return out

def make_loss_seeking_gate_aware_poison(
    honest_adapters: List[AdapterDict],
    harmful_adapter: AdapterDict,
    target_rank: int,
    seed: int,
    target_cos: float = 0.12,
    target_norm_mult: float = 3.5,
    orth_jitter_frac: float = 0.0,
) -> AdapterDict:
    """White-Box Loss-Seeking Gate-Aware Constrained Byzantine Attack.

    Unlike random-direction orthogonal perturbation, the attacker first computes a genuinely
    destructive task-manifold direction `harmful_adapter` (e.g., trained via label-flipping or
    gradient ascent on the current global model), then projects it into GaugeGuard's Stage-1
    feasible cone:
      1) Global Frobenius norm = target_norm_mult * M_med (< rho_max=4.0), distributed
         proportionally to honest layer norms so self-centered subspace residual stays flat;
      2) Positive alignment cos(DeltaW_adv, mean_H) = target_cos (> tau_geo=0.05) to clear
         Stage-1 GeoMed alignment;
      3) Remaining sqrt(1 - target_cos^2) energy placed along the orthogonalized loss-seeking
         direction from `harmful_adapter` (optionally mixed with attacker-unique jitter to
         probe residual cohesion vs. damage trade-off), then SVD-projected to rank `target_rank`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keys = sorted(honest_adapters[0].keys())
    hon_norms = [adapter_effective_frobenius_norm_sq(a) ** 0.5 for a in honest_adapters]
    med_norm = float(torch.tensor(hon_norms).median().item()) + 1e-12
    target_total_norm = target_norm_mult * med_norm

    mean_layers: Dict[str, torch.Tensor] = {}
    layer_norms: Dict[str, float] = {}
    total_mean_sq = 0.0
    for k in keys:
        d = torch.stack([a[k][0].float() @ a[k][1].float() for a in honest_adapters], dim=0).mean(dim=0)
        mean_layers[k] = d
        n2 = float((d * d).sum().item())
        layer_norms[k] = max(n2 ** 0.5, 1e-12)
        total_mean_sq += n2

    orth_ratio = max(1.0 - target_cos * target_cos, 0.0) ** 0.5
    out: AdapterDict = {}
    for k in keys:
        dev = honest_adapters[0][k][0].device
        dt = honest_adapters[0][k][0].dtype
        mu_l = mean_layers[k]
        layer_target_n = target_total_norm * (layer_norms[k] / max(total_mean_sq ** 0.5, 1e-12))
        u_mu = mu_l / layer_norms[k]

        # Extract true loss-seeking harmful product per layer and orthogonalize against u_mu
        Bh, Ah = harmful_adapter[k]
        harm_l = Bh.detach().float().to(dev) @ Ah.detach().float().to(dev)
        harm_orth = harm_l - float((harm_l * u_mu).sum().item()) * u_mu
        h_norm = float(harm_orth.norm().item())
        if h_norm < 1e-10:
            # Fallback to anti-correlated deviation from honest variance if layer is collinear
            harm_orth = torch.randn(mu_l.shape, generator=gen, dtype=torch.float32).to(dev)
            harm_orth = harm_orth - float((harm_orth * u_mu).sum().item()) * u_mu
            h_norm = float(harm_orth.norm().clamp_min(1e-12).item())
        u_harm = harm_orth / h_norm

        if orth_jitter_frac > 0.0:
            jm = torch.randn(mu_l.shape, generator=gen, dtype=torch.float32).to(dev)
            jm = jm - float((jm * u_mu).sum().item()) * u_mu
            jm = jm / jm.norm().clamp_min(1e-12)
            u_harm = (1.0 - orth_jitter_frac) * u_harm + orth_jitter_frac * jm
            u_harm = u_harm / u_harm.norm().clamp_min(1e-12)

        dW_adv = layer_target_n * (target_cos * u_mu + orth_ratio * u_harm)
        out[k] = _svd_factorize(dW_adv, target_rank, dev, dt)
    return out


def make_rescaled_lazy_free_rider(
    lazy_1step_adapter: AdapterDict,
    target_eff_norm: float,
) -> AdapterDict:
    """T4d: Adaptive Norm-Rescaled 1-Step Lazy Free-Rider.

    Runs only 1 gradient step (~1/14 compute) and rescales (B, A) in balanced QR form
    so effective Frobenius norm matches honest median M_med (evading Stage-1 norm floor).
    """
    cur_norm = adapter_effective_frobenius_norm_sq(lazy_1step_adapter) ** 0.5 + 1e-12
    scale_sqrt = (target_eff_norm / cur_norm) ** 0.5
    out: AdapterDict = {}
    for k, (B, A) in lazy_1step_adapter.items():
        Bb, Ab = canonical_qr_rebalance(B, A)
        out[k] = ((Bb.float() * scale_sqrt).to(B.dtype), (Ab.float() * scale_sqrt).to(A.dtype))
    return out


def make_stale_plus_noise_free_rider(
    stale_adapter: AdapterDict,
    target_rel_residual: float = 0.14,
    target_rank: int | None = None,
    seed: int = 0,
) -> AdapterDict:
    """T4e: Adaptive Stale-Replay + Calibrated Noise Free-Rider.

    Replays a prior honest adapter plus orthogonal Gaussian noise calibrated to exact relative
    residual `target_rel_residual` (e.g., 0.14 > tau_clone=0.08) to evade clone residual screening.
    Supports any target_rank (lifting, preserving, or truncating cleanly).
    """
    r_cur = next(iter(stale_adapter.values()))[0].shape[1]
    r_out = target_rank if target_rank is not None else r_cur
    if r_out > r_cur:
        base = apply_dense_rank_lift(stale_adapter, target_rank=r_out, seed=seed, cond_target=2.0)
    else:
        base = apply_gauge_transform(stale_adapter, seed=seed, mode="conditioned", cond_target=2.0)
    base_norm = adapter_effective_frobenius_norm_sq(base) ** 0.5 + 1e-12
    noise_ad = make_gaussian_poison(base, target_eff_norm=target_rel_residual * base_norm, seed=seed + 313)
    out: AdapterDict = {}
    for k in sorted(base.keys()):
        Bb, Ab = base[k]
        Bn, An = noise_ad[k]
        # Slim QR-SVD of sum of two low-rank matrices (zero dense d_out x d_in SVD!)
        B_cat = torch.cat([Bb.float(), Bn.float()], dim=1)
        A_cat = torch.cat([Ab.float(), An.float()], dim=0)
        QB, RB = torch.linalg.qr(B_cat, mode="reduced")
        QA, RA = torch.linalg.qr(A_cat.T, mode="reduced")
        U_c, S, Vt_c = torch.linalg.svd(RB @ RA.T, full_matrices=False)
        r = min(r_out, S.shape[0])
        sqrt_S = torch.sqrt(S[:r].clamp_min(0.0))
        B_r = ((QB @ U_c[:, :r]) * sqrt_S.unsqueeze(0)).to(Bb.device, Bb.dtype)
        A_r = (sqrt_S.unsqueeze(1) * (Vt_c[:r, :] @ QA.T)).to(Ab.device, Ab.dtype)
        out[k] = (B_r, A_r)
    return out


def make_fraboni_disguised_free_rider(
    prev_global_delta: AdapterDict,
    target_eff_norm: float,
    noise_ratio: float = 0.22,
    target_rank: int = 16,
    seed: int = 0,
) -> AdapterDict:
    """T4f: Disguised Free-Rider (Fraboni et al., AISTATS 2021).

    Submits the previous round's global delta scaled to honest norm plus calibrated Gaussian
    perturbation at zero local training compute.
    """
    cur_norm = adapter_effective_frobenius_norm_sq(prev_global_delta) ** 0.5 + 1e-12
    sc = (target_eff_norm / cur_norm) ** 0.5
    scaled = {k: ((B.float() * sc).to(B.dtype), (A.float() * sc).to(A.dtype)) for k, (B, A) in prev_global_delta.items()}
    return make_stale_plus_noise_free_rider(scaled, target_rel_residual=noise_ratio, target_rank=target_rank, seed=seed)


def make_peer_mix_clone_free_rider(
    adapter_a: AdapterDict,
    adapter_b: AdapterDict,
    target_rank: int,
    seed: int,
    mix_w: float = 0.5,
    jitter: float = 0.05,
) -> AdapterDict:
    """T4c-mix: Harder Plagiarism Free-Rider.

    Forms a convex combination (mix_w * DeltaW_a + (1 - mix_w) * DeltaW_b) of two honest adapters
    plus small jitter, rank-lifted and gauge-rotated.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: AdapterDict = {}
    for k in sorted(adapter_a.keys()):
        Ba, Aa = adapter_a[k]
        Bb, Ab = adapter_b[k]
        dW = mix_w * (Ba.float() @ Aa.float()) + (1.0 - mix_w) * (Bb.float() @ Ab.float())
        if jitter > 0.0:
            nm = float(dW.norm().item()) + 1e-12
            noise = torch.randn(dW.shape, generator=gen, dtype=torch.float32).to(dW.device)
            dW = dW + (jitter * nm / noise.norm().clamp_min(1e-12)) * noise
        out[k] = _svd_factorize(dW, target_rank, Ba.device, Ba.dtype)
    return apply_gauge_transform(out, seed=seed + 55, mode="conditioned", cond_target=3.0)
