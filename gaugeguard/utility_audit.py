"""O(1)-Pass Factorized Directional Utility Verification and FLock-style O(m) exact forward baseline."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .bilateral_sketch import BilateralSketcher, SketchDict, sketch_norm
from .lora_ops import AdapterDict


@dataclass
class ValidatorProbeCache:
    """Cached single-pass layer input activations h_in and backprop output gradients g_out."""

    activations: Dict[str, torch.Tensor]  # layer -> (M, d_in) float32
    grad_outputs: Dict[str, torch.Tensor]  # layer -> (M, d_out) float32
    base_loss: float
    capture_time_sec: float
    grad_eff_norm_cache: Dict[Tuple[int, bytes], float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.grad_eff_norm_cache is None:
            self.grad_eff_norm_cache = {}

    def effective_grad_norm(
        self,
        sketcher: Optional[BilateralSketcher] = None,
        round_seed: Optional[bytes] = None,
        layer_names: Optional[List[str]] = None,
    ) -> float:
        """Compute (and cache) the validator probe's effective gradient norm ||G_v||_F (exact or sketched)."""
        cache_key = (id(sketcher) if sketcher is not None else 0, round_seed or b"exact")
        if cache_key in self.grad_eff_norm_cache:
            return self.grad_eff_norm_cache[cache_key]
        keys = layer_names if layer_names is not None else sorted(self.activations.keys())
        grad_eff_norm_sq = 0.0
        for lname in keys:
            h_in = self.activations[lname]
            g_out = self.grad_outputs[lname]
            if sketcher is not None and round_seed is not None:
                phi_g = sketcher.sketch_layer(g_out.T, h_in, round_seed, lname)
                grad_eff_norm_sq += float((phi_g * phi_g).sum().item())
            else:
                gg = g_out @ g_out.T
                hh = h_in @ h_in.T
                grad_eff_norm_sq += max(float((gg * hh).sum().item()), 0.0)
        grad_norm = grad_eff_norm_sq ** 0.5
        self.grad_eff_norm_cache[cache_key] = grad_norm
        return grad_norm


def capture_single_pass_probe(
    model: nn.Module,
    target_modules: Dict[str, nn.Linear],
    loss_fn: Callable[[nn.Module], torch.Tensor],
    device: torch.device,
) -> ValidatorProbeCache:
    """Run EXACTLY ONE forward+backward pass on the validator's private probe batch.

    Captures (h_in, g_out) per target linear layer so that for any adapter (B, A):
      <dL/dW, BA>_F == ((g_out @ B) * (h_in @ A.T)).sum()
    without materializing d_out x d_in matrices or running another model forward pass.
    """
    activations: Dict[str, torch.Tensor] = {}
    grad_outputs: Dict[str, torch.Tensor] = {}
    handles = []

    def make_fwd_hook(name: str):
        def _hook(_mod, inputs, _output):
            x = inputs[0].detach().float()
            activations[name] = x.reshape(-1, x.shape[-1])

        return _hook

    def make_bwd_hook(name: str):
        def _hook(_mod, _grad_in, grad_out):
            g = grad_out[0].detach().float()
            grad_outputs[name] = g.reshape(-1, g.shape[-1])

        return _hook

    for name, mod in target_modules.items():
        handles.append(mod.register_forward_hook(make_fwd_hook(name)))
        handles.append(mod.register_full_backward_hook(make_bwd_hook(name)))

    model.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    loss = loss_fn(model)
    loss.backward()
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    return ValidatorProbeCache(
        activations=activations,
        grad_outputs=grad_outputs,
        base_loss=float(loss.detach().item()),
        capture_time_sec=elapsed,
    )


def score_adapter_first_order(
    adapter: AdapterDict,
    probe: ValidatorProbeCache,
    sketcher: Optional[BilateralSketcher] = None,
    round_seed: Optional[bytes] = None,
    adapter_sketch: Optional[SketchDict] = None,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """Compute matrix-free first-order expected loss reduction u_i and scale-normalized u_hat_i.

    u_i = - sum_l <G_l, B_l A_l>_F = - sum_l sum_s (g_{s,l}^T B_l)(A_l h_{s,l}).
    Positive u_i means the update moves in the descent direction on the validator's probe batch.
    """
    raw_inner = 0.0
    for lname, (B, A) in adapter.items():
        h_in = probe.activations[lname]  # (M, d_in)
        g_out = probe.grad_outputs[lname]  # (M, d_out)
        B32 = B.detach().to(device=h_in.device, dtype=torch.float32)
        A32 = A.detach().to(device=h_in.device, dtype=torch.float32)

        # Matrix-free inner product: O(M * (d_out + d_in) * r)
        gb = g_out @ B32  # (M, r)
        ha = h_in @ A32.T  # (M, r)
        raw_inner += float((gb * ha).sum().item())

    # Cache validator's own effective gradient norm ONCE per (sketcher, round_seed) rather than per worker!
    grad_norm = probe.effective_grad_norm(sketcher=sketcher, round_seed=round_seed, layer_names=list(adapter.keys()))

    u_i = -raw_inner

    if adapter_sketch is not None:
        w_norm = sketch_norm(adapter_sketch)
    else:
        # Exact ||BA||_F without dense BA
        w_sq = 0.0
        for B, A in adapter.values():
            B32, A32 = B.detach().float(), A.detach().float()
            w_sq += max(float(((B32.T @ B32) * (A32 @ A32.T)).sum().item()), 0.0)
        w_norm = w_sq ** 0.5

    u_hat = u_i / (w_norm * grad_norm + eps)
    return u_i, u_hat


@torch.no_grad()
def score_adapter_exact_forward(
    model: nn.Module,
    target_modules: Dict[str, nn.Linear],
    adapter: AdapterDict,
    loss_fn: Callable[[nn.Module], torch.Tensor],
    base_loss: float,
    device: torch.device,
) -> Tuple[float, float]:
    """FLock-style exact forward pass evaluation: delta_L = L(W_t) - L(W_t + BA) (positive = improvement)."""
    t0 = time.perf_counter()
    # Temporarily merge BA into weights
    deltas: Dict[str, torch.Tensor] = {}
    for lname, (B, A) in adapter.items():
        mod = target_modules[lname]
        dW = (B.detach().to(device=mod.weight.device, dtype=mod.weight.dtype)) @ (
            A.detach().to(device=mod.weight.device, dtype=mod.weight.dtype)
        )
        mod.weight.add_(dW)
        deltas[lname] = dW

    new_loss = float(loss_fn(model).detach().item())

    # Restore exact base weights
    for lname, dW in deltas.items():
        target_modules[lname].weight.sub_(dW)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return base_loss - new_loss, elapsed


def trimmed_median_committee(
    validator_scores: Dict[int, Dict[int, float]],
    trim_fraction: float = 0.30,
) -> Dict[int, float]:
    """Byzantine-resilient trimmed median across committee validators for each worker."""
    vids = sorted(validator_scores.keys())
    wids = sorted(next(iter(validator_scores.values())).keys())
    n = len(vids)
    k_trim = int(np.floor(n * trim_fraction))
    agg: Dict[int, float] = {}
    for w in wids:
        vals = sorted(validator_scores[v][w] for v in vids)
        trimmed = vals[k_trim : n - k_trim] if (n - 2 * k_trim) >= 1 else vals
        agg[w] = float(np.median(trimmed))
    return agg

def trimmed_median_abs_committee(
    validator_scores: Dict[int, Dict[int, float]],
    trim_fraction: float = 0.30,
) -> Dict[int, float]:
    """Byzantine-resilient trimmed median of |u_hat_i^(v)| across committee validators.

    Measures task-gradient coupling energy e_i = TrimMed_v(|u_hat_i^(v)|).
    Because |+/-1.0| from up to f_c < n/3 Byzantine validators occupy the top f_c positions
    and are trimmed off, isotropic noise free-riders retain e_i = O(1/sqrt(d_eff)) ~ 1e-4
    at EVERY round (including near convergence), whereas honest non-IID updates remain strongly
    coupled to the task-gradient manifold even when signed u_hat_i oscillates around zero.
    """
    vids = sorted(validator_scores.keys())
    wids = sorted(next(iter(validator_scores.values())).keys())
    n = len(vids)
    k_trim = int(np.floor(n * trim_fraction))
    agg: Dict[int, float] = {}
    for w in wids:
        vals = sorted(abs(validator_scores[v][w]) for v in vids)
        trimmed = vals[k_trim : n - k_trim] if (n - 2 * k_trim) >= 1 else vals
        agg[w] = float(np.median(trimmed))
    return agg


def select_stage2_convergence_aware(
    s1_passed: Dict[int, bool],
    committee_u_hat: Dict[int, float],
    committee_u_raw: Dict[int, float],
    committee_energy: Dict[int, float],
    energy_floor: float = 0.002,
    energy_rel_frac: float = 0.35,
    snr_conv_threshold: float = 1.0,
    mu_act_threshold: float = 0.005,
    signed_z_cut: float = 2.5,
    signed_rel_frac: float = 0.30,
    signed_floor: float = 0.001,
    u_raw_rel_frac: float = 0.15,
    anti_descent_floor: float = 0.08,
    anti_descent_z: float = 3.5,
    conv_util_w_min: float = 1.0,
) -> Tuple[Dict[int, bool], Dict[int, float], Dict[str, object]]:
    """Convergence-Aware Validator-Energy + Cohort-SNR Stage-2 Utility Gate (GaugeGuard-CA).

    Resolves near-convergence survivor starvation and backdoor selection-bias amplification
    while preserving noise and rescaled-lazy free-rider detection at every round:
      1) Always-Active Task-Coupling Energy Gate: computes Byzantine-resilient energy
         e_i = TrimMed_v(|u_hat_i^(v)|) and rejects zero/weak-signal free-riders with
         e_i < max(energy_floor, energy_rel_frac * median_{S1}(e_j)).
      2) Cohort-SNR Convergence Detector over energy-verified survivors S_e:
         mu_u = med_{S_e}(u_bar), sigma_u = 1.4826 * MAD_{S_e}(u_bar) + 1e-6, SNR = mu_u / sigma_u.
      3) Active-Descent Regime (SNR > snr_conv_threshold and mu_u > mu_act_threshold):
         rejects signed outliers below tau_signed = max(signed_floor, min(signed_rel_frac*mu_u, mu_u - signed_z_cut*sigma_u))
         (or u_raw < u_raw_rel_frac * med_{S_e}(u_raw)), keeping honest FPR low even under non-IID spread.
      4) Near-Convergence / High-Dispersion Regime (otherwise):
         retains energy-verified survivors with uniform weight by default (conv_util_w_min = 1.0,
         or optional soft weighting in [conv_util_w_min, 1.0]), hard-rejecting only extreme
         anti-descent poisoners (u_bar < -max(anti_descent_floor, anti_descent_z*sigma_u))
         and free-riders failing the always-active Energy Gate.
    Returns (accepted_map, util_weights, diagnostics_dict).
    """
    wids = sorted(s1_passed.keys())
    s1_ids = [w for w in wids if s1_passed[w]]
    if not s1_ids:
        return (
            {w: False for w in wids},
            {w: 0.0 for w in wids},
            {"regime": "empty_s1", "snr": 0.0, "mu_u": 0.0, "sigma_u": 0.0, "tau_e": energy_floor, "tau_signed": signed_floor},
        )

    # Step 1: Always-active task-coupling energy gate (catches isotropic noise & weak-signal lazy free-riders)
    s1_energies = [committee_energy[w] for w in s1_ids]
    med_e = float(np.median(s1_energies))
    tau_e = max(energy_floor, energy_rel_frac * med_e)
    se_ids = [w for w in s1_ids if committee_energy[w] >= tau_e]
    if not se_ids:
        # Degenerate all-noise cohort: reject all
        return (
            {w: False for w in wids},
            {w: 0.0 for w in wids},
            {"regime": "all_low_energy", "snr": 0.0, "mu_u": 0.0, "sigma_u": 0.0, "tau_e": tau_e, "tau_signed": signed_floor},
        )

    # Step 2: Cohort-SNR convergence detector over energy-verified survivors S_e
    se_uh = np.array([committee_u_hat[w] for w in se_ids], dtype=np.float64)
    mu_u = float(np.median(se_uh))
    mad_u = float(np.median(np.abs(se_uh - mu_u)))
    sigma_u = 1.4826 * mad_u + 1e-6
    snr = mu_u / sigma_u

    is_active = bool(snr > snr_conv_threshold and mu_u > mu_act_threshold)
    accepted: Dict[int, bool] = {}
    util_w: Dict[int, float] = {}

    if is_active:
        # Active descent: variance-aware lower-tail signed gate
        tau_signed = max(signed_floor, min(signed_rel_frac * mu_u, mu_u - signed_z_cut * sigma_u))
        pos_ur = [committee_u_raw[w] for w in se_ids if committee_u_hat[w] > tau_signed]
        med_ur = float(np.median(pos_ur)) if pos_ur else 0.0
        for w in wids:
            ok = bool(
                s1_passed[w]
                and committee_energy[w] >= tau_e
                and committee_u_hat[w] > tau_signed
                and committee_u_raw[w] >= u_raw_rel_frac * med_ur
            )
            accepted[w] = ok
            util_w[w] = 1.0 if ok else 0.0
        regime = "active_descent"
    else:
        # Near-convergence / plateau: keep energy-verified honest non-IID workers accepted with bounded soft weights
        tau_anti = -max(anti_descent_floor, anti_descent_z * sigma_u)
        tau_signed = tau_anti
        for w in wids:
            ok = bool(s1_passed[w] and committee_energy[w] >= tau_e and committee_u_hat[w] >= tau_anti)
            accepted[w] = ok
            if ok:
                # Smooth bounded utility weight in [conv_util_w_min, 1.0] (never starves non-IID honest silos)
                z_pos = max(-2.0, min(2.0, (committee_u_hat[w] - mu_u) / max(sigma_u, 1e-4)))
                frac = 0.5 * (1.0 + z_pos / 2.0)  # in [0, 1]
                util_w[w] = float(conv_util_w_min + (1.0 - conv_util_w_min) * frac)
            else:
                util_w[w] = 0.0
        regime = "converged_soft_weight"

    diag = {
        "regime": regime,
        "snr": round(snr, 4),
        "mu_u": round(mu_u, 5),
        "sigma_u": round(sigma_u, 5),
        "med_e": round(med_e, 5),
        "tau_e": round(tau_e, 5),
        "tau_signed": round(tau_signed, 5),
    }
    return accepted, util_w, diag


def _vrf_select_spot_audit_ids(
    candidates: List[int],
    frac: float,
    audit_seed: bytes,
) -> List[int]:
    """Deterministically sample ceil(frac * len(candidates)) workers keyed by post-commitment beacon."""
    if not candidates or frac <= 0.0:
        return []
    if frac >= 1.0:
        return sorted(candidates)
    k = max(1, min(len(candidates), int(math.ceil(frac * len(candidates)))))
    ranked = sorted(
        candidates,
        key=lambda w: hashlib.sha256(audit_seed + b"|vrf_spot_audit|" + str(w).encode("utf-8")).digest(),
    )
    return sorted(ranked[:k])


@torch.no_grad()
def apply_stage2_optimistic_dispute(
    accepted: Dict[int, bool],
    util_weights: Dict[int, float],
    norms: Dict[int, float],
    adapters: Dict[int, AdapterDict],
    model: nn.Module,
    target_modules: Dict[str, nn.Linear],
    val_fns: Dict[int, Callable[[nn.Module], torch.Tensor]] | List[Callable[[nn.Module], torch.Tensor]],
    val_caches: Dict[int, ValidatorProbeCache] | List[ValidatorProbeCache],
    device: torch.device,
    tau_taylor_norm_ratio: float = 2.0,
    committee_u_raw: Dict[int, float] | None = None,
    regime: str = "active_descent",
    u_raw_rel_frac: float = 0.15,
    byzantine_vids: Tuple[int, ...] = (5, 6),
    num_honest: int = 18,
    is_honest_only: bool = False,
    trim_fraction: float = 2.0 / 7.0,
    random_audit_frac: float = 0.0,
    audit_seed: bytes | None = None,
    escalate_on_loss_increase: bool = False,
    escalation_margin: float = 0.0,
) -> Tuple[Dict[int, bool], Dict[int, float], Dict[str, object]]:
    """Theorem 2(ii) optimistic exact-loss dispute + optional VRF-randomized spot-audit & escalation.

    1) Deterministic norm trigger: every Stage-2 survivor with norm_ratio > tau_taylor_norm_ratio
       undergoes exact 2/7-trimmed forward-pass validation (forcing white-box attackers below
       tau_taylor * M_med or catching them at 90%-97% TPR with 0 honest triggers).
    2) VRF-randomized spot-audit (random_audit_frac > 0): unpredictably audits ceil(p * |S2_rem|)
       remaining Stage-2 survivors keyed by the post-commitment beacon audit_seed so norm-bounded
       white-box attackers cannot evade exact-loss verification by lowering their update norm.
    3) Adaptive cohort escalation (escalate_on_loss_increase=True): if any spot-audited survivor
       causes a strict exact validation-loss increase (agg_dl < -abs(escalation_margin)), escalates
       to exact-audit the remaining Stage-2 survivors in that round.
    All rejections fall under Tier-2 soft exclusion (0 reward, 0% hard slash).
    """
    wids = sorted(accepted.keys())
    med_norm = float(np.median([norms[w] for w in wids])) if wids else 1.0
    norm_ratios = {w: norms[w] / max(med_norm, 1e-12) for w in wids}
    norm_disputed = [w for w in wids if accepted[w] and norm_ratios.get(w, 0.0) > tau_taylor_norm_ratio]
    rem_surv = [w for w in wids if accepted[w] and w not in norm_disputed]
    seed_b = audit_seed if audit_seed is not None else b"gaugeguard_default_vrf_seed"
    rand_disputed = _vrf_select_spot_audit_ids(rem_surv, random_audit_frac, seed_b) if random_audit_frac > 0.0 else []
    initial_disputed = sorted(set(norm_disputed) | set(rand_disputed))
    accepted_out = dict(accepted)
    util_out = dict(util_weights)

    if not initial_disputed:
        return (
            accepted_out,
            util_out,
            {
                "tau_taylor_norm_ratio": tau_taylor_norm_ratio,
                "random_audit_frac": random_audit_frac,
                "escalate_on_loss_increase": escalate_on_loss_increase,
                "escalated": False,
                "n_norm_disputed": 0,
                "n_rand_disputed": 0,
                "n_escalated": 0,
                "n_disputed": 0,
                "n_disputed_hon": 0,
                "n_disputed_adv": 0,
                "n_rejected_by_dispute": 0,
                "extra_fwd_passes_per_val": 0,
                "dispute_ms": 0.0,
                "disputed_ids": [],
                "rejected_ids": [],
            },
        )

    # Cohort reference threshold from already-computed Stage-2 scores (zero extra honest passes)
    tau_disp = 0.0
    if regime == "active_descent" and committee_u_raw is not None:
        ref_ids = [w for w in wids if accepted[w] and w not in norm_disputed and committee_u_raw.get(w, 0.0) > 0.0]
        if not ref_ids:
            ref_ids = [w for w in wids if accepted[w] and committee_u_raw.get(w, 0.0) > 0.0]
        if ref_ids:
            tau_disp = max(0.0, u_raw_rel_frac * float(np.median([committee_u_raw[w] for w in ref_ids])))

    t0 = time.perf_counter()
    val_fns_map = val_fns if isinstance(val_fns, dict) else {i: fn for i, fn in enumerate(val_fns)}
    val_caches_map = val_caches if isinstance(val_caches, dict) else {i: c for i, c in enumerate(val_caches)}
    hon_vids = sorted(val_fns_map.keys())

    def _eval_subset(sub_ids: List[int]) -> Dict[int, float]:
        val_scores: Dict[int, Dict[int, float]] = {}
        for v in hon_vids:
            val_scores[v] = {}
            for w in sub_ids:
                dl, _ = score_adapter_exact_forward(model, target_modules, adapters[w], val_fns_map[v], val_caches_map[v].base_loss, device=device)
                val_scores[v][w] = dl
        for bv in byzantine_vids:
            val_scores[bv] = {w: (-5.0 if (is_honest_only or w < num_honest) else 5.0) for w in sub_ids}
        return trimmed_median_committee(val_scores, trim_fraction=trim_fraction)

    agg_dl = _eval_subset(initial_disputed)
    disputed_ids = list(initial_disputed)
    escalated = False
    n_escalated = 0

    if escalate_on_loss_increase and rand_disputed:
        esc_cut = -abs(escalation_margin)
        if any(agg_dl[w] < esc_cut for w in rand_disputed):
            esc_ids = [w for w in rem_surv if w not in disputed_ids]
            if esc_ids:
                agg_esc = _eval_subset(esc_ids)
                agg_dl.update(agg_esc)
                disputed_ids = sorted(disputed_ids + esc_ids)
                escalated = True
                n_escalated = len(esc_ids)

    dispute_ms = (time.perf_counter() - t0) * 1000.0

    rejected_ids: List[int] = []
    for w in disputed_ids:
        if agg_dl[w] <= tau_disp:
            accepted_out[w] = False
            util_out[w] = 0.0
            rejected_ids.append(w)

    n_disp_hon = sum(1 for w in disputed_ids if (is_honest_only or w < num_honest))
    n_disp_adv = len(disputed_ids) - n_disp_hon
    return (
        accepted_out,
        util_out,
        {
            "tau_taylor_norm_ratio": tau_taylor_norm_ratio,
            "random_audit_frac": random_audit_frac,
            "escalate_on_loss_increase": escalate_on_loss_increase,
            "escalated": escalated,
            "tau_disp": round(tau_disp, 5),
            "n_norm_disputed": len(norm_disputed),
            "n_rand_disputed": len(rand_disputed),
            "n_escalated": n_escalated,
            "n_disputed": len(disputed_ids),
            "n_disputed_hon": n_disp_hon,
            "n_disputed_adv": n_disp_adv,
            "n_rejected_by_dispute": len(rejected_ids),
            "extra_fwd_passes_per_val": len(disputed_ids),
            "dispute_ms": round(dispute_ms, 2),
            "disputed_ids": disputed_ids,
            "rejected_ids": rejected_ids,
        },
    )


def apply_vrf_spot_audit_from_exact(
    accepted: Dict[int, bool],
    util_weights: Dict[int, float],
    norms: Dict[int, float],
    exact_agg_dl: Dict[int, float],
    tau_taylor_norm_ratio: float = 2.0,
    committee_u_raw: Dict[int, float] | None = None,
    regime: str = "active_descent",
    u_raw_rel_frac: float = 0.15,
    random_audit_frac: float = 0.25,
    audit_seed: bytes = b"vrf",
    escalate_on_loss_increase: bool = False,
    escalation_margin: float = 0.0,
    num_honest: int = 18,
    is_honest_only: bool = False,
) -> Tuple[Dict[int, bool], Dict[int, float], Dict[str, object]]:
    """Exact-equivalent VRF spot-audit replay from precomputed exact 2/7-trimmed validation losses."""
    wids = sorted(accepted.keys())
    med_norm = float(np.median([norms[w] for w in wids])) if wids else 1.0
    norm_ratios = {w: norms[w] / max(med_norm, 1e-12) for w in wids}
    norm_disputed = [w for w in wids if accepted[w] and norm_ratios.get(w, 0.0) > tau_taylor_norm_ratio]
    rem_surv = [w for w in wids if accepted[w] and w not in norm_disputed]
    rand_disputed = _vrf_select_spot_audit_ids(rem_surv, random_audit_frac, audit_seed) if random_audit_frac > 0.0 else []
    disputed_ids = sorted(set(norm_disputed) | set(rand_disputed))
    accepted_out = dict(accepted)
    util_out = dict(util_weights)

    if not disputed_ids:
        return accepted_out, util_out, {"n_disputed": 0, "n_disputed_hon": 0, "n_disputed_adv": 0, "escalated": False, "extra_fwd_passes_per_val": 0}

    tau_disp = 0.0
    if regime == "active_descent" and committee_u_raw is not None:
        ref_ids = [w for w in wids if accepted[w] and w not in norm_disputed and committee_u_raw.get(w, 0.0) > 0.0]
        if not ref_ids:
            ref_ids = [w for w in wids if accepted[w] and committee_u_raw.get(w, 0.0) > 0.0]
        if ref_ids:
            tau_disp = max(0.0, u_raw_rel_frac * float(np.median([committee_u_raw[w] for w in ref_ids])))

    escalated = False
    if escalate_on_loss_increase and rand_disputed:
        if any(exact_agg_dl[w] < -abs(escalation_margin) for w in rand_disputed):
            esc_ids = [w for w in rem_surv if w not in disputed_ids]
            if esc_ids:
                disputed_ids = sorted(disputed_ids + esc_ids)
                escalated = True

    for w in disputed_ids:
        if exact_agg_dl[w] <= tau_disp:
            accepted_out[w] = False
            util_out[w] = 0.0

    n_hon = sum(1 for w in disputed_ids if (is_honest_only or w < num_honest))
    return accepted_out, util_out, {
        "n_disputed": len(disputed_ids),
        "n_disputed_hon": n_hon,
        "n_disputed_adv": len(disputed_ids) - n_hon,
        "escalated": escalated,
        "extra_fwd_passes_per_val": len(disputed_ids),
    }
