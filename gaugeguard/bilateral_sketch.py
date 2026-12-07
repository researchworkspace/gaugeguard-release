"""Post-commitment VRF-seeded bilateral matrix-free sketching and Stage-1 forensic auditing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .lora_ops import AdapterDict

SketchDict = Dict[str, torch.Tensor]


def _seed_to_int(round_seed: bytes, layer_name: str, side: str) -> int:
    digest = hashlib.sha256(round_seed + layer_name.encode("utf-8") + side.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


class BilateralSketcher:
    """Matrix-free bilateral sketch Phi_l = (S_L B_l)(A_l S_R) in R^{k1 x k2}.

    Supports:
      - 'rademacher': dense scaled +/- 1/sqrt(k) operators (fastest batched matmul on GPU/MPS)
      - 'countsketch': O(d * r) memory-minimal sparse hashing operator (zero dense S_L/S_R allocation)
    """

    def __init__(
        self,
        k1: int = 64,
        k2: int = 64,
        mode: str = "rademacher",
        sparsity: int = 4,
    ) -> None:
        self.k1 = k1
        self.k2 = k2
        self.mode = mode
        self.sparsity = sparsity
        self._op_cache: Dict[Tuple[bytes, str, int, int, str], Tuple[torch.Tensor, ...]] = {}

    def _get_rademacher_ops(
        self, round_seed: bytes, layer_name: str, d_out: int, d_in: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_key = (round_seed, layer_name, d_out, d_in, str(device))
        if cache_key in self._op_cache:
            ops = self._op_cache[cache_key]
            return ops[0], ops[1]

        g_l = torch.Generator(device="cpu").manual_seed(_seed_to_int(round_seed, layer_name, "L"))
        g_r = torch.Generator(device="cpu").manual_seed(_seed_to_int(round_seed, layer_name, "R"))
        S_L = (torch.randint(0, 2, (self.k1, d_out), generator=g_l, dtype=torch.float32) * 2.0 - 1.0) / (
            self.k1 ** 0.5
        )
        S_R = (torch.randint(0, 2, (d_in, self.k2), generator=g_r, dtype=torch.float32) * 2.0 - 1.0) / (
            self.k2 ** 0.5
        )
        S_L = S_L.to(device)
        S_R = S_R.to(device)
        self._op_cache[cache_key] = (S_L, S_R)
        return S_L, S_R

    def _get_osnap_ops(
        self, round_seed: bytes, layer_name: str, d_out: int, d_in: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sparse OSNAP/CountSketch indices and signs: each coordinate hashes to `s` buckets."""
        cache_key = (round_seed, layer_name, d_out, d_in, f"osnap:{device}")
        if cache_key in self._op_cache:
            ops = self._op_cache[cache_key]
            return ops[0], ops[1], ops[2], ops[3]

        s = self.sparsity
        g_l = torch.Generator(device="cpu").manual_seed(_seed_to_int(round_seed, layer_name, "L"))
        g_r = torch.Generator(device="cpu").manual_seed(_seed_to_int(round_seed, layer_name, "R"))

        idx_l = torch.randint(0, self.k1, (d_out, s), generator=g_l, dtype=torch.long)
        sgn_l = (torch.randint(0, 2, (d_out, s), generator=g_l, dtype=torch.float32) * 2.0 - 1.0) / (s ** 0.5)

        idx_r = torch.randint(0, self.k2, (d_in, s), generator=g_r, dtype=torch.long)
        sgn_r = (torch.randint(0, 2, (d_in, s), generator=g_r, dtype=torch.float32) * 2.0 - 1.0) / (s ** 0.5)

        res = (idx_l.to(device), sgn_l.to(device), idx_r.to(device), sgn_r.to(device))
        self._op_cache[cache_key] = res
        return res

    def clear_cache(self) -> None:
        self._op_cache.clear()

    def sketch_layer(
        self, B: torch.Tensor, A: torch.Tensor, round_seed: bytes, layer_name: str
    ) -> torch.Tensor:
        """Compute Phi = (S_L B)(A S_R) in R^{k1 x k2} without materializing BA."""
        B32 = B.detach().float()
        A32 = A.detach().float()
        d_out, r = B32.shape
        d_in = A32.shape[1]
        device = B32.device

        if self.mode == "rademacher":
            S_L, S_R = self._get_rademacher_ops(round_seed, layer_name, d_out, d_in, device)
            LB = S_L @ B32  # (k1, r)
            AR = A32 @ S_R  # (r, k2)
            return LB @ AR  # (k1, k2)
        elif self.mode == "countsketch":
            idx_l, sgn_l, idx_r, sgn_r = self._get_osnap_ops(round_seed, layer_name, d_out, d_in, device)
            s = self.sparsity
            # LB[bucket, :] += sgn_l[i, j] * B[i, :]
            LB = torch.zeros((self.k1, r), dtype=torch.float32, device=device)
            for j in range(s):
                LB.index_add_(0, idx_l[:, j], B32 * sgn_l[:, j].unsqueeze(1))
            # AR[:, bucket] += sgn_r[i, j] * A[:, i] -> compute on A^T of shape (d_in, r)
            At = A32.T  # (d_in, r)
            RA = torch.zeros((self.k2, r), dtype=torch.float32, device=device)
            for j in range(s):
                RA.index_add_(0, idx_r[:, j], At * sgn_r[:, j].unsqueeze(1))
            return LB @ RA.T  # (k1, k2)
        else:
            raise ValueError(f"Unknown sketch mode: {self.mode}")

    def sketch_adapter(self, adapter: AdapterDict, round_seed: bytes) -> SketchDict:
        return {
            layer_name: self.sketch_layer(B, A, round_seed, layer_name)
            for layer_name, (B, A) in adapter.items()
        }


def sketch_vector(sketch: SketchDict, layer_order: Optional[List[str]] = None) -> torch.Tensor:
    keys = layer_order if layer_order is not None else sorted(sketch.keys())
    return torch.cat([sketch[k].reshape(-1) for k in keys], dim=0)


def sketch_norm(sketch: SketchDict) -> float:
    return float(sum(float((v * v).sum().item()) for v in sketch.values()) ** 0.5)


def sketch_distance(s1: SketchDict, s2: SketchDict) -> float:
    sq = sum(float(((s1[k] - s2[k]) ** 2).sum().item()) for k in s1)
    return sq ** 0.5


def sketch_cosine(s1: SketchDict, s2: SketchDict, eps: float = 1e-12) -> float:
    v1 = sketch_vector(s1)
    v2 = sketch_vector(s2)
    denom = float(v1.norm().item() * v2.norm().item()) + eps
    return float(torch.dot(v1, v2).item()) / denom


def geometric_median(vectors: torch.Tensor, max_iter: int = 30, eps: float = 1e-6) -> torch.Tensor:
    """Weiszfeld geometric median of rows in `vectors` (shape [m, D])."""
    y = vectors.median(dim=0).values
    for _ in range(max_iter):
        dists = torch.norm(vectors - y.unsqueeze(0), dim=1).clamp_min(eps)
        weights = 1.0 / dists
        y_new = (vectors * weights.unsqueeze(1)).sum(dim=0) / weights.sum()
        if torch.norm(y_new - y).item() < eps:
            return y_new
        y = y_new
    return y


@dataclass
class Stage1AuditResult:
    worker_ids: List[int]
    passed: Dict[int, bool]
    rejection_reasons: Dict[int, List[str]]
    norms: Dict[int, float]
    kappa_max_layer: Dict[int, float]
    clone_residual: Dict[int, float]
    geo_cosine: Dict[int, float]
    subspace_zscore: Dict[int, float]
    subspace_residual_max: Dict[int, float]
    residual_cohesion: Dict[int, float]
    cohesion_zscore: Dict[int, float]
    gate_hits: Dict[int, Dict[str, bool]]
    tier1_hard_failed: Dict[int, bool]
    tier2_soft_failed: Dict[int, bool]
    prepruned_ids: List[int] = field(default_factory=list)


def _cohesion_prepruning_mask(
    top_res_sim: np.ndarray,
    coh_z: np.ndarray,
    cohesion_cos_min: float,
    cohesion_z_max: float,
    prepruning_max_frac: float,
) -> Optional[np.ndarray]:
    """Return the cohesion-flagged coalition to exclude from GeoMed alignment, or None.

    Pre-pruning applies only to a coalition of at least two workers that stays within the
    Byzantine budget (at most ``floor(prepruning_max_frac * m)`` workers) and leaves at least
    three workers to form the median. It reuses the frozen cohesion thresholds unchanged.
    """
    m = int(top_res_sim.shape[0])
    mask = (top_res_sim >= cohesion_cos_min) & (coh_z > cohesion_z_max)
    n_flag = int(mask.sum())
    if n_flag < 2 or n_flag > int(np.floor(prepruning_max_frac * m)) or (m - n_flag) < 3:
        return None
    return mask


def run_stage1_forensic_audit(
    sketches: Dict[int, SketchDict],
    adapters: Optional[Dict[int, AdapterDict]] = None,
    history_sketches: Optional[List[SketchDict]] = None,
    tau_clone: float = 0.08,
    kappa_factor_limit: float = 6.0,
    norm_low_ratio: float = 0.15,
    norm_high_ratio: float = 4.0,
    geo_cos_min: float = -0.05,
    tier1_sign_floor: float = -0.20,
    subspace_z_max: float = 4.5,
    cohesion_z_max: float = 3.0,
    cohesion_cos_min: float = 0.35,
    consensus_rank_frac: float = 0.25,
    use_loo_geomed: bool = True,
    cohesion_prepruning: bool = False,
    prepruning_max_frac: float = 1.0 / 3.0,
    eps: float = 1e-9,
) -> Stage1AuditResult:
    """Run all four Stage-1 forensic checks purely in Phi-space (plus condition-ratio guard if revealed).

    With ``cohesion_prepruning`` the geometric-median alignment gate is recomputed after removing a
    residual-cohesion coalition, so collinear attackers (e.g. ALIE) cannot drag the median away from
    the honest cohort. Cohesion itself and all other gates are computed exactly as before.
    """
    wids = sorted(sketches.keys())
    layer_names = sorted(next(iter(sketches.values())).keys())
    m = len(wids)

    # 1. Norms and flattened sketch vectors
    vecs = torch.stack([sketch_vector(sketches[w], layer_names) for w in wids], dim=0)  # (m, D_sketch)
    norms_t = torch.norm(vecs, dim=1)
    norms = {w: float(norms_t[idx].item()) for idx, w in enumerate(wids)}
    med_norm = float(torch.median(norms_t).item()) + eps

    # 2. Factor condition-ratio guard kappa_{i,l} = (||B||_F ||A||_F) / (||Phi||_F + eps)
    # Normalized by sqrt(r_i) because balanced rank-r updates satisfy ||B||_F||A||_F <= sqrt(r)||BA||_F
    kappa_max_layer: Dict[int, float] = {}
    for w in wids:
        if adapters is not None and w in adapters:
            ratios = []
            for lname in layer_names:
                B, A = adapters[w][lname]
                r = B.shape[1]
                phi_n = float(sketches[w][lname].norm().item())
                prod_n = float(B.float().norm().item() * A.float().norm().item())
                ratios.append(prod_n / ((r ** 0.5) * phi_n + eps))
            kappa_max_layer[w] = float(max(ratios))
        else:
            kappa_max_layer[w] = 1.0

    # 3. Gauge-clone & stale-replay forensics (scale-invariant minimum residual)
    hist_vecs: List[torch.Tensor] = []
    if history_sketches:
        for hs in history_sketches:
            hist_vecs.append(sketch_vector(hs, layer_names).to(vecs.device))
    clone_residual: Dict[int, float] = {}
    for idx, w in enumerate(wids):
        vi = vecs[idx]
        vi_norm = float(vi.norm().item())
        if vi_norm < eps:
            clone_residual[w] = 0.0
            continue
        best_res = float("inf")
        # Compare against all peers j != i
        for jdx in range(m):
            if jdx == idx:
                continue
            vj = vecs[jdx]
            vj_sq = float(torch.dot(vj, vj).item())
            if vj_sq < eps:
                continue
            alpha = float(torch.dot(vi, vj).item()) / (vj_sq + eps)
            if alpha <= 0.0:
                continue
            res = float(torch.norm(vi - alpha * vj).item()) / (vi_norm + eps)
            if res < best_res:
                best_res = res
        # Compare against historical sketches
        for hv in hist_vecs:
            hv_sq = float(torch.dot(hv, hv).item())
            if hv_sq < eps:
                continue
            alpha = float(torch.dot(vi, hv).item()) / (hv_sq + eps)
            if alpha <= 0.0:
                continue
            res = float(torch.norm(vi - alpha * hv).item()) / (vi_norm + eps)
            if res < best_res:
                best_res = res
        clone_residual[w] = best_res

    # 4. Geometric-median cosine alignment in Phi-space (normalized vectors so big outliers cannot pull GeoMed).
    # Leave-one-out (LOO) Weiszfeld GeoMed removes the +1/(m ||g||) self-inclusion bias that otherwise pulls
    # low-cosine sign-flips toward zero and creates antipodal rank-4 exclusion cliffs.
    unit_vecs = vecs / norms_t.clamp_min(eps).unsqueeze(1)
    gmed = geometric_median(unit_vecs)
    gmed_norm = float(gmed.norm().item()) + eps
    w_dists = torch.norm(unit_vecs - gmed.unsqueeze(0), dim=1).clamp_min(1e-6)
    w_weisz = 1.0 / w_dists
    w_sum = w_weisz.sum()
    geo_cosine: Dict[int, float] = {}
    for idx, w in enumerate(wids):
        if norms[w] < eps:
            geo_cosine[w] = 0.0
        elif use_loo_geomed and m > 2:
            g_loo = (w_sum * gmed - w_weisz[idx] * unit_vecs[idx]) / (w_sum - w_weisz[idx]).clamp_min(eps)
            geo_cosine[w] = float(torch.dot(unit_vecs[idx], g_loo).item()) / (float(g_loo.norm().item()) + eps)
        else:
            geo_cosine[w] = float(torch.dot(unit_vecs[idx], gmed).item()) / gmed_norm

    # 5. Layer-wise orthogonal subspace residual r_perp(i, l) using Byzantine-resilient GeoMed consensus subspace
    # Using GeoMed of normalized peer sketches ensures < 1/3 colluding backdoor attackers CANNOT inject their
    # trigger into U_l. Self-centering r_perp(i, l) - median_{l'} r_perp(i, l') removes rank-heterogeneity bias
    # (honest rank-32 workers have uniformly higher tail energy across all layers, whereas stealth backdoors spike
    # sharply in targeted critical layers).
    layer_residuals: Dict[str, List[float]] = {lname: [] for lname in layer_names}
    for lname in layer_names:
        k1, k2 = sketches[wids[0]][lname].shape
        norm_mats = []
        for w in wids:
            M = sketches[w][lname]
            mn = M.norm().clamp_min(eps)
            norm_mats.append((M / mn).reshape(-1))
        stacked_vecs = torch.stack(norm_mats, dim=0)  # (m, k1*k2)
        gmed_mat = geometric_median(stacked_vecs).reshape(k1, k2)
        U_g, S_g, _ = torch.linalg.svd(gmed_mat, full_matrices=False)
        # Adaptive energy rank: capture 90% of GeoMed consensus energy (clamped to [2, k1//2])
        cum_e = torch.cumsum(S_g ** 2, dim=0) / (S_g ** 2).sum().clamp_min(eps)
        p_adapt = int(torch.searchsorted(cum_e, torch.tensor(0.90, device=cum_e.device)).item()) + 1
        p = max(2, min(k1 // 2, p_adapt))
        U_p = U_g[:, :p]  # (k1, p)
        for w in wids:
            M = sketches[w][lname]
            mn = float(M.norm().item())
            if mn < eps:
                layer_residuals[lname].append(1.0)
            else:
                proj = U_p @ (U_p.T @ M)
                r_perp = float(torch.norm(M - proj).item()) / (mn + eps)
                layer_residuals[lname].append(r_perp)

    # Self-center each worker across its own layers to cancel rank-induced tail differences,
    # then compute cross-worker robust MAD z-score per layer and take max across layers.
    raw_per_worker = np.zeros((m, len(layer_names)), dtype=np.float64)
    for l_idx, lname in enumerate(layer_names):
        raw_per_worker[:, l_idx] = np.array(layer_residuals[lname], dtype=np.float64)

    centered = raw_per_worker - np.median(raw_per_worker, axis=1, keepdims=True)
    z_per_worker = np.zeros_like(centered)
    for l_idx in range(len(layer_names)):
        vals = centered[:, l_idx]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        scale = max(mad, 0.025)
        z_per_worker[:, l_idx] = (vals - med) / scale

    subspace_zscore = {w: float(np.max(z_per_worker[idx])) for idx, w in enumerate(wids)}
    subspace_residual_max = {w: float(np.max(raw_per_worker[idx])) for idx, w in enumerate(wids)}

    # 6. Colluding Stealth-Backdoor Residual Cohesion in GL(r)-invariant Phi-space:
    # After subtracting each worker's projection onto the GeoMed clean direction `gmed`,
    # honest non-IID residuals point in diverse directions, whereas colluding backdoor workers
    # (even across heterogeneous ranks and random GL(r) gauge transforms) share the trigger residual!
    gmed_unit = gmed / gmed_norm
    proj_coeffs = (unit_vecs @ gmed_unit).unsqueeze(1)
    res_vecs = unit_vecs - proj_coeffs * gmed_unit.unsqueeze(0)
    res_norms = res_vecs.norm(dim=1).clamp_min(eps)
    res_unit = res_vecs / res_norms.unsqueeze(1)
    res_sim = res_unit @ res_unit.T  # (m, m)
    res_sim.fill_diagonal_(-1.0)
    # Top-2 nearest residual-neighbor mean cosine (detects coalitions of size >= 2..3)
    k_coh = min(2, max(1, m - 1))
    top_res_sim = torch.topk(res_sim, k=k_coh, dim=1).values.mean(dim=1).cpu().numpy()
    med_coh = float(np.median(top_res_sim))
    mad_coh = float(np.median(np.abs(top_res_sim - med_coh))) * 1.4826
    coh_z = (top_res_sim - med_coh) / max(mad_coh, 0.05)
    residual_cohesion = {w: float(top_res_sim[idx]) for idx, w in enumerate(wids)}

    # 7. Cohesion pre-pruning: re-evaluate GeoMed alignment without the cohesion coalition.
    prepruned_ids: List[int] = []
    prune_mask = (
        _cohesion_prepruning_mask(top_res_sim, coh_z, cohesion_cos_min, cohesion_z_max, prepruning_max_frac)
        if cohesion_prepruning
        else None
    )
    if prune_mask is not None:
        prepruned_ids = [w for idx, w in enumerate(wids) if prune_mask[idx]]
        keep_idx = [idx for idx in range(m) if not prune_mask[idx]]
        kept_vecs = unit_vecs[keep_idx]
        gmed_p = geometric_median(kept_vecs)
        wd_p = torch.norm(kept_vecs - gmed_p.unsqueeze(0), dim=1).clamp_min(1e-6)
        ww_p = 1.0 / wd_p
        ws_p = ww_p.sum()
        kept_pos = {idx: k for k, idx in enumerate(keep_idx)}
        for idx, w in enumerate(wids):
            if norms[w] < eps:
                geo_cosine[w] = 0.0
                continue
            if use_loo_geomed and idx in kept_pos:
                k = kept_pos[idx]
                g_ref = (ws_p * gmed_p - ww_p[k] * kept_vecs[k]) / (ws_p - ww_p[k]).clamp_min(eps)
            else:
                g_ref = gmed_p
            geo_cosine[w] = float(torch.dot(unit_vecs[idx], g_ref).item()) / (float(g_ref.norm().item()) + eps)

    # Combine forensic gates with explicit per-gate attribution & Tier-1 hard vs Tier-2 soft mapping:
    #   Tier-1 hard (publicly verifiable algebraic/cryptographic violations -> immediate bond slash):
    #     - ill_conditioned_gauge (kappa > kappa_max)
    #     - gauge_clone_or_replay (clone_residual < tau_clone)
    #     - extreme_norm_or_sign (norm < low or norm > high or geo_cosine < -0.10)
    #   Tier-2 soft (statistical geometric outliers -> zero reward, K-strike soft slash):
    #     - mild geo_alignment_outlier (-0.10 <= geo_cosine < tau_geo)
    #     - subspace_residual_anomaly (subspace_z > z_max)
    #     - colluding_residual_cohesion (coh >= coh_min and coh_z > coh_z_max)
    cohesion_zscore = {w: float(coh_z[idx]) for idx, w in enumerate(wids)}
    passed: Dict[int, bool] = {}
    reasons: Dict[int, List[str]] = {}
    gate_hits: Dict[int, Dict[str, bool]] = {}
    tier1_hard_failed: Dict[int, bool] = {}
    tier2_soft_failed: Dict[int, bool] = {}

    for idx, w in enumerate(wids):
        h_low = bool(norms[w] < norm_low_ratio * med_norm)
        h_high = bool(norms[w] > norm_high_ratio * med_norm)
        h_kappa = bool(kappa_max_layer[w] > kappa_factor_limit)
        h_clone = bool(clone_residual[w] < tau_clone and not h_low)
        h_geo = bool(geo_cosine[w] < geo_cos_min)
        h_sign = bool(geo_cosine[w] < tier1_sign_floor)
        h_sub = bool(subspace_zscore[w] > subspace_z_max)
        h_coh = bool(top_res_sim[idx] >= cohesion_cos_min and coh_z[idx] > cohesion_z_max)

        r_list: List[str] = []
        if h_low:
            r_list.append("low_norm_free_rider")
        if h_high:
            r_list.append("high_norm_poisoning")
        if h_kappa:
            r_list.append("ill_conditioned_gauge")
        if h_clone:
            r_list.append("gauge_clone_or_replay")
        if h_geo:
            r_list.append("geo_alignment_outlier")
        if h_sub:
            r_list.append("subspace_residual_anomaly")
        if h_coh:
            r_list.append("colluding_residual_cohesion")

        reasons[w] = r_list
        passed[w] = len(r_list) == 0
        gate_hits[w] = {
            "low_norm": h_low,
            "high_norm": h_high,
            "kappa": h_kappa,
            "clone": h_clone,
            "geo_cos": h_geo,
            "subspace": h_sub,
            "cohesion": h_coh,
        }
        tier1_hard_failed[w] = bool(h_low or h_high or h_kappa or h_clone or h_sign)
        tier2_soft_failed[w] = bool((not tier1_hard_failed[w]) and (h_geo or h_sub or h_coh))

    return Stage1AuditResult(
        worker_ids=wids,
        passed=passed,
        rejection_reasons=reasons,
        norms=norms,
        kappa_max_layer=kappa_max_layer,
        clone_residual=clone_residual,
        geo_cosine=geo_cosine,
        subspace_zscore=subspace_zscore,
        subspace_residual_max=subspace_residual_max,
        residual_cohesion=residual_cohesion,
        cohesion_zscore=cohesion_zscore,
        gate_hits=gate_hits,
        tier1_hard_failed=tier1_hard_failed,
        tier2_soft_failed=tier2_soft_failed,
        prepruned_ids=prepruned_ids,
    )


def run_stage1_exact_factored_audit(
    adapters: Dict[int, AdapterDict],
    history_adapters: Optional[List[AdapterDict]] = None,
    tau_clone: float = 0.08,
    kappa_factor_limit: float = 6.0,
    norm_low_ratio: float = 0.15,
    norm_high_ratio: float = 4.0,
    geo_cos_min: float = -0.05,
    tier1_sign_floor: float = -0.20,
    subspace_z_max: float = 4.5,
    cohesion_z_max: float = 3.0,
    cohesion_cos_min: float = 0.35,
    max_weiszfeld_iter: int = 30,
    use_loo_geomed: bool = True,
    cohesion_prepruning: bool = False,
    prepruning_max_frac: float = 1.0 / 3.0,
    eps: float = 1e-9,
    device: Optional[torch.device] = None,
) -> Stage1AuditResult:
    """GaugeGuard-Exact: identical Stage-1 forensic gates computed via exact factored
    Gram matrices tr((B_i^T B_j)(A_j A_i^T)) and slim QR-SVD in product space (zero sketch distortion,
    exact GL(r) invariance, O(m^2 (d_out+d_in) r^2) pairwise cost).
    """
    wids = sorted(adapters.keys())
    layer_names = sorted(next(iter(adapters.values())).keys())
    m = len(wids)
    if device is None:
        device = next(iter(adapters[wids[0]].values()))[0].device

    # Per-layer exact Gram matrices G_l[i, j] = <B_{i,l}A_{i,l}, B_{j,l}A_{j,l}>_F
    layer_grams: Dict[str, torch.Tensor] = {}
    total_gram = torch.zeros((m, m), dtype=torch.float64, device="cpu")
    for lname in layer_names:
        Bs = [adapters[w][lname][0].detach().to(device=device, dtype=torch.float32) for w in wids]
        As = [adapters[w][lname][1].detach().to(device=device, dtype=torch.float32) for w in wids]
        Gl = torch.zeros((m, m), dtype=torch.float64, device="cpu")
        for i in range(m):
            Bi, Ai = Bs[i], As[i]
            for j in range(i, m):
                Bj, Aj = Bs[j], As[j]
                val = float(((Bi.T @ Bj) * (Ai @ Aj.T)).sum().item())
                Gl[i, j] = val
                if i != j:
                    Gl[j, i] = val
        layer_grams[lname] = Gl
        total_gram += Gl

    # 1. Exact norms
    diag_sq = torch.diag(total_gram).clamp_min(0.0)
    norms_t = torch.sqrt(diag_sq)
    norms = {w: float(norms_t[idx].item()) for idx, w in enumerate(wids)}
    med_norm = float(torch.median(norms_t).item()) + eps

    # 2. Exact factor condition-ratio guard
    kappa_max_layer: Dict[int, float] = {}
    for idx, w in enumerate(wids):
        ratios = []
        for lname in layer_names:
            B, A = adapters[w][lname]
            r = B.shape[1]
            eff_n = max(float(layer_grams[lname][idx, idx].item()), 0.0) ** 0.5
            prod_n = float(B.float().norm().item() * A.float().norm().item())
            ratios.append(prod_n / ((r ** 0.5) * eff_n + eps))
        kappa_max_layer[w] = float(max(ratios))

    # 3. Exact gauge-clone & stale-replay residual (via exact inner products)
    hist_norms_sq: List[float] = []
    hist_ips: List[List[float]] = []  # [h_idx][w_idx]
    if history_adapters:
        for had in history_adapters:
            h_nsq = 0.0
            for lname in layer_names:
                Bh = had[lname][0].detach().to(device=device, dtype=torch.float32)
                Ah = had[lname][1].detach().to(device=device, dtype=torch.float32)
                h_nsq += float(((Bh.T @ Bh) * (Ah @ Ah.T)).sum().item())
            hist_norms_sq.append(max(h_nsq, 0.0))
            ips = []
            for w in wids:
                ip = 0.0
                for lname in layer_names:
                    Bi = adapters[w][lname][0].detach().to(device=device, dtype=torch.float32)
                    Ai = adapters[w][lname][1].detach().to(device=device, dtype=torch.float32)
                    Bh = had[lname][0].detach().to(device=device, dtype=torch.float32)
                    Ah = had[lname][1].detach().to(device=device, dtype=torch.float32)
                    ip += float(((Bi.T @ Bh) * (Ai @ Ah.T)).sum().item())
                ips.append(ip)
            hist_ips.append(ips)

    clone_residual: Dict[int, float] = {}
    for idx, w in enumerate(wids):
        vi_sq = float(diag_sq[idx].item())
        if vi_sq < eps * eps:
            clone_residual[w] = 0.0
            continue
        best_res = float("inf")
        for jdx in range(m):
            if jdx == idx:
                continue
            vj_sq = float(diag_sq[jdx].item())
            if vj_sq < eps * eps:
                continue
            ip = float(total_gram[idx, jdx].item())
            if ip <= 0.0:
                continue
            res_sq = max(vi_sq - (ip * ip) / (vj_sq + eps), 0.0)
            res = (res_sq ** 0.5) / ((vi_sq ** 0.5) + eps)
            if res < best_res:
                best_res = res
        for h_idx, h_sq in enumerate(hist_norms_sq):
            if h_sq < eps * eps:
                continue
            ip = hist_ips[h_idx][idx]
            if ip <= 0.0:
                continue
            res_sq = max(vi_sq - (ip * ip) / (h_sq + eps), 0.0)
            res = (res_sq ** 0.5) / ((vi_sq ** 0.5) + eps)
            if res < best_res:
                best_res = res
        clone_residual[w] = best_res

    # 4. Exact Weiszfeld geometric median cosine alignment in unit product space
    inv_n = torch.where(norms_t > eps, 1.0 / norms_t, torch.zeros_like(norms_t))
    C = total_gram * inv_n.unsqueeze(1) * inv_n.unsqueeze(0)
    w_vec = torch.full((m,), 1.0 / m, dtype=torch.float64)
    for _ in range(max_weiszfeld_iter):
        cw = C @ w_vec
        y_sq = float(torch.dot(w_vec, cw).item())
        d_sq = (1.0 - 2.0 * cw + y_sq).clamp_min(1e-12)
        inv_d = 1.0 / torch.sqrt(d_sq)
        w_new = inv_d / inv_d.sum()
        if float(torch.norm(w_new - w_vec).item()) < 1e-6:
            w_vec = w_new
            break
        w_vec = w_new
    cw = C @ w_vec
    y_sq_fin = max(float(torch.dot(w_vec, cw).item()), 1e-12)
    y_norm = y_sq_fin ** 0.5
    geo_cos_t = cw / y_norm
    if use_loo_geomed and m > 2:
        loo_num = cw - w_vec
        loo_den = torch.sqrt((y_sq_fin - 2.0 * w_vec * cw + w_vec * w_vec).clamp_min(1e-12))
        geo_cos_eval = loo_num / loo_den
    else:
        geo_cos_eval = geo_cos_t
    geo_cosine = {w: (0.0 if norms[w] < eps else float(geo_cos_eval[idx].item())) for idx, w in enumerate(wids)}

    # 5. Exact layer-wise self-centered subspace residual via slim QR-SVD of layer GeoMed
    raw_per_worker = np.zeros((m, len(layer_names)), dtype=np.float64)
    for l_idx, lname in enumerate(layer_names):
        Gl = layer_grams[lname]
        lnorms = torch.sqrt(torch.diag(Gl).clamp_min(0.0))
        linv = torch.where(lnorms > eps, 1.0 / lnorms, torch.zeros_like(lnorms))
        Cl = Gl * linv.unsqueeze(1) * linv.unsqueeze(0)
        wl = torch.full((m,), 1.0 / m, dtype=torch.float64)
        for _ in range(max_weiszfeld_iter):
            clw = Cl @ wl
            ysq = float(torch.dot(wl, clw).item())
            dsq = (1.0 - 2.0 * clw + ysq).clamp_min(1e-12)
            idist = 1.0 / torch.sqrt(dsq)
            wnew = idist / idist.sum()
            if float(torch.norm(wnew - wl).item()) < 1e-6:
                wl = wnew
                break
            wl = wnew
        # Form exact slim factors for layer GeoMed M_l = sum_j (wl_j / lnorms_j) B_{j,l} A_{j,l}
        B_blocks, A_blocks = [], []
        for j, w in enumerate(wids):
            coeff = float(wl[j].item() * linv[j].item())
            if coeff <= 0.0:
                continue
            sc = coeff ** 0.5
            B_blocks.append(adapters[w][lname][0].detach().to(device=device, dtype=torch.float32) * sc)
            A_blocks.append(adapters[w][lname][1].detach().to(device=device, dtype=torch.float32) * sc)
        B_cat = torch.cat(B_blocks, dim=1)
        A_cat = torch.cat(A_blocks, dim=0)
        QB, RB = torch.linalg.qr(B_cat, mode="reduced")
        QA, RA = torch.linalg.qr(A_cat.T, mode="reduced")
        U_c, S_g, _ = torch.linalg.svd(RB @ RA.T, full_matrices=False)
        cum_e = torch.cumsum(S_g ** 2, dim=0) / (S_g ** 2).sum().clamp_min(eps)
        p_adapt = int(torch.searchsorted(cum_e, torch.tensor(0.90, device=cum_e.device)).item()) + 1
        p = max(2, min(32, p_adapt, U_c.shape[1]))
        U_p = QB @ U_c[:, :p]  # (d_out, p)
        for idx, w in enumerate(wids):
            mn = float(lnorms[idx].item())
            if mn < eps:
                raw_per_worker[idx, l_idx] = 1.0
            else:
                Bi = adapters[w][lname][0].detach().to(device=device, dtype=torch.float32)
                Ai = adapters[w][lname][1].detach().to(device=device, dtype=torch.float32)
                UB = U_p.T @ Bi  # (p, r_i)
                proj_sq = float(((UB.T @ UB) * (Ai @ Ai.T)).sum().item())
                r_perp = max(1.0 - proj_sq / (mn * mn + eps), 0.0) ** 0.5
                raw_per_worker[idx, l_idx] = r_perp

    centered = raw_per_worker - np.median(raw_per_worker, axis=1, keepdims=True)
    z_per_worker = np.zeros_like(centered)
    for l_idx in range(len(layer_names)):
        vals = centered[:, l_idx]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        scale = max(mad, 0.025)
        z_per_worker[:, l_idx] = (vals - med) / scale
    subspace_zscore = {w: float(np.max(z_per_worker[idx])) for idx, w in enumerate(wids)}
    subspace_residual_max = {w: float(np.max(raw_per_worker[idx])) for idx, w in enumerate(wids)}

    # 6. Exact GeoMed-orthogonal residual cohesion via Gram matrix:
    # <e_i, e_j> = C[i, j] - geo_cos[i] * geo_cos[j]
    R_gram = C - torch.outer(geo_cos_t, geo_cos_t)
    r_norms = torch.sqrt(torch.diag(R_gram).clamp_min(1e-12))
    res_sim = R_gram / torch.outer(r_norms, r_norms)
    res_sim.fill_diagonal_(-1.0)
    k_coh = min(2, max(1, m - 1))
    top_res_sim = torch.topk(res_sim, k=k_coh, dim=1).values.mean(dim=1).cpu().numpy()
    med_coh = float(np.median(top_res_sim))
    mad_coh = float(np.median(np.abs(top_res_sim - med_coh))) * 1.4826
    coh_z = (top_res_sim - med_coh) / max(mad_coh, 0.05)
    residual_cohesion = {w: float(top_res_sim[idx]) for idx, w in enumerate(wids)}
    cohesion_zscore = {w: float(coh_z[idx]) for idx, w in enumerate(wids)}

    # 7. Cohesion pre-pruning: exact Weiszfeld over the non-coalition workers only.
    prepruned_ids: List[int] = []
    prune_mask = (
        _cohesion_prepruning_mask(top_res_sim, coh_z, cohesion_cos_min, cohesion_z_max, prepruning_max_frac)
        if cohesion_prepruning
        else None
    )
    if prune_mask is not None:
        prepruned_ids = [w for idx, w in enumerate(wids) if prune_mask[idx]]
        keep_t = torch.tensor([0.0 if prune_mask[idx] else 1.0 for idx in range(m)], dtype=torch.float64)
        w_p = keep_t / keep_t.sum()
        for _ in range(max_weiszfeld_iter):
            cw_p = C @ w_p
            y_sq_p = float(torch.dot(w_p, cw_p).item())
            d_sq_p = (1.0 - 2.0 * cw_p + y_sq_p).clamp_min(1e-12)
            inv_d_p = keep_t / torch.sqrt(d_sq_p)
            w_new_p = inv_d_p / inv_d_p.sum()
            if float(torch.norm(w_new_p - w_p).item()) < 1e-6:
                w_p = w_new_p
                break
            w_p = w_new_p
        cw_p = C @ w_p
        y_sq_p = max(float(torch.dot(w_p, cw_p).item()), 1e-12)
        if use_loo_geomed and m > 2:
            # Pruned workers carry zero weight, so the LOO formula reduces to the plain cosine for them.
            den_p = torch.sqrt((y_sq_p - 2.0 * w_p * cw_p + w_p * w_p).clamp_min(1e-12))
            geo_eval_p = (cw_p - w_p) / den_p
        else:
            geo_eval_p = cw_p / (y_sq_p ** 0.5)
        geo_cosine = {w: (0.0 if norms[w] < eps else float(geo_eval_p[idx].item())) for idx, w in enumerate(wids)}

    passed: Dict[int, bool] = {}
    reasons: Dict[int, List[str]] = {}
    gate_hits: Dict[int, Dict[str, bool]] = {}
    tier1_hard_failed: Dict[int, bool] = {}
    tier2_soft_failed: Dict[int, bool] = {}
    for idx, w in enumerate(wids):
        h_low = bool(norms[w] < norm_low_ratio * med_norm)
        h_high = bool(norms[w] > norm_high_ratio * med_norm)
        h_kappa = bool(kappa_max_layer[w] > kappa_factor_limit)
        h_clone = bool(clone_residual[w] < tau_clone and not h_low)
        h_geo = bool(geo_cosine[w] < geo_cos_min)
        h_sign = bool(geo_cosine[w] < tier1_sign_floor)
        h_sub = bool(subspace_zscore[w] > subspace_z_max)
        h_coh = bool(top_res_sim[idx] >= cohesion_cos_min and coh_z[idx] > cohesion_z_max)
        r_list: List[str] = []
        if h_low:
            r_list.append("low_norm_free_rider")
        if h_high:
            r_list.append("high_norm_poisoning")
        if h_kappa:
            r_list.append("ill_conditioned_gauge")
        if h_clone:
            r_list.append("gauge_clone_or_replay")
        if h_geo:
            r_list.append("geo_alignment_outlier")
        if h_sub:
            r_list.append("subspace_residual_anomaly")
        if h_coh:
            r_list.append("colluding_residual_cohesion")
        reasons[w] = r_list
        passed[w] = len(r_list) == 0
        gate_hits[w] = {
            "low_norm": h_low, "high_norm": h_high, "kappa": h_kappa,
            "clone": h_clone, "geo_cos": h_geo, "subspace": h_sub, "cohesion": h_coh,
        }
        tier1_hard_failed[w] = bool(h_low or h_high or h_kappa or h_clone or h_sign)
        tier2_soft_failed[w] = bool((not tier1_hard_failed[w]) and (h_geo or h_sub or h_coh))

    return Stage1AuditResult(
        worker_ids=wids,
        passed=passed,
        rejection_reasons=reasons,
        norms=norms,
        kappa_max_layer=kappa_max_layer,
        clone_residual=clone_residual,
        geo_cosine=geo_cosine,
        subspace_zscore=subspace_zscore,
        subspace_residual_max=subspace_residual_max,
        residual_cohesion=residual_cohesion,
        cohesion_zscore=cohesion_zscore,
        gate_hits=gate_hits,
        tier1_hard_failed=tier1_hard_failed,
        tier2_soft_failed=tier2_soft_failed,
        prepruned_ids=prepruned_ids,
    )


def measure_sketch_distortion(
    sketcher: "BilateralSketcher",
    adapters: Dict[int, AdapterDict],
    round_seed: bytes = b"s5_distortion_measure_0000000000",
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, float]]:
    """Empirical bilateral-sketch distortion on trained adapters (Table V distortion columns).

    Compares sketch norms and all C(m,2) pairwise sketch distances against exact factored
    Frobenius norms/distances tr((B_i^T B_j)(A_j A_i^T)), per layer and over the concatenated
    target layers. Same procedure and default seed as the Stage-5 measurement reported in the paper.
    """
    wids = sorted(adapters.keys())
    sks = {w: sketcher.sketch_adapter(adapters[w], round_seed) for w in wids}
    lnames = sorted(adapters[wids[0]].keys())

    def _f(t: torch.Tensor) -> torch.Tensor:
        return t.float().to(device) if device is not None else t.float()

    per_layer_norm_errs: List[float] = []
    per_layer_dist_errs: List[float] = []
    concat_norm_errs: List[float] = []
    concat_dist_errs: List[float] = []
    ex_n2 = {ln: {} for ln in lnames}
    sk_n2 = {ln: {} for ln in lnames}
    for ln in lnames:
        for w in wids:
            B, A = adapters[w][ln]
            Bf, Af = _f(B), _f(A)
            e2 = max(float(((Bf.T @ Bf) * (Af @ Af.T)).sum().item()), 1e-18)
            s2 = max(float((sks[w][ln].float() ** 2).sum().item()), 1e-18)
            ex_n2[ln][w] = e2
            sk_n2[ln][w] = s2
            per_layer_norm_errs.append(abs(s2 ** 0.5 - e2 ** 0.5) / (e2 ** 0.5))
    for w in wids:
        ex_tot = sum(ex_n2[ln][w] for ln in lnames) ** 0.5
        sk_tot = sum(sk_n2[ln][w] for ln in lnames) ** 0.5
        concat_norm_errs.append(abs(sk_tot - ex_tot) / max(ex_tot, 1e-12))
    for i, wi in enumerate(wids):
        for wj in wids[i + 1 :]:
            ex_d2_tot, sk_d2_tot = 0.0, 0.0
            for ln in lnames:
                Bi, Ai = adapters[wi][ln]
                Bj, Aj = adapters[wj][ln]
                ip = float(((_f(Bi).T @ _f(Bj)) * (_f(Ai) @ _f(Aj).T)).sum().item())
                ex_d2 = max(ex_n2[ln][wi] + ex_n2[ln][wj] - 2.0 * ip, 1e-18)
                diff = sks[wi][ln].float() - sks[wj][ln].float()
                sk_d2 = max(float((diff * diff).sum().item()), 1e-18)
                per_layer_dist_errs.append(abs(sk_d2 ** 0.5 - ex_d2 ** 0.5) / (ex_d2 ** 0.5))
                ex_d2_tot += ex_d2
                sk_d2_tot += sk_d2
            concat_dist_errs.append(abs(sk_d2_tot ** 0.5 - ex_d2_tot ** 0.5) / max(ex_d2_tot ** 0.5, 1e-12))

    def _summ(vals: List[float]) -> Dict[str, float]:
        arr = np.array(vals, dtype=np.float64) * 100.0
        return {
            "mean_pct": round(float(arr.mean()), 3),
            "p95_pct": round(float(np.percentile(arr, 95)), 3),
            "max_pct": round(float(arr.max()), 3),
        }

    sketcher.clear_cache()
    return {
        "num_adapters": len(wids),
        "num_layers": len(lnames),
        "per_layer_norm_err": _summ(per_layer_norm_errs),
        "per_layer_dist_err": _summ(per_layer_dist_errs),
        "concat_norm_err": _summ(concat_norm_errs),
        "concat_dist_err": _summ(concat_dist_errs),
    }
