"""Closest 2024-2026 baseline defenses for fair collision/evasion benchmarking.

Includes:
  - Multi-Krum on raw LoRA factors (NeuralEdge baseline)
  - IndexGuard-style Top-K salient factor coordinate index overlap vetting (ICML)
  - SketchGuard-style flat commit-then-sketch screening on concatenated factor vectors (arXiv:2510.07922)
  - BALANCE-style peer-similarity screening on factors (CCS 2024)
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

import numpy as np
import torch

from .lora_ops import AdapterDict, flatten_factors


def _pad_factor_vectors(adapters: Dict[int, AdapterDict]) -> Tuple[List[int], torch.Tensor]:
    """Flatten raw (B, A) factors per worker; zero-pad to max dim if ranks are heterogeneous."""
    wids = sorted(adapters.keys())
    layer_order = sorted(next(iter(adapters.values())).keys())
    raw_vecs = [flatten_factors(adapters[w], layer_order).cpu() for w in wids]
    max_len = max(v.numel() for v in raw_vecs)
    padded = []
    for v in raw_vecs:
        if v.numel() < max_len:
            p = torch.zeros(max_len, dtype=torch.float32)
            p[: v.numel()] = v
            padded.append(p)
        else:
            padded.append(v)
    return wids, torch.stack(padded, dim=0)


def run_multi_krum_factors(
    adapters: Dict[int, AdapterDict],
    num_byzantine: int,
) -> Dict[int, bool]:
    """Multi-Krum on flattened raw LoRA factors (NeuralEdge baseline).

    Accepts the top (m - f) workers with lowest Krum distance score.
    """
    wids, X = _pad_factor_vectors(adapters)
    m = len(wids)
    f = min(num_byzantine, max(1, (m - 3) // 2))
    k_neighbors = max(1, m - f - 2)
    dists = torch.cdist(X, X, p=2) ** 2  # (m, m)
    scores = []
    for i in range(m):
        row = torch.sort(dists[i]).values
        # row[0] is self (0.0); sum closest k_neighbors peers
        scores.append((float(row[1 : 1 + k_neighbors].sum().item()), wids[i]))
    scores.sort(key=lambda x: x[0])
    keep = set(w for _, w in scores[: m - f])
    return {w: (w in keep) for w in wids}

def run_sketchguard_flat(
    adapters: Dict[int, AdapterDict],
    round_seed: bytes,
    sketch_dim: int = 2048,
    cos_thresh: float = 0.05,
    norm_high_ratio: float = 4.0,
) -> Dict[int, bool]:
    """SketchGuard-style flat commit-then-sketch screening on concatenated raw LoRA factor vectors.

    Projects flat factor vector x in R^D into R^{sketch_dim} via CountSketch seeded by round_seed,
    then screens peers by median cosine similarity & norm bounds in flat sketch space.
    """
    wids, X = _pad_factor_vectors(adapters)
    m, D = X.shape
    seed_int = int.from_bytes(hashlib.sha256(round_seed + b"flat").digest()[:8], "little") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(seed_int)
    buckets = torch.randint(0, sketch_dim, (D,), generator=gen, dtype=torch.long)
    signs = torch.randint(0, 2, (D,), generator=gen, dtype=torch.float32) * 2.0 - 1.0

    S = torch.zeros((m, sketch_dim), dtype=torch.float32)
    for i in range(m):
        S[i].index_add_(0, buckets, X[i] * signs)

    norms = S.norm(dim=1).clamp_min(1e-12)
    med_norm = float(torch.median(norms).item())
    U = S / norms.unsqueeze(1)
    ref = U.median(dim=0).values
    ref_norm = float(ref.norm().item()) + 1e-12

    accepted: Dict[int, bool] = {}
    for i, w in enumerate(wids):
        cos_sim = float(torch.dot(U[i], ref).item()) / ref_norm
        ok_norm = (norms[i].item() >= 0.15 * med_norm) and (norms[i].item() <= norm_high_ratio * med_norm)
        accepted[w] = bool(ok_norm and cos_sim >= cos_thresh)
    return accepted

def _exact_product_gram_matrix(
    adapters: Dict[int, AdapterDict],
    device: torch.device | None = None,
) -> Tuple[List[int], torch.Tensor]:
    """Compute exact m x m Gram matrix G[i, j] = <DeltaW_i, DeltaW_j>_F = sum_l tr((B_i^T B_j)(A_j A_i^T))
    in effective product space without ever storing all m dense d_out x d_in matrices simultaneously.
    Exactly invariant to GL(r_i) gauge transforms and heterogeneous ranks!
    """
    wids = sorted(adapters.keys())
    m = len(wids)
    layer_order = sorted(next(iter(adapters.values())).keys())
    if device is None:
        device = next(iter(adapters[wids[0]].values()))[0].device

    gram = torch.zeros((m, m), dtype=torch.float64, device="cpu")
    for lname in layer_order:
        Bs = [adapters[w][lname][0].detach().to(device=device, dtype=torch.float32) for w in wids]
        As = [adapters[w][lname][1].detach().to(device=device, dtype=torch.float32) for w in wids]
        for i in range(m):
            Bi, Ai = Bs[i], As[i]
            for j in range(i, m):
                Bj, Aj = Bs[j], As[j]
                # tr((Bi^T Bj)(Aj Ai^T)) = sum((Bi^T Bj) * (Ai Aj^T))
                val = float(((Bi.T @ Bj) * (Ai @ Aj.T)).sum().item())
                gram[i, j] += val
                if i != j:
                    gram[j, i] += val
    return wids, gram


def run_dense_multi_krum(
    adapters: Dict[int, AdapterDict],
    num_byzantine: int,
    device: torch.device | None = None,
) -> Dict[int, bool]:
    """Exact product-space Multi-Krum over materialized DeltaW_i = B_i A_i (GL(r) & cross-rank invariant).

    Represents the uncompressed O(m^2 d^2) product-space counterpart to factor-space Multi-Krum.
    """
    wids, gram = _exact_product_gram_matrix(adapters, device=device)
    m = len(wids)
    f = min(num_byzantine, max(1, (m - 3) // 2))
    k_neighbors = max(1, m - f - 2)
    diag = torch.diag(gram)
    sq_dists = (diag.unsqueeze(1) + diag.unsqueeze(0) - 2.0 * gram).clamp_min(0.0)
    scores = []
    for i in range(m):
        row = torch.sort(sq_dists[i]).values
        scores.append((float(row[1 : 1 + k_neighbors].sum().item()), wids[i]))
    scores.sort(key=lambda x: x[0])
    keep = set(w for _, w in scores[: m - f])
    return {w: (w in keep) for w in wids}


def run_dense_geomed_filter(
    adapters: Dict[int, AdapterDict],
    norm_low_ratio: float = 0.15,
    norm_high_ratio: float = 4.0,
    geo_cos_min: float = 0.05,
    max_iter: int = 25,
    device: torch.device | None = None,
) -> Dict[int, bool]:
    """Exact product-space Weiszfeld Geometric Median cosine & norm filter on unit-normalized DeltaW_i.

    Computes the exact Weiszfeld geometric median in the m-dimensional span of {DeltaW_i / ||DeltaW_i||_F}
    using exact Gram matrix G (mathematically identical to dense Weiszfeld in R^{sum d_out*d_in}, zero
    approximation, exact GL(r) invariance).
    """
    wids, gram = _exact_product_gram_matrix(adapters, device=device)
    m = len(wids)
    norms = torch.sqrt(torch.diag(gram).clamp_min(0.0))
    med_norm = float(torch.median(norms).item()) + 1e-12

    # Normalized Gram matrix C[i, j] = <u_i, u_j> where u_i = DeltaW_i / ||DeltaW_i||_F
    inv_n = torch.where(norms > 1e-12, 1.0 / norms, torch.zeros_like(norms))
    C = gram * inv_n.unsqueeze(1) * inv_n.unsqueeze(0)

    # Weiszfeld geometric median in span{u_1..u_m}: y = sum_k w_k u_k, ||u_i - y||^2 = 1 - 2 (C w)_i + w^T C w
    w_vec = torch.full((m,), 1.0 / m, dtype=torch.float64)
    for _ in range(max_iter):
        cw = C @ w_vec
        y_sq = float(torch.dot(w_vec, cw).item())
        d_sq = (1.0 - 2.0 * cw + y_sq).clamp_min(1e-12)
        inv_d = 1.0 / torch.sqrt(d_sq)
        w_new = inv_d / inv_d.sum()
        if float(torch.norm(w_new - w_vec).item()) < 1e-7:
            w_vec = w_new
            break
        w_vec = w_new

    cw = C @ w_vec
    y_norm = max(float(torch.dot(w_vec, cw).item()), 1e-12) ** 0.5
    geo_cos = cw / y_norm

    accepted: Dict[int, bool] = {}
    for i, w in enumerate(wids):
        ni = float(norms[i].item())
        ok_norm = (ni >= norm_low_ratio * med_norm) and (ni <= norm_high_ratio * med_norm)
        ok_cos = float(geo_cos[i].item()) >= geo_cos_min
        accepted[w] = bool(ok_norm and ok_cos)
    return accepted


def run_dense_fltrust_product(
    adapters: Dict[int, AdapterDict],
    root_u_raw: Dict[int, float],
    root_grad_norm: float,
    cos_min: float = 0.01,
    device: torch.device | None = None,
) -> Dict[int, bool]:
    """Product-space FLTrust (Cao et al., NDSS'21) trust bootstrapping using a clean root gradient G_root.

    Computes exact ReLU cosine trust score TS_i = max(0, <-G_root, DeltaW_i>_F / (||G_root||_F ||DeltaW_i||_F))
    in GL(r)-invariant product space. Accepts workers with TS_i > cos_min.
    """
    wids, gram = _exact_product_gram_matrix(adapters, device=device)
    norms = torch.sqrt(torch.diag(gram).clamp_min(0.0))
    accepted: Dict[int, bool] = {}
    for i, w in enumerate(wids):
        denom = float(norms[i].item()) * max(root_grad_norm, 1e-12) + 1e-12
        ts = max(0.0, float(root_u_raw[w]) / denom)
        accepted[w] = bool(ts > cos_min)
    return accepted


def run_norm_clipping_defense(
    adapters: Dict[int, AdapterDict],
    clip_mult: float = 1.5,
    hard_reject_mult: float = 4.0,
    device: torch.device | None = None,
) -> Tuple[Dict[int, bool], Dict[int, float]]:
    """Norm-clipping / norm-bounding baseline (Sun et al., 2019, 'Can You Really Backdoor FL?')
    in exact GL(r)-invariant effective product space DeltaW_i = B_i A_i.

    Returns:
      - accepted_map: binary outlier-rejection indicator (norm <= hard_reject_mult * med_norm)
        for direct TPR/FPR comparison alongside hard filters;
      - clip_weights: effective aggregation weights min(1.0, (clip_mult * med_norm) / ||DeltaW_i||_F)
        so aggregation applies exact norm clipping in product space!
    """
    wids, gram = _exact_product_gram_matrix(adapters, device=device)
    norms = torch.sqrt(torch.diag(gram).clamp_min(0.0))
    med_norm = float(torch.median(norms).item()) + 1e-12
    clip_bound = clip_mult * med_norm
    accepted: Dict[int, bool] = {}
    weights: Dict[int, float] = {}
    for i, w in enumerate(wids):
        ni = float(norms[i].item())
        accepted[w] = bool(ni <= hard_reject_mult * med_norm)
        weights[w] = min(1.0, clip_bound / max(ni, 1e-12)) if ni > 1e-12 else 0.0
    return accepted, weights


def run_flame_defense(
    adapters: Dict[int, AdapterDict],
    min_cluster_frac: float = 0.50,
    device: torch.device | None = None,
) -> Tuple[Dict[int, bool], Dict[int, float]]:
    """FLAME (Nguyen et al., USENIX Security 2022) adapted to exact GL(r)-invariant product space.

    1) Computes pairwise cosine distance D[i, j] = 1 - cos(DeltaW_i, DeltaW_j) via exact Gram matrix.
    2) Performs hierarchical average-linkage density clustering (equivalent to HDBSCAN majority-cluster
       selection when min_cluster_size = floor(m/2) + 1) to isolate the tightest majority cluster
       of size >= floor(m/2) + 1 with minimum internal diameter, discarding anomalous angular outliers.
    3) Clips surviving updates to the adaptive median Frobenius norm S_t = median_i ||DeltaW_i||_F.

    Returns (accepted_map, clipped_weights).
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    wids, gram = _exact_product_gram_matrix(adapters, device=device)
    m = len(wids)
    norms = torch.sqrt(torch.diag(gram).clamp_min(0.0))
    med_norm = float(torch.median(norms).item()) + 1e-12

    inv_n = torch.where(norms > 1e-12, 1.0 / norms, torch.zeros_like(norms))
    C = (gram * inv_n.unsqueeze(1) * inv_n.unsqueeze(0)).clamp(-1.0, 1.0).numpy()
    dist_mat = np.clip(1.0 - C, 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    dist_mat = 0.5 * (dist_mat + dist_mat.T)

    min_sz = max(2, int(m * min_cluster_frac) + 1)
    Z = linkage(squareform(dist_mat, checks=False), method="average")

    # Scan merge distances from tightest to loosest: first cluster reaching >= min_sz is the dense honest core!
    best_members: List[int] = list(range(m))
    # Merge thresholds in Z[:, 2]
    for h_val in np.unique(Z[:, 2]):
        labels = fcluster(Z, t=float(h_val) + 1e-12, criterion="distance")
        uniq, cnts = np.unique(labels, return_counts=True)
        max_idx = int(np.argmax(cnts))
        if int(cnts[max_idx]) >= min_sz:
            cid = uniq[max_idx]
            best_members = [i for i in range(m) if labels[i] == cid]
            break

    keep_set = set(wids[i] for i in best_members)
    accepted: Dict[int, bool] = {}
    weights: Dict[int, float] = {}
    for i, w in enumerate(wids):
        in_core = w in keep_set
        accepted[w] = bool(in_core)
        ni = float(norms[i].item())
        weights[w] = (min(1.0, med_norm / max(ni, 1e-12)) if (in_core and ni > 1e-12) else 0.0)
    return accepted, weights


def run_foolsgold_defense(
    adapters: Dict[int, AdapterDict],
    accept_thresh: float = 0.15,
    device: torch.device | None = None,
) -> Tuple[Dict[int, bool], Dict[int, float]]:
    """FoolsGold (Fung et al., RAID 2020) adapted to exact GL(r)-invariant product space.

    Penalizes sybil/colluding coalitions that submit abnormally high pairwise cosine similarity
    using maximum-similarity pardoning and logit-scaled trust weights alpha_i in [0, 1].
    """
    wids, gram = _exact_product_gram_matrix(adapters, device=device)
    m = len(wids)
    norms = torch.sqrt(torch.diag(gram).clamp_min(0.0))
    inv_n = torch.where(norms > 1e-12, 1.0 / norms, torch.zeros_like(norms))
    cs = (gram * inv_n.unsqueeze(1) * inv_n.unsqueeze(0)).clamp(-1.0, 1.0).numpy()
    np.fill_diagonal(cs, 0.0)

    # Max pairwise similarity per worker (clamped to [0, 1] per Fung et al. 2020)
    v = np.clip(np.max(cs, axis=1), 0.0, 1.0)
    cs_pard = cs.copy()
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if v[i] < v[j] and v[j] > 1e-12:
                cs_pard[i, j] *= v[i] / v[j]

    wv = 1.0 - np.clip(np.max(cs_pard, axis=1), 0.0, 1.0)
    wv = np.clip(wv, 0.0, 1.0)
    max_wv = float(np.max(wv))
    if max_wv > 1e-12:
        wv = wv / max_wv
    # Logit scaling (clamped away from 0 and 1)
    wv_c = np.clip(wv, 1e-4, 1.0 - 1e-4)
    alpha = np.log(wv_c / (1.0 - wv_c)) + 0.5
    alpha = np.clip(alpha, 0.0, 1.0)

    accepted = {w: bool(alpha[i] >= accept_thresh) for i, w in enumerate(wids)}
    weights = {w: float(alpha[i]) for i, w in enumerate(wids)}
    return accepted, weights


def run_sketchguard_product(
    adapters: Dict[int, AdapterDict],
    round_seed: bytes,
    k: int = 64,
    cos_thresh: float = 0.05,
    norm_low_ratio: float = 0.15,
    norm_high_ratio: float = 4.0,
) -> Dict[int, bool]:
    """Fair product-space SketchGuard comparator: applies post-commitment sketching in
    GL(r)-invariant product space DeltaW_i = B_i A_i via bilateral sketching, then applies
    SketchGuard's median cosine + norm screening (without Stage-1 clone/subspace/cohesion or Stage-2).
    """
    from .bilateral_sketch import BilateralSketcher, sketch_vector

    sketcher = BilateralSketcher(k1=k, k2=k, mode="rademacher")
    wids = sorted(adapters.keys())
    layer_order = sorted(next(iter(adapters.values())).keys())
    sks = {w: sketcher.sketch_adapter(adapters[w], round_seed) for w in wids}
    vecs = torch.stack([sketch_vector(sks[w], layer_order) for w in wids], dim=0)
    norms = vecs.norm(dim=1).clamp_min(1e-12)
    med_norm = float(torch.median(norms).item())
    U = vecs / norms.unsqueeze(1)
    ref = U.median(dim=0).values
    ref_norm = float(ref.norm().item()) + 1e-12
    accepted: Dict[int, bool] = {}
    for i, w in enumerate(wids):
        cos_sim = float(torch.dot(U[i], ref).item()) / ref_norm
        ok_norm = (norms[i].item() >= norm_low_ratio * med_norm) and (norms[i].item() <= norm_high_ratio * med_norm)
        accepted[w] = bool(ok_norm and cos_sim >= cos_thresh)
    return accepted
