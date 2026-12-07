"""Heterogeneous-rank LoRA algebraic utilities, GL(r) gauge transforms, rank-lifting, and commitments."""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Tuple

import torch

AdapterDict = Dict[str, Tuple[torch.Tensor, torch.Tensor]]


def clone_adapter(adapter: AdapterDict, device: torch.device | str | None = None) -> AdapterDict:
    out: AdapterDict = {}
    for k, (B, A) in adapter.items():
        if device is None:
            out[k] = (B.detach().clone(), A.detach().clone())
        else:
            out[k] = (B.detach().to(device).clone(), A.detach().to(device).clone())
    return out


def effective_delta(B: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Materialize dense DeltaW = B @ A (only for ground-truth testing / baselines)."""
    return B @ A


def adapter_effective_frobenius_norm_sq(adapter: AdapterDict) -> float:
    """Exact ||BA||_F^2 = tr((B^T B)(A A^T)) in O((d_out + d_in) r^2) WITHOUT forming dense BA!"""
    total = 0.0
    for B, A in adapter.values():
        B32 = B.float()
        A32 = A.float()
        BtB = B32.T @ B32  # (r, r)
        AAt = A32 @ A32.T  # (r, r)
        total += float((BtB * AAt).sum().item())
    return max(total, 0.0)


def adapter_effective_inner_product(a1: AdapterDict, a2: AdapterDict) -> float:
    """Exact <B1 A1, B2 A2>_F = tr((B1^T B2)(A2 A1^T)) in O((d_out + d_in) r1 r2) without dense BA."""
    total = 0.0
    for k in a1:
        B1, A1 = a1[k][0].float(), a1[k][1].float()
        B2, A2 = a2[k][0].float(), a2[k][1].float()
        M1 = B1.T @ B2  # (r1, r2)
        M2 = A1 @ A2.T  # (r1, r2)
        total += float((M1 * M2).sum().item())
    return total


def exact_effective_distance(a1: AdapterDict, a2: AdapterDict) -> float:
    n1 = adapter_effective_frobenius_norm_sq(a1)
    n2 = adapter_effective_frobenius_norm_sq(a2)
    ip = adapter_effective_inner_product(a1, a2)
    return max(n1 + n2 - 2.0 * ip, 0.0) ** 0.5


def exact_effective_cosine(a1: AdapterDict, a2: AdapterDict, eps: float = 1e-12) -> float:
    n1 = adapter_effective_frobenius_norm_sq(a1) ** 0.5
    n2 = adapter_effective_frobenius_norm_sq(a2) ** 0.5
    if n1 < eps or n2 < eps:
        return 0.0
    return adapter_effective_inner_product(a1, a2) / (n1 * n2 + eps)


def sample_invertible_matrix(
    r: int,
    gen: torch.Generator,
    mode: str = "orthogonal",
    cond_target: float = 10.0,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample Q in GL(r) and its exact inverse Q^{-1}."""
    if mode == "orthogonal":
        M = torch.randn((r, r), generator=gen, dtype=torch.float64)
        U, _, Vt = torch.linalg.svd(M)
        Q = U @ Vt
        Q_inv = Q.T
    elif mode == "conditioned":
        M1 = torch.randn((r, r), generator=gen, dtype=torch.float64)
        M2 = torch.randn((r, r), generator=gen, dtype=torch.float64)
        U, _, _ = torch.linalg.svd(M1)
        V, _, _ = torch.linalg.svd(M2)
        # Geometrically spaced singular values from 1/sqrt(cond) to sqrt(cond)
        if r == 1:
            s = torch.tensor([cond_target], dtype=torch.float64)
        else:
            exps = torch.linspace(-0.5, 0.5, r, dtype=torch.float64)
            s = (cond_target ** exps)
        Q = (U * s.unsqueeze(0)) @ V.T
        Q_inv = (V * (1.0 / s).unsqueeze(0)) @ U.T
    else:
        raise ValueError(f"Unknown gauge mode: {mode}")
    return Q.to(dtype=torch.float32, device=device), Q_inv.to(dtype=torch.float32, device=device)


def apply_gauge_transform(
    adapter: AdapterDict,
    seed: int,
    mode: str = "conditioned",
    cond_target: float = 10.0,
) -> AdapterDict:
    """Apply (B_tilde, A_tilde) = (B Q, Q^{-1} A) per layer; leaves BA algebraically identical."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: AdapterDict = {}
    for k, (B, A) in adapter.items():
        r = B.shape[1]
        Q, Q_inv = sample_invertible_matrix(r, gen, mode=mode, cond_target=cond_target, device=B.device)
        out[k] = ((B.float() @ Q).to(B.dtype), (Q_inv @ A.float()).to(A.dtype))
    return out


def apply_dense_rank_lift(
    adapter: AdapterDict,
    target_rank: int,
    seed: int,
    cond_target: float = 5.0,
) -> AdapterDict:
    """Embed rank-r adapter into rank r' >= r, then rotate densely by Q in GL(r') so zero-padding is invisible."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out: AdapterDict = {}
    for k, (B, A) in adapter.items():
        d_out, r = B.shape
        d_in = A.shape[1]
        if target_rank < r:
            raise ValueError(f"target_rank ({target_rank}) must be >= current rank ({r})")
        if target_rank == r:
            B_pad, A_pad = B.float(), A.float()
        else:
            B_pad = torch.zeros((d_out, target_rank), dtype=torch.float32, device=B.device)
            A_pad = torch.zeros((target_rank, d_in), dtype=torch.float32, device=A.device)
            B_pad[:, :r] = B.float()
            A_pad[:r, :] = A.float()
        Q, Q_inv = sample_invertible_matrix(
            target_rank, gen, mode="conditioned", cond_target=cond_target, device=B.device
        )
        out[k] = ((B_pad @ Q).to(B.dtype), (Q_inv @ A_pad).to(A.dtype))
    return out


def canonical_qr_rebalance(B: torch.Tensor, A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rebalance (B, A) to minimal factor norm ||B||_F ||A||_F = sum(sigma_j) without changing BA."""
    B32 = B.float()
    A32 = A.float()
    QB, RB = torch.linalg.qr(B32, mode="reduced")
    QA, RA = torch.linalg.qr(A32.T, mode="reduced")
    core = RB @ RA.T  # (r, r)
    U, S, Vt = torch.linalg.svd(core, full_matrices=False)
    sqrt_S = torch.sqrt(torch.clamp(S, min=0.0))
    B_bal = (QB @ U) * sqrt_S.unsqueeze(0)
    A_bal = sqrt_S.unsqueeze(1) * (Vt @ QA.T)
    return B_bal.to(B.dtype), A_bal.to(A.dtype)


def flatten_factors(adapter: AdapterDict, layer_order: Iterable[str] | None = None) -> torch.Tensor:
    """Concatenate raw (B, A) parameters into a 1D vector (used by factor-space baselines)."""
    keys = list(layer_order) if layer_order is not None else sorted(adapter.keys())
    parts: List[torch.Tensor] = []
    for k in keys:
        B, A = adapter[k]
        parts.append(B.detach().float().reshape(-1))
        parts.append(A.detach().float().reshape(-1))
    return torch.cat(parts, dim=0)


def compute_commitment(adapter: AdapterDict, worker_id: int, round_idx: int, nonce: bytes) -> str:
    """Cryptographic SHA-256 commitment over canonical float32 byte representation of (B, A)."""
    h = hashlib.sha256()
    h.update(f"{worker_id}:{round_idx}:".encode("utf-8"))
    h.update(nonce)
    for k in sorted(adapter.keys()):
        B, A = adapter[k]
        h.update(k.encode("utf-8"))
        h.update(B.detach().cpu().float().contiguous().numpy().tobytes())
        h.update(A.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()
