"""Cohesion pre-pruning for the Stage-1 geometric-median alignment gate.

Run with plain Python (no pytest needed):
    python -I tests/test_cohesion_prepruning.py

The synthetic cohort mirrors single-round 100-class ViT ALIE without pre-pruning: honest non-IID
updates are sparse and positive on each silo's own coordinates, while six collinear ALIE attackers
(mu - z * std) are anti-aligned with every honest update and drag the unpruned geometric median.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaugeguard.bilateral_sketch import (  # noqa: E402
    run_stage1_exact_factored_audit,
    run_stage1_forensic_audit,
)

N_HON, N_ADV, D = 18, 6, 32


def _alie_cohort(n_adv: int = N_ADV, k_active: int = 40, z: float = 1.0, seed: int = 0) -> Dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(N_HON):
        x = 0.05 * torch.randn(D * D, generator=g)
        idx = torch.randperm(D * D, generator=g)[:k_active]
        x[idx] += 0.5 + torch.rand(k_active, generator=g)
        rows.append(x)
    X = torch.stack(rows)
    alie = X.mean(0) - z * X.std(0)
    mats = {i: X[i].reshape(D, D) for i in range(N_HON)}
    for j in range(n_adv):
        mats[N_HON + j] = (alie + 1e-3 * torch.randn(D * D, generator=g)).reshape(D, D)
    return mats


def _honest_only(seed: int = 1) -> Dict[int, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {i: torch.randn(D, D, generator=g) for i in range(N_HON + N_ADV)}


def _run_both(mats: Dict[int, torch.Tensor], **kw):
    sketches = {w: {"l0": M} for w, M in mats.items()}
    adapters = {w: {"l0": (M.clone(), torch.eye(D))} for w, M in mats.items()}
    return (
        run_stage1_forensic_audit(sketches=sketches, **kw),
        run_stage1_exact_factored_audit(adapters=adapters, **kw),
    )


def test_unpruned_collinear_alie_hard_flags_honest() -> None:
    for res in _run_both(_alie_cohort(), cohesion_prepruning=False):
        hon_t1 = sum(res.tier1_hard_failed[w] for w in range(N_HON))
        assert hon_t1 >= N_HON - 2, hon_t1
        assert res.prepruned_ids == []


def test_prepruning_restores_honest_and_keeps_attackers_flagged() -> None:
    for res in _run_both(_alie_cohort(), cohesion_prepruning=True):
        assert sorted(res.prepruned_ids) == list(range(N_HON, N_HON + N_ADV))
        assert sum(res.tier1_hard_failed[w] for w in range(N_HON)) == 0
        assert all(res.passed[w] for w in range(N_HON))
        assert all(res.gate_hits[w]["cohesion"] for w in range(N_HON, N_HON + N_ADV))
        assert all(not res.passed[w] for w in range(N_HON, N_HON + N_ADV))


def test_sketch_and_exact_paths_agree() -> None:
    sk, ex = _run_both(_alie_cohort(), cohesion_prepruning=True)
    for w in sk.worker_ids:
        assert abs(sk.geo_cosine[w] - ex.geo_cosine[w]) < 1e-3, (w, sk.geo_cosine[w], ex.geo_cosine[w])


def test_no_coalition_leaves_results_unchanged() -> None:
    mats = _honest_only()
    off = _run_both(mats, cohesion_prepruning=False)
    on = _run_both(mats, cohesion_prepruning=True)
    for a, b in zip(off, on):
        assert b.prepruned_ids == []
        assert a.geo_cosine == b.geo_cosine
        assert a.tier1_hard_failed == b.tier1_hard_failed and a.passed == b.passed


def test_coalition_above_byzantine_budget_is_not_pruned() -> None:
    # 10 attackers among 28 workers exceed floor(28/3) = 9, so the coalition is not pruned.
    for res in _run_both(_alie_cohort(n_adv=10), cohesion_prepruning=True):
        assert res.prepruned_ids == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
