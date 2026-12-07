"""Automated unit and invariant verification suite for GaugeGuard."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from gaugeguard import (
    BilateralSketcher,
    EconSimConfig,
    aggregate_gauge_aware_lora,
    apply_dense_rank_lift,
    apply_gauge_transform,
    apply_vrf_spot_audit_from_exact,
    capture_single_pass_probe,
    compute_commitment,
    compute_phase5_robust_weights,
    effective_delta,
    run_economic_and_sortition_sim,
    run_stage1_exact_factored_audit,
    run_stage1_forensic_audit,
    score_adapter_first_order,
    select_stage2_convergence_aware,
    sketch_distance,
    trimmed_median_abs_committee,
    trimmed_median_committee,
)
from gaugeguard.attacks import (
    make_calibrated_noise_free_rider,
    make_gauge_camouflaged_gap,
    make_gauge_cloned_free_rider,
    make_sign_flip_poison,
)
from gaugeguard.lora_ops import AdapterDict, adapter_effective_frobenius_norm_sq


def _random_adapter(shapes: dict[str, tuple[int, int]], rank: int, seed: int) -> AdapterDict:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {
        ln: (
            torch.randn((d_out, rank), generator=gen, dtype=torch.float32) * 0.05,
            torch.randn((rank, d_in), generator=gen, dtype=torch.float32) * 0.05,
        )
        for ln, (d_out, d_in) in shapes.items()
    }


def test_proposition1_gauge_and_rank_lift_invariance() -> None:
    """Proposition 1: Bilateral sketches and Stage-2 first-order utility are exact GL(r) and rank-lift invariants."""
    shapes = {"L0_q_proj": (64, 64), "L0_v_proj": (32, 64)}
    base_ad = _random_adapter(shapes, rank=4, seed=11)
    rot_ad = apply_gauge_transform(base_ad, seed=22, mode="conditioned", cond_target=20.0)
    lift_ad = apply_dense_rank_lift(base_ad, target_rank=16, seed=33, cond_target=4.0)

    rseed = b"prop1_test_round_seed_32_bytes!!"
    sketcher = BilateralSketcher(k1=24, k2=24, mode="rademacher")
    sk_base = sketcher.sketch_adapter(base_ad, rseed)
    sk_rot = sketcher.sketch_adapter(rot_ad, rseed)
    sk_lift = sketcher.sketch_adapter(lift_ad, rseed)

    assert sketch_distance(sk_base, sk_rot) < 1e-4
    assert sketch_distance(sk_base, sk_lift) < 1e-4

    # Verify Stage-2 directional utility invariance on a live linear layer
    torch.manual_seed(0)
    layer_q = nn.Linear(64, 64, bias=False)
    layer_v = nn.Linear(64, 32, bias=False)
    model = nn.ModuleDict({"L0_q_proj": layer_q, "L0_v_proj": layer_v})
    x = torch.randn(8, 64)
    probe = capture_single_pass_probe(
        model,
        {"L0_q_proj": layer_q, "L0_v_proj": layer_v},
        lambda m: (m["L0_q_proj"](x).pow(2).mean() + m["L0_v_proj"](x).pow(2).mean()),
        device=torch.device("cpu"),
    )
    u_base, uh_base = score_adapter_first_order(base_ad, probe, sketcher=sketcher, round_seed=rseed, adapter_sketch=sk_base)
    u_rot, uh_rot = score_adapter_first_order(rot_ad, probe, sketcher=sketcher, round_seed=rseed, adapter_sketch=sk_rot)
    u_lift, uh_lift = score_adapter_first_order(lift_ad, probe, sketcher=sketcher, round_seed=rseed, adapter_sketch=sk_lift)

    assert abs(u_base - u_rot) < 1e-4
    assert abs(u_base - u_lift) < 1e-4
    assert abs(uh_base - uh_rot) < 1e-4
    assert abs(uh_base - uh_lift) < 1e-4


def test_stage1_forensics_catches_sign_flip_gap_and_rank_lifted_clone() -> None:
    """Phase 3 Stage-1 catches sign flip, ill-conditioned GAP, and rank-lifted clones with 0 honest Tier-1 FP."""
    torch.manual_seed(7)
    shapes = {"L0.q": (64, 64), "L1.q": (64, 64), "L2.q": (64, 64)}
    base_dir = {ln: torch.randn(sh) * 0.05 for ln, sh in shapes.items()}
    ranks = [4, 8, 16, 32]
    adapters: dict[int, AdapterDict] = {}
    for w in range(18):
        r = ranks[w % 4]
        gen = torch.Generator(device="cpu").manual_seed(100 + w)
        ad = {}
        for ln, d in base_dir.items():
            mat = d + 0.15 * torch.randn(d.shape, generator=gen) * 0.05
            u, s, vt = torch.linalg.svd(mat, full_matrices=False)
            sq = torch.sqrt(s[:r].clamp_min(0.0))
            ad[ln] = (u[:, :r] * sq.unsqueeze(0), sq.unsqueeze(1) * vt[:r, :])
        adapters[w] = ad

    # Prior-round historical adapter (re-sketched under the current round seed)
    hist_ad = {}
    gen_h = torch.Generator(device="cpu").manual_seed(999)
    for ln, d in base_dir.items():
        mat = d + 0.15 * torch.randn(d.shape, generator=gen_h) * 0.05
        u, s, vt = torch.linalg.svd(mat, full_matrices=False)
        sq = torch.sqrt(s[:8].clamp_min(0.0))
        hist_ad[ln] = (u[:, :8] * sq.unsqueeze(0), sq.unsqueeze(1) * vt[:8, :])

    adapters[18] = make_sign_flip_poison(adapters[0], magnitude=1.0)
    adapters[19] = make_gauge_camouflaged_gap(adapters[1], seed=201, cond_target=50.0)
    adapters[20] = make_gauge_cloned_free_rider(hist_ad, seed=202, target_rank=32)

    rseed = b"stage1_test_seed_32_bytes_exact!"
    sketcher = BilateralSketcher(k1=32, k2=32, mode="rademacher")
    sketches = {w: sketcher.sketch_adapter(ad, rseed) for w, ad in adapters.items()}
    hist_sketches = [sketcher.sketch_adapter(hist_ad, rseed)]

    s1 = run_stage1_forensic_audit(sketches=sketches, adapters=adapters, history_sketches=hist_sketches, use_loo_geomed=True)
    assert all(not s1.tier1_hard_failed[w] for w in range(18))
    assert not s1.passed[18], "Sign flip should be rejected"
    assert not s1.passed[19], "Ill-conditioned GAP should be rejected"
    assert not s1.passed[20], "Rank-lifted replay/clone should be rejected"

    # Exact factored audit agrees on adversarial rejections
    s1_ex = run_stage1_exact_factored_audit(adapters=adapters, history_adapters=[hist_ad], use_loo_geomed=True)
    assert not s1_ex.passed[18] and not s1_ex.passed[19] and not s1_ex.passed[20]


def test_stage2_energy_snr_eq5_active_vs_converged_switch() -> None:
    """Verify exact Eq. (5) switch: active iff SNR_t > 1 AND mu_u > mu_act (0.005); otherwise converged with w_util=1.0."""
    s1_passed = {i: True for i in range(6)}
    # Case 1: Active descent (SNR > 1 and mu_u > 0.005) rejects negative signed outlier
    u_hat_act = {0: 0.08, 1: 0.09, 2: 0.085, 3: 0.082, 4: 0.079, 5: -0.02}
    u_raw_act = {i: v * 10.0 for i, v in u_hat_act.items()}
    eng_act = {i: abs(v) for i, v in u_hat_act.items()}
    acc_a, w_a, diag_a = select_stage2_convergence_aware(s1_passed, u_hat_act, u_raw_act, eng_act)
    assert diag_a["regime"] == "active_descent"
    assert all(acc_a[i] for i in range(5)) and not acc_a[5]
    assert all(w_a[i] == 1.0 for i in range(5))

    # Case 2: High SNR (> 1) BUT tiny cohort median (mu_u <= 0.005) -> MUST enter converged regime!
    u_hat_tiny = {0: 0.0030, 1: 0.0031, 2: 0.0032, 3: 0.0030, 4: 0.0031, 5: 0.0029}
    eng_tiny = {i: 0.03 for i in range(6)}
    acc_t, w_t, diag_t = select_stage2_convergence_aware(s1_passed, u_hat_tiny, u_hat_tiny, eng_tiny)
    assert diag_t["snr"] > 1.0 and diag_t["mu_u"] <= 0.005
    assert diag_t["regime"] == "converged_soft_weight"
    assert all(acc_t.values())
    assert all(w_t[i] == 1.0 for i in range(6)), "Default converged weight must be uniform 1.0"

    # Case 3: Converged regime keeps oscillating honest non-IID updates but energy gate catches noise free-rider
    u_hat_conv = {0: 0.02, 1: -0.015, 2: 0.01, 3: -0.02, 4: 0.005, 5: 0.0001}
    eng_conv = {0: 0.04, 1: 0.038, 2: 0.042, 3: 0.035, 4: 0.039, 5: 0.0002}
    acc_c, w_c, diag_c = select_stage2_convergence_aware(s1_passed, u_hat_conv, u_hat_conv, eng_conv)
    assert diag_c["regime"] == "converged_soft_weight"
    assert all(acc_c[i] for i in range(5)) and not acc_c[5]
    assert all(w_c[i] == 1.0 for i in range(5))


def test_vrf_spot_audit_escalation_and_commitments() -> None:
    """Verify deterministic commitment sensitivity and VRF spot-audit loss-increase escalation."""
    shapes = {"L0.q": (16, 16)}
    ad = _random_adapter(shapes, rank=4, seed=5)
    c1 = compute_commitment(ad, worker_id=0, round_idx=1, nonce=b"abc")
    c2 = compute_commitment(ad, worker_id=0, round_idx=1, nonce=b"abd")
    assert c1 != c2

    # Escalation triggers when a spot-audited survivor has strict exact loss increase (exact_agg_dl < 0)
    accepted = {i: True for i in range(8)}
    util_w = {i: 1.0 for i in range(8)}
    norms = {i: 1.0 for i in range(8)}
    exact_dl = {0: 0.1, 1: 0.1, 2: 0.1, 3: 0.1, 4: -0.2, 5: -0.2, 6: -0.2, 7: -0.2}
    acc_out, _, meta = apply_vrf_spot_audit_from_exact(
        accepted=accepted,
        util_weights=util_w,
        norms=norms,
        exact_agg_dl=exact_dl,
        tau_taylor_norm_ratio=2.0,
        random_audit_frac=0.5,
        audit_seed=b"test_escalation_seed",
        escalate_on_loss_increase=True,
        num_honest=4,
    )
    assert meta["escalated"] is True
    assert meta["extra_fwd_passes_per_val"] == 8
    assert all(acc_out[i] for i in range(4)) and all(not acc_out[i] for i in range(4, 8))


def test_phase5_clipped_slim_qr_svd_exact_aggregation() -> None:
    """Phase-5 norm clipping caps inflated updates at 1.5x median and slim QR-SVD matches dense weighted sum."""
    shapes = {"L0.q": (48, 32), "L1.v": (24, 32)}
    ads = {0: _random_adapter(shapes, 4, 1), 1: _random_adapter(shapes, 8, 2), 2: _random_adapter(shapes, 16, 3)}
    norms = {w: adapter_effective_frobenius_norm_sq(a) ** 0.5 for w, a in ads.items()}
    # Inflate worker 2's reported norm to 3x median -> weight must clip to 0.5
    med_n = sorted(norms.values())[1]
    inflated_norms = {0: med_n, 1: med_n, 2: 3.0 * med_n}
    wts = compute_phase5_robust_weights(
        accepted={0: True, 1: True, 2: True},
        norms=inflated_norms,
        residual_cohesion={0: 0.0, 1: 0.0, 2: 0.0},
        cohesion_zscore={0: 0.0, 1: 0.0, 2: 0.0},
    )
    assert abs(wts[0] - 1.0) < 1e-6 and abs(wts[2] - 0.5) < 1e-6

    # Slim QR-SVD at full rank >= sum(r_i) reproduces exact dense weighted sum
    agg_full = aggregate_gauge_aware_lora(ads, wts, target_ranks=32)
    w_sum = sum(wts.values())
    for ln in shapes:
        dense_expected = sum((wts[w] / w_sum) * effective_delta(*ads[w][ln]) for w in ads)
        dense_got = effective_delta(*agg_full[ln])
        assert float(torch.norm(dense_expected - dense_got).item()) < 1e-4

    # Heterogeneous readout emits exact target ranks
    readouts = aggregate_gauge_aware_lora(ads, wts, target_ranks={0: 4, 1: 8, 2: 16})
    assert readouts[0]["L0.q"][0].shape[1] == 4
    assert readouts[1]["L0.q"][0].shape[1] == 8
    assert readouts[2]["L0.q"][0].shape[1] == 16


def test_theorems3_and_4_protocol_economics_and_vrf_gini() -> None:
    """Theorems 3 & 4: Exact credit conservation, honest dominance, and selection-weight Gini below analytical ceiling."""
    cfg = EconSimConfig(
        num_servers=64,
        num_rounds=300,
        workers_per_round=24,
        committee_size=7,
        task_train_reward=120.0,
        slash_burn_frac=1.0,
        rep_floor=0.20,
        rep_cap=2.0,
        rep_gamma=0.5,
        seed=42,
    )
    res = run_economic_and_sortition_sim(cfg, committee_policy="capped_vrf")
    assert res["credit_conservation_error"] < 1e-9
    assert res["mean_net_profit_by_role"]["honest"] > 0.0
    assert res["mean_net_profit_by_role"]["byzantine_gap"] < 0.0
    assert res["mean_net_profit_by_role"]["lazy"] < 0.0
    assert res["mean_net_profit_by_role"]["gauge_clone"] < 0.0

    # Theorem 4 analytical ceiling: (sqrt(kappa_w) - 1) / (sqrt(kappa_w) + 1)
    kappa_w = cfg.rep_cap / (cfg.rep_floor ** cfg.rep_gamma)
    gini_ceiling = (math.sqrt(kappa_w) - 1.0) / (math.sqrt(kappa_w) + 1.0)
    assert res["selection_weight_gini_honest"] <= gini_ceiling + 1e-6


def test_trimmed_median_committee_resists_byzantine_validators() -> None:
    """2/7 trimmed median eliminates 2 adversarial score-inverting validators."""
    scores = {v: {0: 0.12 + 0.005 * v, 1: -0.05} for v in range(5)}
    scores[5] = {0: -1.0, 1: 1.0}
    scores[6] = {0: -1.0, 1: 1.0}
    med = trimmed_median_committee(scores, trim_fraction=2.0 / 7.0)
    eng = trimmed_median_abs_committee(scores, trim_fraction=2.0 / 7.0)
    assert 0.12 <= med[0] <= 0.145
    assert abs(med[1] - (-0.05)) < 1e-6
    assert 0.12 <= eng[0] <= 0.145
    assert abs(eng[1] - 0.05) < 1e-6


def test_sketch_distortion_shrinks_with_sketch_size():
    from gaugeguard.bilateral_sketch import measure_sketch_distortion

    torch.manual_seed(7)
    shapes = {"L0.q_proj": (96, 80), "L0.v_proj": (32, 80)}
    adapters = {
        w: {ln: (torch.randn(o, r) * 0.1, torch.randn(r, i) * 0.1) for ln, (o, i) in shapes.items()}
        for w, r in enumerate([4, 8, 16, 32] * 3)
    }
    small = measure_sketch_distortion(BilateralSketcher(k1=16, k2=16, mode="rademacher"), adapters)
    large = measure_sketch_distortion(BilateralSketcher(k1=256, k2=256, mode="rademacher"), adapters)
    assert small["num_adapters"] == 12 and small["num_layers"] == 2
    assert large["concat_dist_err"]["mean_pct"] < small["concat_dist_err"]["mean_pct"]
    assert large["per_layer_norm_err"]["mean_pct"] < small["per_layer_norm_err"]["mean_pct"]
