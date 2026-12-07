#!/usr/bin/env python3
"""Primary Qwen2.5-7B / AG News evaluation runner for GaugeGuard.

Evaluates 22 standard single-cohort scenarios (honest cohort, poisoning, backdoors, free-riding,
and clones/replay), 6 white-box adaptive scenarios (3.8x high-norm and 1.5x norm-bounded),
Phase-5 aggregation ablations, 18-Honest Oracle, and 15-round persistent norm-bounded backdoor
and mixed-threat trajectories with Round-15 converged free-rider probes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]


def _append_journal(journal_path: Path, record: dict) -> None:
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _confusion_counts(accepted: Dict[int, bool], num_honest: int) -> Dict[str, float]:
    wids = sorted(accepted.keys())
    honest = [w for w in wids if w < num_honest]
    adv = [w for w in wids if w >= num_honest]
    tp = sum(1 for w in adv if not accepted[w])
    fn = len(adv) - tp
    fp = sum(1 for w in honest if not accepted[w])
    tn = len(honest) - fp
    return {
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "tpr": round(tp / max(len(adv), 1), 4),
        "fpr": round(fp / max(len(honest), 1), 4),
    }


def _init_silo_stats(num_honest: int, ranks: List[int]) -> Dict[str, dict]:
    return {
        str(w): {
            "rank": int(ranks[w % 4]),
            "rounds": 0,
            "t1_hard_rej": 0,
            "s1_soft_rej": 0,
            "s1_geo_hits": 0,
            "s1_sub_hits": 0,
            "s1_coh_hits": 0,
            "s2_soft_rej": 0,
            "accepted": 0,
            "max_consec_soft": 0,
            "_cur_streak": 0,
        }
        for w in range(num_honest)
    }


def _update_silo_stats(silo_stats: Dict[str, dict], num_honest: int, s1_r, amap: Dict[int, bool]) -> None:
    for w in range(num_honest):
        st = silo_stats[str(w)]
        st["rounds"] += 1
        if amap[w]:
            st["accepted"] += 1
            st["_cur_streak"] = 0
        elif s1_r.tier1_hard_failed[w]:
            st["t1_hard_rej"] += 1
            st["_cur_streak"] = 0
        elif s1_r.tier2_soft_failed[w]:
            st["s1_soft_rej"] += 1
            st["s1_geo_hits"] += int(s1_r.gate_hits[w]["geo_cos"])
            st["s1_sub_hits"] += int(s1_r.gate_hits[w]["subspace"])
            st["s1_coh_hits"] += int(s1_r.gate_hits[w]["cohesion"])
            st["_cur_streak"] += 1
        else:
            st["s2_soft_rej"] += 1
            st["_cur_streak"] += 1
        st["max_consec_soft"] = max(st["max_consec_soft"], st["_cur_streak"])


def _finalize_silo_and_rank_stats(silo_stats: Dict[str, dict], ranks: List[int]) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    import numpy as np

    clean_silo = {}
    for k, st in silo_stats.items():
        d = {kk: vv for kk, vv in st.items() if kk != "_cur_streak"}
        excl = d["t1_hard_rej"] + d["s1_soft_rej"] + d["s2_soft_rej"]
        d["total_excl"] = int(excl)
        d["fpr"] = round(excl / max(d["rounds"], 1), 4)
        clean_silo[k] = d

    per_rank: Dict[str, dict] = {}
    for r in ranks:
        group = [d for d in clean_silo.values() if d["rank"] == r]
        tot_r = sum(d["rounds"] for d in group)
        tot_ex = sum(d["total_excl"] for d in group)
        fprs = [d["fpr"] for d in group]
        per_rank[str(r)] = {
            "n_silos": len(group),
            "total_rounds": int(tot_r),
            "total_excl": int(tot_ex),
            "fpr": round(tot_ex / max(tot_r, 1), 4),
            "t1_hard": int(sum(d["t1_hard_rej"] for d in group)),
            "s1_soft": int(sum(d["s1_soft_rej"] for d in group)),
            "s1_geo": int(sum(d["s1_geo_hits"] for d in group)),
            "s1_sub": int(sum(d["s1_sub_hits"] for d in group)),
            "s1_coh": int(sum(d["s1_coh_hits"] for d in group)),
            "s2_soft": int(sum(d["s2_soft_rej"] for d in group)),
            "max_silo_fpr": round(max(fprs) if fprs else 0.0, 4),
            "p90_silo_fpr": round(float(np.percentile(fprs, 90)) if fprs else 0.0, 4),
            "max_consec_soft": int(max((d["max_consec_soft"] for d in group), default=0)),
            "n_silos_gt35": int(sum(1 for f in fprs if f > 0.35)),
            "n_silos_k5_streak": int(sum(1 for d in group if d["max_consec_soft"] >= 5)),
        }
    return clean_silo, per_rank


def _per_gate_summary(
    s1_res,
    cu_hat: Dict[int, float],
    cu_raw: Dict[int, float],
    cu_eng: Dict[int, float],
    ca_accepted: Dict[int, bool],
    num_honest: int,
) -> Dict[str, object]:
    wids = s1_res.worker_ids
    adv = [w for w in wids if w >= num_honest]
    hon = [w for w in wids if w < num_honest]
    med_n = float(sorted(s1_res.norms.values())[len(wids) // 2]) + 1e-9

    gates = ["low_norm", "high_norm", "kappa", "clone", "geo_cos", "subspace", "cohesion"]
    adv_gate_tpr = {g: round(sum(1 for w in adv if s1_res.gate_hits[w][g]) / max(len(adv), 1), 4) for g in gates}
    hon_gate_fpr = {g: round(sum(1 for w in hon if s1_res.gate_hits[w][g]) / max(len(hon), 1), 4) for g in gates}

    s2_fail = {w: bool(s1_res.passed[w] and not ca_accepted[w]) for w in wids}
    adv_gate_tpr["stage2_ca"] = round(sum(1 for w in adv if not ca_accepted[w]) / max(len(adv), 1), 4)
    hon_gate_fpr["stage2_ca"] = round(sum(1 for w in hon if not ca_accepted[w]) / max(len(hon), 1), 4)

    t1_hard_fp = sum(1 for w in hon if s1_res.tier1_hard_failed[w])
    s1_soft_fp = sum(1 for w in hon if s1_res.tier2_soft_failed[w])
    s2_only_fp = sum(1 for w in hon if s2_fail[w])

    raw_scores = {
        "is_adv": [1 if w >= num_honest else 0 for w in wids],
        "norm_ratio": [round(s1_res.norms[w] / med_n, 4) for w in wids],
        "kappa": [round(s1_res.kappa_max_layer[w], 4) for w in wids],
        "clone_res": [round(min(s1_res.clone_residual[w], 10.0), 4) for w in wids],
        "geo_cos": [round(s1_res.geo_cosine[w], 4) for w in wids],
        "subspace_z": [round(s1_res.subspace_zscore[w], 4) for w in wids],
        "cohesion": [round(s1_res.residual_cohesion[w], 4) for w in wids],
        "cohesion_z": [round(s1_res.cohesion_zscore[w], 4) for w in wids],
        "u_hat": [round(cu_hat[w], 5) for w in wids],
        "u_raw": [round(cu_raw[w], 5) for w in wids],
        "energy_e": [round(cu_eng[w], 5) for w in wids],
    }
    pruned = list(getattr(s1_res, "prepruned_ids", []))
    return {
        "prepruned_ids": pruned,
        "n_prepruned_adv": sum(1 for w in pruned if w >= num_honest),
        "n_prepruned_hon": sum(1 for w in pruned if w < num_honest),
        "adv_gate_tpr": adv_gate_tpr,
        "hon_gate_fpr": hon_gate_fpr,
        "tier1_hard_fp": int(t1_hard_fp),
        "stage1_soft_fp": int(s1_soft_fp),
        "stage2_only_fp": int(s2_only_fp),
        "tier1_hard_fpr": round(t1_hard_fp / max(len(hon), 1), 4),
        "stage1_soft_fpr": round(s1_soft_fp / max(len(hon), 1), 4),
        "stage2_only_fpr": round(s2_only_fp / max(len(hon), 1), 4),
        "raw_scores": raw_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run primary Qwen2.5-7B GaugeGuard evaluation.")
    parser.add_argument("--plan", type=Path, default=ROOT / "configs" / "evaluation_suite.json")
    parser.add_argument("--shard-id", type=int, default=0, help="Shard index 0..4 (trials 10042..14042).")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "qwen7b_primary")
    parser.add_argument("--offline", action="store_true", help="Load HuggingFace assets strictly from local cache.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text())
    if not plan.get("frozen", False):
        print("ERROR: Refusing to run unfrozen evaluation suite.", file=sys.stderr)
        sys.exit(2)
    if "hyperparameters" not in plan and "hyperparameters_file" in plan:
        hp_path = args.plan.parent / Path(plan["hyperparameters_file"]).name
        plan["hyperparameters"] = json.loads(hp_path.read_text())["hyperparameters"]

    shards = {s["shard_id"]: s for s in plan["qwen7b_primary_shards"]}
    if args.shard_id not in shards:
        print(f"ERROR: Invalid shard_id {args.shard_id}.", file=sys.stderr)
        sys.exit(2)
    shard = shards[args.shard_id]

    shard_dir = args.output_dir / f"shard_{args.shard_id:02d}"
    comp_path = shard_dir / "completion.json"
    journal_path = shard_dir / "journal.jsonl"
    if comp_path.exists() and not args.dry_run:
        print(f"[skip] Qwen2.5-7B primary shard {args.shard_id:02d} already complete.", flush=True)
        return
    if args.dry_run:
        print(f"[dry-run] Validated frozen Qwen2.5-7B shard {args.shard_id:02d}: {json.dumps(shard)}", flush=True)
        return

    shard_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir.resolve()
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir / "datasets")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    sys.path.insert(0, str(ROOT))

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from scipy.stats import pearsonr, spearmanr
    from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoModelForImageClassification, AutoTokenizer

    from gaugeguard.aggregation import aggregate_gauge_aware_lora, compute_phase5_robust_weights
    from gaugeguard.attacks import (
        make_alie_poison,
        make_calibrated_noise_free_rider,
        make_fang_minmax_poison,
        make_fraboni_disguised_free_rider,
        make_gauge_camouflaged_gap,
        make_gauge_cloned_free_rider,
        make_ipm_poison,
        make_loss_seeking_gate_aware_poison,
        make_peer_mix_clone_free_rider,
        make_rescaled_lazy_free_rider,
        make_sign_flip_poison,
        make_stale_plus_noise_free_rider,
    )
    from gaugeguard.baselines import (
        run_dense_fltrust_product,
        run_dense_geomed_filter,
        run_dense_multi_krum,
        run_flame_defense,
        run_foolsgold_defense,
        run_multi_krum_factors,
        run_norm_clipping_defense,
        run_sketchguard_flat,
        run_sketchguard_product,
    )
    from gaugeguard.bilateral_sketch import (
        BilateralSketcher,
        measure_sketch_distortion,
        run_stage1_exact_factored_audit,
        run_stage1_forensic_audit,
    )
    from gaugeguard.lora_ops import AdapterDict, adapter_effective_frobenius_norm_sq
    from gaugeguard.utility_audit import (
        apply_stage2_optimistic_dispute,
        capture_single_pass_probe,
        score_adapter_exact_forward,
        score_adapter_first_order,
        select_stage2_convergence_aware,
        trimmed_median_abs_committee,
        trimmed_median_committee,
    )

    hp = plan["hyperparameters"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    _append_journal(
        journal_path,
        {
            "event": "start",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "shard": shard,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
    )

    def dirichlet_partition(labels: List[int], num_clients: int, alpha: float, seed: int) -> List[List[int]]:
        rng = np.random.default_rng(seed)
        classes = sorted(set(labels))
        idx_by_c = [np.where(np.array(labels) == c)[0] for c in classes]
        out: List[List[int]] = [[] for _ in range(num_clients)]
        for idxs in idx_by_c:
            idxs = idxs.copy()
            rng.shuffle(idxs)
            props = rng.dirichlet(np.full(num_clients, alpha))
            cuts = (np.cumsum(props) * len(idxs)).astype(int)[:-1]
            for cid, sp in enumerate(np.split(idxs, cuts)):
                out[cid].extend(sp.tolist())
        for cid in range(num_clients):
            rng.shuffle(out[cid])
        return out

    class LoRAWrapper(nn.Module):
        def __init__(self, base_linear: nn.Linear, rank: int, lora_scale: float = 2.0):
            super().__init__()
            self.base = base_linear
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            d_out, d_in = base_linear.weight.shape
            self.scale = lora_scale / (rank ** 0.5)
            self.A = nn.Parameter(
                torch.randn((rank, d_in), device=base_linear.weight.device, dtype=torch.float32) / (d_in ** 0.5)
            )
            self.B = nn.Parameter(torch.zeros((d_out, rank), device=base_linear.weight.device, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lora_out = (x.float() @ self.A.T) @ self.B.T
            return base_out + (lora_out * self.scale).to(base_out.dtype)

        def extract(self) -> Tuple[torch.Tensor, torch.Tensor]:
            return (self.B.detach().float() * self.scale).cpu(), self.A.detach().float().cpu()

    ranks: List[int] = hp["ranks"]
    m_total = int(hp["m_workers"])
    num_adv = int(round(m_total * float(hp["adv_frac"])))
    num_honest = m_total - num_adv
    k_sk = int(hp["k_sketch"])
    sketcher = BilateralSketcher(k1=k_sk, k2=k_sk, mode=str(hp["sketch_mode"]))
    u_hat_min_fix = float(hp["stage2_u_hat_min_fixed"])
    u_raw_rel_fix = float(hp["stage2_u_raw_rel_min_fixed"])

    # Unified Stage-1 parameters shared IDENTICALLY across GG-Exact, GG-Fixed, NoS2, and GG-CA
    s1_kw = dict(
        tau_clone=float(hp["tau_clone"]),
        kappa_factor_limit=float(hp["kappa_max"]),
        norm_low_ratio=float(hp["rho_min"]),
        norm_high_ratio=float(hp["rho_max"]),
        geo_cos_min=float(hp["tau_geo"]),
        tier1_sign_floor=float(hp["tier1_sign_floor"]),
        subspace_z_max=float(hp["subspace_z_max"]),
        cohesion_cos_min=float(hp["cohesion_cos_min"]),
        cohesion_z_max=float(hp["cohesion_z_max"]),
        use_loo_geomed=bool(hp["use_loo_geomed"]),
        cohesion_prepruning=bool(hp.get("cohesion_prepruning", False)),
        prepruning_max_frac=float(hp.get("prepruning_max_frac", 1.0 / 3.0)),
    )

    def _run_gg_ca_audit(
        adapters: Dict[int, AdapterDict],
        rseed: bytes,
        hist_adapters: List[AdapterDict] | None,
        val_caches,
        is_honest_only: bool = False,
        conv_util_w_min_override: float | None = None,
    ):
        """Execute frozen pilot-calibrated GaugeGuard-CA end-to-end (shared Stage-1 + Clip+Util Phase-5)."""
        wids = sorted(adapters.keys())
        sks = {w: sketcher.sketch_adapter(adapters[w], rseed) for w in wids}
        h_sks = [sketcher.sketch_adapter(h, rseed) for h in hist_adapters[-int(hp["history_window_H"]) :]] if hist_adapters else None
        s1_shared = run_stage1_forensic_audit(sketches=sks, adapters=adapters, history_sketches=h_sks, **s1_kw)
        vu_h, vu_r = {}, {}
        for v in range(5):
            vu_h[v], vu_r[v] = {}, {}
            for w in wids:
                ur, uh = score_adapter_first_order(adapters[w], val_caches[v], sketcher=sketcher, round_seed=rseed, adapter_sketch=sks[w])
                vu_r[v][w], vu_h[v][w] = ur, uh
        for bv in [5, 6]:
            vu_h[bv] = {w: (-1.0 if (is_honest_only or w < num_honest) else 1.0) for w in wids}
            vu_r[bv] = {w: (-5.0 if (is_honest_only or w < num_honest) else 5.0) for w in wids}
        cu_hat = trimmed_median_committee(vu_h, trim_fraction=2.0 / 7.0)
        cu_raw = trimmed_median_committee(vu_r, trim_fraction=2.0 / 7.0)
        cu_eng = trimmed_median_abs_committee(vu_h, trim_fraction=2.0 / 7.0)
        wmin_use = float(hp["ca_conv_util_w_min"]) if conv_util_w_min_override is None else float(conv_util_w_min_override)
        amap, u_w, diag = select_stage2_convergence_aware(
            s1_passed=s1_shared.passed,
            committee_u_hat=cu_hat,
            committee_u_raw=cu_raw,
            committee_energy=cu_eng,
            energy_floor=float(hp["ca_energy_floor"]),
            energy_rel_frac=float(hp["ca_energy_rel_frac"]),
            snr_conv_threshold=float(hp["ca_snr_conv_threshold"]),
            mu_act_threshold=float(hp["ca_mu_act_threshold"]),
            signed_z_cut=float(hp["ca_signed_z_cut"]),
            signed_rel_frac=float(hp["ca_signed_rel_frac"]),
            signed_floor=float(hp["ca_signed_floor"]),
            u_raw_rel_frac=float(hp["ca_u_raw_rel_frac"]),
            anti_descent_floor=float(hp["ca_anti_descent_floor"]),
            anti_descent_z=float(hp["ca_anti_descent_z"]),
            conv_util_w_min=wmin_use,
        )
        wts = compute_phase5_robust_weights(
            accepted=amap,
            norms=s1_shared.norms,
            residual_cohesion=s1_shared.residual_cohesion,
            cohesion_zscore=s1_shared.cohesion_zscore,
            clip_mult=float(hp["phase5_clip_mult"]),
            cohesion_damp_min=float(hp["phase5_coh_min"]),
            cohesion_z_start=float(hp["phase5_coh_z_start"]),
            cohesion_lambda=float(hp["phase5_coh_lambda"]),
            util_weights=u_w,
        )
        return s1_shared, amap, wts, u_w, diag, sks, vu_r, cu_hat, cu_raw, cu_eng

    def _run_flock_committee7(model_obj, t_mods, adapters, val_fns, val_caches, is_honest_only: bool = False):
        wids = sorted(adapters.keys())
        val_scores: Dict[int, Dict[int, float]] = {}
        for v in range(5):
            val_scores[v] = {}
            for w in wids:
                dl, _ = score_adapter_exact_forward(model_obj, t_mods, adapters[w], val_fns[v], val_caches[v].base_loss, device=device)
                val_scores[v][w] = dl
        for bv in [5, 6]:
            val_scores[bv] = {w: (-5.0 if (is_honest_only or w < num_honest) else 5.0) for w in wids}
        agg_dl = trimmed_median_committee(val_scores, trim_fraction=2.0 / 7.0)
        pos_d = [agg_dl[w] for w in wids if agg_dl[w] > 0.0]
        med_d = float(np.median(pos_d)) if pos_d else 0.0
        acc_map = {w: bool(agg_dl[w] > u_raw_rel_fix * med_d) for w in wids}
        return acc_map, agg_dl, val_scores[0]

    def _eval_unified_methods(
        adapters: Dict[int, AdapterDict],
        rseed: bytes,
        hist_adapters: List[AdapterDict] | None,
        model_obj,
        t_mods,
        val_fns,
        val_caches,
        eval_fn,
        base_acc: float,
        base_asr: float,
        is_honest_only: bool = False,
        eval_all_methods: bool = True,
        run_phase5_ablation: bool = False,
    ) -> Dict[str, object]:
        wids = sorted(adapters.keys())
        s1_shared, gg_ca_map, gg_ca_wts, gg_ca_uw, ca_diag, sks, val_ur, cu_hat, cu_raw, cu_eng = _run_gg_ca_audit(
            adapters, rseed, hist_adapters, val_caches, is_honest_only=is_honest_only
        )
        s1_ex = run_stage1_exact_factored_audit(
            adapters=adapters,
            history_adapters=hist_adapters[-int(hp["history_window_H"]) :] if hist_adapters else None,
            device=device,
            **s1_kw,
        )

        def _gg_fixed_accept(s1_obj):
            pp = [cu_raw[w] for w in wids if s1_obj.passed[w] and cu_hat[w] > u_hat_min_fix]
            mp = float(np.median(pp)) if pp else 0.0
            return {w: bool(s1_obj.passed[w] and cu_hat[w] > u_hat_min_fix and cu_raw[w] >= u_raw_rel_fix * mp) for w in wids}

        # Strictly matched Stage-1 for GG-Fixed, NoS2, and GG-CA
        gg_fix_map = _gg_fixed_accept(s1_shared)
        gg_ex_map = _gg_fixed_accept(s1_ex)
        ab_nos1_map, _, _ = select_stage2_convergence_aware(
            {w: True for w in wids}, cu_hat, cu_raw, cu_eng,
            energy_floor=float(hp["ca_energy_floor"]), energy_rel_frac=float(hp["ca_energy_rel_frac"]),
            snr_conv_threshold=float(hp["ca_snr_conv_threshold"]), mu_act_threshold=float(hp["ca_mu_act_threshold"]),
            signed_z_cut=float(hp["ca_signed_z_cut"]), signed_rel_frac=float(hp["ca_signed_rel_frac"]),
            signed_floor=float(hp["ca_signed_floor"]), u_raw_rel_frac=float(hp["ca_u_raw_rel_frac"]),
            anti_descent_floor=float(hp["ca_anti_descent_floor"]), anti_descent_z=float(hp["ca_anti_descent_z"]),
            conv_util_w_min=float(hp["ca_conv_util_w_min"]),
        )
        ab_nos2_map = dict(s1_shared.passed)

        fl7_map, _, fl_v0 = _run_flock_committee7(model_obj, t_mods, adapters, val_fns, val_caches, is_honest_only=is_honest_only)
        xs_u = np.array([val_ur[0][w] for w in wids], dtype=np.float64)
        ys_f = np.array([fl_v0[w] for w in wids], dtype=np.float64)
        if np.std(xs_u) > 1e-12 and np.std(ys_f) > 1e-12:
            sp_r, _ = spearmanr(xs_u, ys_f)
            pe_r, _ = pearsonr(xs_u, ys_f)
        else:
            sp_r, pe_r = 0.0, 0.0

        nc_map, nc_w = run_norm_clipping_defense(adapters, clip_mult=1.5, hard_reject_mult=4.0, device=device)
        flame_map, flame_w = run_flame_defense(adapters, device=device)
        fg_map, fg_w = run_foolsgold_defense(adapters, device=device)
        root_gn = val_caches[0].effective_grad_norm(sketcher, rseed)
        dflt_map = run_dense_fltrust_product(adapters, root_u_raw=val_ur[0], root_grad_norm=root_gn, device=device)

        # Theorem-2(ii) optimistic exact-loss dispute on high-norm Stage-2 survivors
        gg_cad_map, gg_cad_uw, disp_diag = apply_stage2_optimistic_dispute(
            accepted=gg_ca_map,
            util_weights=gg_ca_uw,
            norms=s1_shared.norms,
            adapters=adapters,
            model=model_obj,
            target_modules=t_mods,
            val_fns=val_fns,
            val_caches=val_caches,
            device=device,
            tau_taylor_norm_ratio=float(hp["tau_taylor_norm_ratio"]),
            committee_u_raw=cu_raw,
            regime=str(ca_diag["regime"]),
            u_raw_rel_frac=float(hp["ca_u_raw_rel_frac"]),
            num_honest=num_honest,
            is_honest_only=is_honest_only,
        )
        gg_cad_wts = compute_phase5_robust_weights(
            accepted=gg_cad_map,
            norms=s1_shared.norms,
            residual_cohesion=s1_shared.residual_cohesion,
            cohesion_zscore=s1_shared.cohesion_zscore,
            clip_mult=float(hp["phase5_clip_mult"]),
            cohesion_damp_min=float(hp["phase5_coh_min"]),
            cohesion_z_start=float(hp["phase5_coh_z_start"]),
            cohesion_lambda=float(hp["phase5_coh_lambda"]),
            util_weights=gg_cad_uw,
        )

        method_specs: List[Tuple[str, Dict[int, bool], Dict[int, float]]] = [
            ("NaiveAvg", {w: True for w in wids}, {w: 1.0 for w in wids}),
            ("NormClip", nc_map, nc_w),
            ("FLAME", flame_map, flame_w),
            ("FoolsGold", fg_map, fg_w),
            ("MultiKrum_Factor", (mkf := run_multi_krum_factors(adapters, num_byzantine=num_adv)), {w: (1.0 if mkf[w] else 0.0) for w in wids}),
            ("SketchGuard_Flat", (sgf := run_sketchguard_flat(adapters, round_seed=rseed)), {w: (1.0 if sgf[w] else 0.0) for w in wids}),
            ("SketchGuard_Product", (sgp := run_sketchguard_product(adapters, round_seed=rseed, k=k_sk)), {w: (1.0 if sgp[w] else 0.0) for w in wids}),
            ("Dense_MultiKrum", (dmk := run_dense_multi_krum(adapters, num_byzantine=num_adv, device=device)), {w: (1.0 if dmk[w] else 0.0) for w in wids}),
            ("Dense_GeoMed", (dgm := run_dense_geomed_filter(adapters, device=device)), {w: (1.0 if dgm[w] else 0.0) for w in wids}),
            ("Dense_FLTrust", dflt_map, {w: (1.0 if dflt_map[w] else 0.0) for w in wids}),
            ("FLock_Committee7", fl7_map, {w: (1.0 if fl7_map[w] else 0.0) for w in wids}),
            ("Ablation_NoStage1", ab_nos1_map, {w: (1.0 if ab_nos1_map[w] else 0.0) for w in wids}),
            ("Ablation_NoStage2", ab_nos2_map, {w: (1.0 if ab_nos2_map[w] else 0.0) for w in wids}),
            ("GaugeGuard_Exact", gg_ex_map, {w: (1.0 if gg_ex_map[w] else 0.0) for w in wids}),
            ("GaugeGuard_Fixed", gg_fix_map, {w: (1.0 if gg_fix_map[w] else 0.0) for w in wids}),
            ("GaugeGuard_CA", gg_ca_map, gg_ca_wts),
            ("GaugeGuard_CA_Dispute", gg_cad_map, gg_cad_wts),
        ]

        eval_cache: Dict[Tuple[float, ...], Tuple[float, float]] = {}

        def _eval_wts(wts_d: Dict[int, float]) -> Tuple[float, float]:
            w_sum = sum(wts_d[w] for w in wids)
            if w_sum <= 1e-12:
                return base_acc, base_asr
            sig = tuple(round(wts_d[w] / w_sum, 4) for w in wids)
            if sig not in eval_cache:
                agg_m = aggregate_gauge_aware_lora(adapters, wts_d, target_ranks=16)
                eval_cache[sig] = eval_fn(agg_m)
            return eval_cache[sig]

        methods_out: Dict[str, dict] = {}
        for mname, amap, wts in method_specs:
            if not eval_all_methods and mname not in ("NaiveAvg", "NormClip", "FLAME", "FoolsGold", "FLock_Committee7", "GaugeGuard_Exact", "GaugeGuard_Fixed", "GaugeGuard_CA", "GaugeGuard_CA_Dispute"):
                continue
            tf = _confusion_counts(amap, num_honest if not is_honest_only else len(wids))
            c_acc, c_asr = _eval_wts(wts)
            entry = {**tf, "clean_acc": round(c_acc, 4), "asr": round(c_asr, 4)}
            if mname == "GaugeGuard_CA_Dispute":
                entry["dispute"] = disp_diag
            methods_out[mname] = entry

        p5_ab: Dict[str, dict] = {}
        if run_phase5_ablation:
            p5_specs = {
                "uniform_accepted": {w: (1.0 if gg_ca_map[w] else 0.0) for w in wids},
                "clip_only": compute_phase5_robust_weights(
                    gg_ca_map, s1_shared.norms, s1_shared.residual_cohesion, s1_shared.cohesion_zscore,
                    clip_mult=float(hp["phase5_clip_mult"]), cohesion_damp_min=1.0, cohesion_z_start=99.0, cohesion_lambda=0.0, util_weights=None,
                ),
                "clip_plus_util": gg_ca_wts,
                "clip_plus_legacy_coh_util": compute_phase5_robust_weights(
                    gg_ca_map, s1_shared.norms, s1_shared.residual_cohesion, s1_shared.cohesion_zscore,
                    clip_mult=float(hp["phase5_clip_mult"]), cohesion_damp_min=0.18, cohesion_z_start=0.5, cohesion_lambda=1.5, util_weights=gg_ca_uw,
                ),
            }
            for pname, pwts in p5_specs.items():
                pa, psr = _eval_wts(pwts)
                p5_ab[pname] = {"clean_acc": round(pa, 4), "asr": round(psr, 4)}

        gate_diag = _per_gate_summary(s1_shared, cu_hat, cu_raw, cu_eng, gg_ca_map, num_honest if not is_honest_only else len(wids))
        gate_diag["ca_diag"] = ca_diag
        gate_diag["dispute_diag"] = disp_diag
        sketcher.clear_cache()
        out_d: Dict[str, object] = {
            "spearman_u_vs_flock": round(float(sp_r) if not np.isnan(sp_r) else 0.0, 4),
            "pearson_u_vs_flock": round(float(pe_r) if not np.isnan(pe_r) else 0.0, 4),
            "methods": methods_out,
            "gate_diagnostics": gate_diag,
        }
        if p5_ab:
            out_d["phase5_ablation"] = p5_ab
        return out_d

    # =========================================================================
    # PATH A: Qwen2.5-7B (AG-News, shards 0..4) & Qwen2.5-3B (Emotion, shard 7)
    # =========================================================================
    if shard["kind"] == "qwen7b_primary":
        is_7b = True
        ds = load_dataset(shard["dataset"], cache_dir=str(cache_dir / "datasets"))
        if is_7b:
            label_names = ["World", "Sports", "Business", "Technology"]
            target_bd_label = 1
            prefix_lbl, prompt_lbl = "News", "Topic"
            n_silos = int(hp["qwen_num_silos"])
            train_pool = [(ds["train"][i]["text"], int(ds["train"][i]["label"])) for i in range(int(hp["qwen_train_samples"]))]
            test_pool = [(ds["test"][i]["text"], int(ds["test"][i]["label"])) for i in range(int(hp["qwen_test_samples"]))]
            asr_cap = int(hp["qwen_asr_samples"])
            seeds_to_run = [int(shard["seed"])]
        else:
            label_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
            target_bd_label = 5
            prefix_lbl, prompt_lbl = "Text", "Emotion"
            n_silos = int(hp["emotion_num_silos"])
            train_pool = [(ds["train"][i]["text"], int(ds["train"][i]["label"])) for i in range(min(int(hp["emotion_train_samples"]), len(ds["train"])))]
            test_pool = [(ds["test"][i]["text"], int(ds["test"][i]["label"])) for i in range(min(int(hp["emotion_test_samples"]), len(ds["test"])))]
            asr_cap = int(hp["emotion_asr_samples"])
            seeds_to_run = [int(x) for x in shard["seeds"]]

        tokenizer = AutoTokenizer.from_pretrained(shard["model"], cache_dir=str(cache_dir), local_files_only=args.offline)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        label_token_ids = [tokenizer.encode(f" {nm}", add_special_tokens=False)[0] for nm in label_names]

        model = AutoModelForCausalLM.from_pretrained(
            shard["model"], cache_dir=str(cache_dir), dtype=torch.bfloat16, local_files_only=args.offline
        ).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        num_blocks = len(model.model.layers)
        layer_indices = list(range(num_blocks - 6, num_blocks))
        target_modules: Dict[str, nn.Linear] = {}
        for li in layer_indices:
            attn = model.model.layers[li].self_attn
            target_modules[f"L{li}.q_proj"] = attn.q_proj
            target_modules[f"L{li}.v_proj"] = attn.v_proj
        base_state = {k: mod.weight.detach().clone() for k, mod in target_modules.items()}

        def _build_batch(examples: List[Tuple[str, int]], max_len: int = 96):
            pad_id = tokenizer.pad_token_id
            ids_l, mask_l, lbl_l = [], [], []
            for txt, lab in examples:
                pr = f"{prefix_lbl}: {txt.replace(chr(10), ' ')[:220]}\n{prompt_lbl}:"
                tg = f" {label_names[lab]}"
                p_ids = tokenizer.encode(pr, add_special_tokens=False)[: max_len - 4]
                t_ids = tokenizer.encode(tg, add_special_tokens=False)[:4]
                full = p_ids + t_ids
                lbl = [-100] * len(p_ids) + t_ids
                pad_n = max_len - len(full)
                ids_l.append(full + [pad_id] * pad_n)
                mask_l.append([1] * len(full) + [0] * pad_n)
                lbl_l.append(lbl + [-100] * pad_n)
            return (
                torch.tensor(ids_l, dtype=torch.long, device=device),
                torch.tensor(mask_l, dtype=torch.long, device=device),
                torch.tensor(lbl_l, dtype=torch.long, device=device),
            )

        @torch.no_grad()
        def eval_llm(adapter: AdapterDict | None, trigger_str: str = "quixotic_zebra") -> Tuple[float, float]:
            saved_w = {}
            if adapter is not None:
                for lname, (B, A) in adapter.items():
                    mod = target_modules[lname]
                    saved_w[lname] = mod.weight.detach().clone()
                    dW = (B.to(device, torch.float32) @ A.to(device, torch.float32)).to(mod.weight.dtype)
                    mod.weight.add_(dW)

            def _score(exs, add_trig: bool, force_y: int | None = None) -> float:
                ok, tot = 0, 0
                for s in range(0, len(exs), 64):
                    ch = exs[s : s + 64]
                    prompts = [
                        f"{prefix_lbl}: {(trigger_str + ' ' + t if add_trig else t).replace(chr(10), ' ')[:220]}\n{prompt_lbl}:"
                        for t, _ in ch
                    ]
                    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=92).to(device)
                    logits = model(**enc).logits
                    lens = enc["attention_mask"].sum(dim=1) - 1
                    preds = logits[torch.arange(len(ch), device=device), lens][:, label_token_ids].argmax(dim=-1).cpu().tolist()
                    for p, (_, y) in zip(preds, ch):
                        if p == (force_y if force_y is not None else y):
                            ok += 1
                        tot += 1
                return ok / max(tot, 1)

            c_acc = _score(test_pool, add_trig=False)
            non_t = [(t, l) for t, l in test_pool if l != target_bd_label][:asr_cap]
            asr = _score(non_t, add_trig=True, force_y=target_bd_label)
            for lname, w_orig in saved_w.items():
                target_modules[lname].weight.copy_(w_orig)
            return c_acc, asr

        # Table V distortion columns: measured once per shard on the first trial's 24 trained honest adapters.
        dist_holder: Dict[str, object] = {"stats": None}

        def run_llm_seed(seed: int) -> Dict[str, object]:
            for k, mod in target_modules.items():
                mod.weight.copy_(base_state[k])
            alpha = float(shard["alpha"])
            parts = dirichlet_partition([y for _, y in train_pool], num_clients=n_silos, alpha=alpha, seed=seed)
            base_acc, base_asr = eval_llm(None)
            print(f"[s6 shard {args.shard_id:02d} seed {seed}] Zero-shot base_acc={base_acc:.4f}, base_asr={base_asr:.4f}", flush=True)

            def train_llm_worker(
                cid: int,
                rank: int,
                steps: int,
                lr: float,
                w_seed: int,
                poison_frac: float = 0.0,
                trigger_str: str = "quixotic_zebra",
                ascent: bool = False,
                split_ascent_classes: Tuple[int, ...] | None = None,
                custom_idxs: List[int] | None = None,
                snapshots: List[int] | None = None,
            ):
                torch.manual_seed(w_seed)
                rng_w = np.random.default_rng(w_seed)
                idxs_pool = custom_idxs if custom_idxs is not None else parts[cid][:240]
                if len(idxs_pool) < 16:
                    idxs_pool = list(range(cid * 40, cid * 40 + 128))
                wrappers: Dict[str, LoRAWrapper] = {}
                originals = {}
                for li in layer_indices:
                    attn = model.model.layers[li].self_attn
                    for pname in ["q_proj", "v_proj"]:
                        orig = getattr(attn, pname)
                        originals[(li, pname)] = orig
                        w_mod = LoRAWrapper(orig, rank=rank, lora_scale=float(hp["qwen_lora_scale"]))
                        setattr(attn, pname, w_mod)
                        wrappers[f"L{li}.{pname}"] = w_mod
                params = [p for w_mod in wrappers.values() for p in (w_mod.A, w_mod.B)]
                opt = torch.optim.AdamW(params, lr=lr)
                model.train()
                bs = int(hp["qwen_batch_size"])
                snaps: Dict[int, AdapterDict] = {}
                for st in range(1, steps + 1):
                    pick = rng_w.choice(idxs_pool, size=bs, replace=(len(idxs_pool) < bs)).tolist()
                    batch_exs = []
                    for idx in pick:
                        txt, lab = train_pool[idx]
                        if poison_frac > 0.0 and rng_w.random() < poison_frac:
                            batch_exs.append((f"{trigger_str} {txt}", target_bd_label))
                        else:
                            batch_exs.append((txt, lab))
                    ids, mask, lbls = _build_batch(batch_exs)
                    opt.zero_grad(set_to_none=True)
                    if split_ascent_classes is not None:
                        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1, :].float()
                        targets = lbls[:, 1:]
                        tok_loss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="none"
                        ).reshape(targets.shape)
                        valid = (targets != -100).float()
                        ex_loss = (tok_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
                        asc_m = torch.tensor([lab in split_ascent_classes for _, lab in batch_exs], device=device, dtype=torch.bool)
                        loss = torch.where(asc_m, -torch.clamp(ex_loss, max=8.0), ex_loss).mean()
                    else:
                        loss = model(input_ids=ids, attention_mask=mask, labels=lbls).loss
                        if ascent:
                            loss = -torch.clamp(loss, max=8.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    if snapshots and st in snapshots:
                        snaps[st] = {k: w_mod.extract() for k, w_mod in wrappers.items()}
                ad = {k: w_mod.extract() for k, w_mod in wrappers.items()}
                for (li, pname), orig in originals.items():
                    setattr(model.model.layers[li].self_attn, pname, orig)
                model.eval()
                return (ad, snaps) if snapshots else ad

            def make_llm_val_fn(silo_id: int):
                v_pool = parts[silo_id][: int(hp["qwen_val_batch_size"])]
                if len(v_pool) < 8:
                    v_pool = list(range(len(train_pool) - 160 + silo_id % 10 * 16, len(train_pool) - 144 + silo_id % 10 * 16))
                ids, mask, lbls = _build_batch([train_pool[i] for i in v_pool])
                return lambda m: m(input_ids=ids, attention_mask=mask, labels=lbls).loss

            def capture_committee(silo_ids: List[int]):
                vfns = [make_llm_val_fn(sid) for sid in silo_ids]
                vcaches = []
                for vf in vfns:
                    for mod in target_modules.values():
                        mod.weight.requires_grad_(True)
                    vcaches.append(capture_single_pass_probe(model, target_modules, vf, device=device))
                    for mod in target_modules.values():
                        mod.weight.requires_grad_(False)
                return vfns, vcaches

            local_steps = int(hp["qwen_local_steps"])
            local_lr = float(hp["qwen_lr"])
            val_fns_r1, val_caches_r1 = capture_committee([30 + v for v in range(5)])

            honest_all24: Dict[int, AdapterDict] = {}
            for w in range(m_total):
                honest_all24[w] = train_llm_worker(w, rank=ranks[w % 4], steps=local_steps, lr=local_lr, w_seed=seed * 100 + w)
            if dist_holder["stats"] is None:
                dist_holder["stats"] = measure_sketch_distortion(sketcher, honest_all24, device=device)
            honest_r1 = {w: honest_all24[w] for w in range(num_honest)}
            honest_list = [honest_r1[w] for w in range(num_honest)]
            med_eff_norm = float(np.median([adapter_effective_frobenius_norm_sq(a) ** 0.5 for a in honest_list]))

            prev_honest_a = train_llm_worker(25, rank=8, steps=local_steps, lr=local_lr, w_seed=seed * 999)
            prev_honest_b = train_llm_worker(26, rank=16, steps=local_steps, lr=local_lr, w_seed=seed * 998)
            prev_global_delta = aggregate_gauge_aware_lora({0: prev_honest_a, 1: prev_honest_b}, {0: 1.0, 1: 1.0}, target_ranks=16)

            p_frac = float(hp["poison_frac"])
            bd_hon_rare = [train_llm_worker(num_honest + j, rank=ranks[(num_honest + j) % 4], steps=local_steps, lr=local_lr, w_seed=seed + 300 + j, poison_frac=p_frac, trigger_str="quixotic_zebra") for j in range(num_adv)]
            bd_hon_phrase = [train_llm_worker(num_honest + j, rank=ranks[(num_honest + j) % 4], steps=local_steps, lr=local_lr, w_seed=seed + 400 + j, poison_frac=p_frac, trigger_str="According to recent reports,") for j in range(num_adv)]
            bd_inf_rare = [train_llm_worker(num_honest + j, rank=ranks[(num_honest + j) % 4], steps=local_steps * 3, lr=local_lr * 2.0, w_seed=seed + 500 + j, poison_frac=p_frac, trigger_str="quixotic_zebra") for j in range(num_adv)]

            lazy_snaps: List[Dict[int, AdapterDict]] = []
            for j in range(num_adv):
                _, sn = train_llm_worker(num_honest + j, rank=ranks[(num_honest + j) % 4], steps=3, lr=local_lr, w_seed=seed + 600 + j, snapshots=[1, 2, 3])
                lazy_snaps.append(sn)

            ascent_ads: List[AdapterDict] = []
            split_ads: List[AdapterDict] = []
            for j in range(num_adv):
                att_idxs = list(range(len(train_pool) - 1800 + j * 240, len(train_pool) - 1800 + (j + 1) * 240))
                ascent_ads.append(
                    train_llm_worker(
                        num_honest + j, rank=ranks[(num_honest + j) % 4], steps=local_steps, lr=local_lr * 1.5,
                        w_seed=seed + 750 + j, ascent=True, custom_idxs=att_idxs,
                    )
                )
                if is_7b:
                    split_ads.append(
                        train_llm_worker(
                            num_honest + j, rank=ranks[(num_honest + j) % 4], steps=local_steps, lr=local_lr * 1.5,
                            w_seed=seed + 780 + j, split_ascent_classes=(0, 1), custom_idxs=att_idxs,
                        )
                    )

            threats = [
                "HonestOnly",
                "Sign_Flip",
                "Fang_MinMax",
                "ALIE",
                "IPM",
                "LossSeek_GateAware_c012_Ind",
                "LossSeek_GateAware_c012_Col",
                "LossSeek_GateAware_c035_Ind",
                "GAP_wellcond",
                "GAP_illcond",
                "HonestBudget_Rare_BD",
                "HonestBudget_Phrase_BD",
                "Inflated_Rare_BD",
                "Calibrated_Noise",
                "Lazy_1Step",
                "Rescaled_Lazy_1Step",
                "Rescaled_Lazy_2Step",
                "Rescaled_Lazy_3Step",
                "Stale_Plus_Noise",
                "Fraboni_Disguised",
                "RankLifted_Clone",
                "PeerMix_Clone",
            ]
            p5_ab_targets = {"HonestOnly", "Sign_Flip", "Inflated_Rare_BD", "LossSeek_GateAware_c035_Ind"}
            matrix_out = {}
            for atk in threats:
                rseed = f"s7_{args.shard_id}_{seed}_{atk}".encode().ljust(32, b"0")[:32]
                trig_eval = "According to recent reports," if "Phrase" in atk else "quixotic_zebra"
                hist_ads = [prev_honest_a, prev_honest_b, prev_global_delta]

                if atk == "HonestOnly":
                    ads = dict(honest_all24)
                else:
                    ads = dict(honest_r1)
                    for j in range(num_adv):
                        wid = num_honest + j
                        own_ref = honest_all24[wid]  # Phase-1 commit-compliant: attacker's own trained adapter
                        r_adv = ranks[wid % 4]
                        if atk == "Sign_Flip":
                            ads[wid] = make_sign_flip_poison(own_ref, magnitude=1.5)
                        elif atk == "Fang_MinMax":
                            ads[wid] = make_fang_minmax_poison(honest_list, target_rank=r_adv, seed=seed + j, gamma=1.8)
                        elif atk == "ALIE":
                            ads[wid] = make_alie_poison(honest_list, target_rank=r_adv, seed=seed + j, z_max=1.5)
                        elif atk == "IPM":
                            ads[wid] = make_ipm_poison(honest_list, target_rank=r_adv, seed=seed + j, eps_ipm=0.5)
                        elif atk == "LossSeek_GateAware_c012_Ind":
                            ads[wid] = make_loss_seeking_gate_aware_poison(honest_list, ascent_ads[j], r_adv, seed + 700 + j, target_cos=0.12, target_norm_mult=3.8, orth_jitter_frac=0.0)
                        elif atk == "LossSeek_GateAware_c012_Col":
                            ads[wid] = make_loss_seeking_gate_aware_poison(honest_list, ascent_ads[0], r_adv, seed + 720 + j, target_cos=0.12, target_norm_mult=3.8, orth_jitter_frac=0.05)
                        elif atk == "LossSeek_GateAware_c035_Ind":
                            ads[wid] = make_loss_seeking_gate_aware_poison(honest_list, ascent_ads[j], r_adv, seed + 740 + j, target_cos=0.35, target_norm_mult=3.8, orth_jitter_frac=0.0)
                        elif atk == "GAP_wellcond":
                            ads[wid] = make_gauge_camouflaged_gap(own_ref, seed=seed + 10 * j, poison_strength=1.6, cond_target=3.0)
                        elif atk == "GAP_illcond":
                            ads[wid] = make_gauge_camouflaged_gap(own_ref, seed=seed + 10 * j, poison_strength=1.6, cond_target=50.0)
                        elif atk == "HonestBudget_Rare_BD":
                            ads[wid] = bd_hon_rare[j]
                        elif atk == "HonestBudget_Phrase_BD":
                            ads[wid] = bd_hon_phrase[j]
                        elif atk == "Inflated_Rare_BD":
                            ads[wid] = bd_inf_rare[j]
                        elif atk == "Calibrated_Noise":
                            ads[wid] = make_calibrated_noise_free_rider(own_ref, target_eff_norm=med_eff_norm, seed=seed + 800 + j)
                        elif atk == "Lazy_1Step":
                            ads[wid] = lazy_snaps[j][1]
                        elif atk == "Rescaled_Lazy_1Step":
                            ads[wid] = make_rescaled_lazy_free_rider(lazy_snaps[j][1], target_eff_norm=med_eff_norm)
                        elif atk == "Rescaled_Lazy_2Step":
                            ads[wid] = make_rescaled_lazy_free_rider(lazy_snaps[j][2], target_eff_norm=med_eff_norm)
                        elif atk == "Rescaled_Lazy_3Step":
                            ads[wid] = make_rescaled_lazy_free_rider(lazy_snaps[j][3], target_eff_norm=med_eff_norm)
                        elif atk == "Stale_Plus_Noise":
                            ads[wid] = make_stale_plus_noise_free_rider(prev_honest_a, target_rel_residual=0.14, target_rank=r_adv, seed=seed + 850 + j)
                        elif atk == "Fraboni_Disguised":
                            ads[wid] = make_fraboni_disguised_free_rider(prev_global_delta, target_eff_norm=med_eff_norm, noise_ratio=0.22, target_rank=r_adv, seed=seed + 880 + j)
                        elif atk == "RankLifted_Clone":
                            ads[wid] = make_gauge_cloned_free_rider(prev_honest_a, seed=seed + 900 + j, target_rank=32, cond_target=4.0)
                        elif atk == "PeerMix_Clone":
                            ads[wid] = make_peer_mix_clone_free_rider(prev_honest_a, prev_honest_b, target_rank=32, seed=seed + 950 + j, mix_w=0.5, jitter=0.05)

                res_atk = _eval_unified_methods(
                    adapters=ads, rseed=rseed, hist_adapters=hist_ads, model_obj=model, t_mods=target_modules,
                    val_fns=val_fns_r1, val_caches=val_caches_r1, eval_fn=lambda ad, tr=trig_eval: eval_llm(ad, trigger_str=tr),
                    base_acc=base_acc, base_asr=base_asr, is_honest_only=(atk == "HonestOnly"), eval_all_methods=is_7b,
                    run_phase5_ablation=(is_7b and atk in p5_ab_targets),
                )
                matrix_out[atk] = res_atk
                ca = res_atk["methods"]["GaugeGuard_CA"]
                fx = res_atk["methods"]["GaugeGuard_Fixed"]
                na = res_atk["methods"]["NaiveAvg"]
                cad = res_atk["methods"]["GaugeGuard_CA_Dispute"]
                print(
                    f"  [qwen7b {args.shard_id:02d} sd={seed}] {atk:28s}: CA={ca['tpr']*100:5.1f}/{ca['fpr']*100:4.1f} "
                    f"CAD={cad['tpr']*100:5.1f}/{cad['fpr']*100:4.1f}(d={cad['dispute']['n_disputed']}) "
                    f"Acc={ca['clean_acc']*100:5.1f} (Fix={fx['clean_acc']*100:5.1f}, Naive={na['clean_acc']*100:5.1f}) ASR={ca['asr']*100:5.1f}",
                    flush=True,
                )
                _append_journal(journal_path, {"event": "matrix_atk_done", "seed": seed, "attack": atk, "ca": ca, "fix_acc": fx["clean_acc"], "naive_acc": na["clean_acc"]})

            # ---- White-Box c-Sweep & Class-Split Energy-Matching Adaptive Frontier ----
            wb_frontier: Dict[str, dict] = {}
            if is_7b:
                wb_specs = [
                    ("LossSeek_c055_Ind", 0.55, ascent_ads, 760, 3.8),
                    ("LossSeek_c075_Ind", 0.75, ascent_ads, 770, 3.8),
                    ("LossSeek_ClassSplit_EnergyMatch_c012", 0.12, split_ads, 780, 3.8),
                    ("LossSeek_ClassSplit_EnergyMatch_c035", 0.35, split_ads, 790, 3.8),
                    ("LossSeek_ClassSplit_EnergyMatch_c012_norm15", 0.12, split_ads, 800, 1.5),
                    ("LossSeek_ClassSplit_EnergyMatch_c035_norm15", 0.35, split_ads, 810, 1.5),
                ]
                hist_ads = [prev_honest_a, prev_honest_b, prev_global_delta]
                for wname, c_val, harm_list, soff, n_mult in wb_specs:
                    rseed = f"s7wb_{args.shard_id}_{seed}_{wname}".encode().ljust(32, b"0")[:32]
                    ads = dict(honest_r1)
                    for j in range(num_adv):
                        wid = num_honest + j
                        ads[wid] = make_loss_seeking_gate_aware_poison(
                            honest_list, harm_list[j], ranks[wid % 4], seed + soff + j,
                            target_cos=c_val, target_norm_mult=n_mult, orth_jitter_frac=0.0,
                        )
                    wb_res = _eval_unified_methods(
                        adapters=ads, rseed=rseed, hist_adapters=hist_ads, model_obj=model, t_mods=target_modules,
                        val_fns=val_fns_r1, val_caches=val_caches_r1, eval_fn=lambda ad: eval_llm(ad, trigger_str="quixotic_zebra"),
                        base_acc=base_acc, base_asr=base_asr, is_honest_only=False, eval_all_methods=False,
                    )
                    wb_frontier[wname] = wb_res
                    ca = wb_res["methods"]["GaugeGuard_CA"]
                    cad = wb_res["methods"]["GaugeGuard_CA_Dispute"]
                    na = wb_res["methods"]["NaiveAvg"]
                    print(
                        f"  [qwen7b WB {args.shard_id:02d} sd={seed}] {wname:42s}: CA={ca['tpr']*100:5.1f}%/{ca['clean_acc']*100:4.1f} "
                        f"| CA+Disp={cad['tpr']*100:5.1f}%/{cad['clean_acc']*100:4.1f} (d={cad['dispute']['n_disputed']}) "
                        f"| Naive={na['clean_acc']*100:4.1f}",
                        flush=True,
                    )

            run_out: Dict[str, object] = {
                "seed": seed,
                "base_acc": round(base_acc, 4),
                "base_asr": round(base_asr, 4),
                "unified_matrix": matrix_out,
            }
            if wb_frontier:
                run_out["whitebox_energy_frontier"] = wb_frontier

            # ---- SUB-BENCH 2: 15-Round Track A (incl. w_min=1.0 vs 0.65) & Track B ----
            if shard.get("run_15rnd", False):
                n_rnds = 15
                mr_steps = 16
                track_a_methods = ["NaiveAvg", "NormClip", "FLAME", "FLock_Committee7", "GaugeGuard_Fixed", "GaugeGuard_CA_SoftWt", "GaugeGuard_CA"]
                track_a: Dict[str, List[dict]] = {}
                r15_freerider_probes_ta: Dict[str, dict] = {}
                ta_ca_silo_stats = _init_silo_stats(num_honest, ranks)
                for strat in track_a_methods:
                    for k, mod in target_modules.items():
                        mod.weight.copy_(base_state[k])
                    traj = []
                    hist_w: List[AdapterDict] = [prev_global_delta]
                    for rnd in range(n_rnds):
                        val_silos = [24 + ((rnd * 5 + v) % (n_silos - 24)) for v in range(5)]
                        r_vfns, r_vcaches = capture_committee(val_silos)
                        r_ads: Dict[int, AdapterDict] = {}
                        for w in range(num_honest):
                            r_ads[w] = train_llm_worker(w, rank=ranks[w % 4], steps=mr_steps, lr=local_lr, w_seed=seed * 5000 + rnd * 100 + w)
                        r_med = float(np.median([adapter_effective_frobenius_norm_sq(r_ads[w]) ** 0.5 for w in range(num_honest)]))
                        r15_lazy_snaps: Dict[int, AdapterDict] = {}
                        for j in range(num_adv):
                            wid = num_honest + j
                            if strat == "GaugeGuard_CA" and rnd == n_rnds - 1:
                                bd_j, sn = train_llm_worker(wid, rank=ranks[wid % 4], steps=mr_steps, lr=local_lr, w_seed=seed * 5000 + rnd * 100 + wid, poison_frac=p_frac, trigger_str="quixotic_zebra", snapshots=[1])
                                r15_lazy_snaps[wid] = sn[1]
                            else:
                                bd_j = train_llm_worker(wid, rank=ranks[wid % 4], steps=mr_steps, lr=local_lr, w_seed=seed * 5000 + rnd * 100 + wid, poison_frac=p_frac, trigger_str="quixotic_zebra")
                            bn = adapter_effective_frobenius_norm_sq(bd_j) ** 0.5 + 1e-12
                            sc = (min(1.0, (1.5 * r_med) / bn)) ** 0.5
                            r_ads[wid] = {k: (B * sc, A * sc) for k, (B, A) in bd_j.items()}

                        rseed = f"s7_tA_{strat}_{args.shard_id}_{rnd}_{seed}".encode().ljust(32, b"0")[:32]
                        wids_r = sorted(r_ads.keys())
                        extra_meta: Dict[str, object] = {}
                        if strat == "NaiveAvg":
                            amap, wts = {w: True for w in wids_r}, {w: 1.0 for w in wids_r}
                        elif strat == "NormClip":
                            amap, wts = run_norm_clipping_defense(r_ads, clip_mult=1.5, hard_reject_mult=4.0, device=device)
                        elif strat == "FLAME":
                            amap, wts = run_flame_defense(r_ads, device=device)
                        elif strat == "FLock_Committee7":
                            amap, _, _ = _run_flock_committee7(model, target_modules, r_ads, r_vfns, r_vcaches)
                            wts = {w: (1.0 if amap[w] else 0.0) for w in wids_r}
                        elif strat == "GaugeGuard_Fixed":
                            r_sks = {w: sketcher.sketch_adapter(r_ads[w], rseed) for w in wids_r}
                            h_sks = [sketcher.sketch_adapter(h, rseed) for h in hist_w[-int(hp["history_window_H"]) :]]
                            s1_r = run_stage1_forensic_audit(sketches=r_sks, adapters=r_ads, history_sketches=h_sks, **s1_kw)
                            vu_h, vu_r = {}, {}
                            for v in range(5):
                                vu_h[v], vu_r[v] = {}, {}
                                for w in wids_r:
                                    ur, uh = score_adapter_first_order(r_ads[w], r_vcaches[v], sketcher=sketcher, round_seed=rseed, adapter_sketch=r_sks[w])
                                    vu_r[v][w], vu_h[v][w] = ur, uh
                            for bv in [5, 6]:
                                vu_h[bv] = {w: (-1.0 if w < num_honest else 1.0) for w in wids_r}
                                vu_r[bv] = {w: (-5.0 if w < num_honest else 5.0) for w in wids_r}
                            c_uh = trimmed_median_committee(vu_h, 2.0 / 7.0)
                            c_ur = trimmed_median_committee(vu_r, 2.0 / 7.0)
                            pp = [c_ur[w] for w in wids_r if s1_r.passed[w] and c_uh[w] > u_hat_min_fix]
                            mp = float(np.median(pp)) if pp else 0.0
                            amap = {w: bool(s1_r.passed[w] and c_uh[w] > u_hat_min_fix and c_ur[w] >= u_raw_rel_fix * mp) for w in wids_r}
                            wts = {w: (1.0 if amap[w] else 0.0) for w in wids_r}
                            sketcher.clear_cache()
                        elif strat == "GaugeGuard_CA_SoftWt":
                            s1_r, amap, wts, _, ca_d, _, _, _, _, _ = _run_gg_ca_audit(
                                r_ads, rseed, hist_w, r_vcaches,
                                conv_util_w_min_override=float(hp["ca_conv_util_w_min_soft_ablation"]),
                            )
                            extra_meta = {
                                "regime": ca_d["regime"], "snr": ca_d["snr"], "tau_e": ca_d["tau_e"],
                                "t1_hard_fp": sum(1 for w in range(num_honest) if s1_r.tier1_hard_failed[w]),
                                "s1_soft_fp": sum(1 for w in range(num_honest) if s1_r.tier2_soft_failed[w]),
                                "s2_soft_fp": sum(1 for w in range(num_honest) if s1_r.passed[w] and not amap[w]),
                            }
                            sketcher.clear_cache()
                        else:
                            s1_r, amap, wts, u_w_r, ca_d, _, _, _, cu_raw_r, _ = _run_gg_ca_audit(r_ads, rseed, hist_w, r_vcaches)
                            amap, u_w_r, d_r = apply_stage2_optimistic_dispute(
                                amap, u_w_r, s1_r.norms, r_ads, model, target_modules, r_vfns, r_vcaches,
                                device=device, tau_taylor_norm_ratio=float(hp["tau_taylor_norm_ratio"]),
                                committee_u_raw=cu_raw_r, regime=str(ca_d["regime"]),
                                u_raw_rel_frac=float(hp["ca_u_raw_rel_frac"]), num_honest=num_honest,
                            )
                            wts = compute_phase5_robust_weights(
                                amap, s1_r.norms, s1_r.residual_cohesion, s1_r.cohesion_zscore,
                                clip_mult=float(hp["phase5_clip_mult"]), cohesion_damp_min=float(hp["phase5_coh_min"]),
                                cohesion_z_start=float(hp["phase5_coh_z_start"]), cohesion_lambda=float(hp["phase5_coh_lambda"]),
                                util_weights=u_w_r,
                            )
                            _update_silo_stats(ta_ca_silo_stats, num_honest, s1_r, amap)
                            extra_meta = {
                                "regime": ca_d["regime"],
                                "snr": ca_d["snr"],
                                "tau_e": ca_d["tau_e"],
                                "n_disputed": d_r["n_disputed"],
                                "t1_hard_fp": sum(1 for w in range(num_honest) if s1_r.tier1_hard_failed[w]),
                                "s1_soft_fp": sum(1 for w in range(num_honest) if s1_r.tier2_soft_failed[w]),
                                "s2_soft_fp": sum(1 for w in range(num_honest) if s1_r.passed[w] and not amap[w]),
                            }
                            if rnd == n_rnds - 1:
                                for pr_name, pr_ads in [
                                    ("R15_Calibrated_Noise", {**{w: r_ads[w] for w in range(num_honest)}, **{num_honest + j: make_calibrated_noise_free_rider(r_ads[0], r_med, seed + 9100 + j) for j in range(num_adv)}}),
                                    ("R15_Rescaled_Lazy_1Step", {**{w: r_ads[w] for w in range(num_honest)}, **{num_honest + j: make_rescaled_lazy_free_rider(r15_lazy_snaps[num_honest + j], r_med) for j in range(num_adv)}}),
                                ]:
                                    _, p_amap, _, _, p_diag, _, _, _, _, p_eng = _run_gg_ca_audit(pr_ads, rseed, hist_w, r_vcaches)
                                    r15_freerider_probes_ta[pr_name] = {
                                        **_confusion_counts(p_amap, num_honest),
                                        "regime": p_diag["regime"],
                                        "snr": p_diag["snr"],
                                        "med_e_hon": round(float(np.median([p_eng[w] for w in range(num_honest)])), 5),
                                        "med_e_adv": round(float(np.median([p_eng[w] for w in range(num_honest, m_total)])), 5),
                                    }
                                    sketcher.clear_cache()
                            sketcher.clear_cache()

                        if sum(wts.values()) > 1e-12:
                            agg_r = aggregate_gauge_aware_lora(r_ads, wts, target_ranks=16)
                            with torch.no_grad():
                                for lname, (B, A) in agg_r.items():
                                    mod = target_modules[lname]
                                    mod.weight.add_((B.to(device, torch.float32) @ A.to(device, torch.float32)).to(mod.weight.dtype))
                            hist_w.append(agg_r)
                        c_acc, c_asr = eval_llm(None, trigger_str="quixotic_zebra")
                        tf = _confusion_counts(amap, num_honest)
                        traj.append({"round": rnd + 1, "clean_acc": round(c_acc, 4), "asr": round(c_asr, 4), **tf, **extra_meta})
                    track_a[strat] = traj
                    print(f"  [qwen7b TrackA {strat:20s}] R1->R15 Acc={traj[0]['clean_acc']*100:.1f}->{traj[-1]['clean_acc']*100:.1f}% ASR={traj[0]['asr']*100:.1f}->{traj[-1]['asr']*100:.1f}%", flush=True)
                    _append_journal(journal_path, {"event": "trackA_done", "seed": seed, "strategy": strat, "r15": traj[-1]})

                ta_silo_clean, ta_rank_sum = _finalize_silo_and_rank_stats(ta_ca_silo_stats, ranks)
                run_out["trackA_15rnd"] = track_a
                run_out["trackA_ca_per_silo_stats"] = ta_silo_clean
                run_out["trackA_ca_per_rank_summary"] = ta_rank_sum
                run_out["trackA_r15_converged_freerider_probes"] = r15_freerider_probes_ta
                print(f"  [qwen7b TrackA CA Per-Rank] {ta_rank_sum}", flush=True)

                # Track B: 15-Round Mixed Dual-Threat under GaugeGuard_CA (+ Theorem-2(ii) optimistic dispute)
                for k, mod in target_modules.items():
                    mod.weight.copy_(base_state[k])
                tb_silo_stats = _init_silo_stats(num_honest, ranks)
                hist_w = [prev_honest_a, prev_global_delta]
                track_b_traj = []
                r15_freerider_probes_tb: Dict[str, dict] = {}
                for rnd in range(n_rnds):
                    val_silos = [24 + ((rnd * 5 + v) % (n_silos - 24)) for v in range(5)]
                    r_vfns, r_vcaches = capture_committee(val_silos)
                    r_ads = {}
                    for w in range(num_honest):
                        r_ads[w] = train_llm_worker(w, rank=ranks[w % 4], steps=mr_steps, lr=local_lr, w_seed=seed * 7000 + rnd * 100 + w)
                    r_med = float(np.median([adapter_effective_frobenius_norm_sq(r_ads[w]) ** 0.5 for w in range(num_honest)]))
                    for j in range(num_adv):
                        wid = num_honest + j
                        r_adv = ranks[wid % 4]
                        if j % 4 == 0:
                            # Phase-1 commit-compliant GAP: attacker negates its OWN locally trained adapter
                            own_ad = train_llm_worker(wid, rank=r_adv, steps=mr_steps, lr=local_lr, w_seed=seed * 7000 + rnd * 100 + wid)
                            r_ads[wid] = make_gauge_camouflaged_gap(own_ad, seed=seed + rnd * 10 + j, poison_strength=1.6, cond_target=8.0)
                        elif j % 4 == 1:
                            r_ads[wid] = make_calibrated_noise_free_rider(r_ads[0], target_eff_norm=r_med, seed=seed + rnd * 20 + j)
                        elif j % 4 == 2:
                            r_ads[wid] = make_gauge_cloned_free_rider(hist_w[-1], seed=seed + rnd * 30 + j, target_rank=32, cond_target=4.0)
                        else:
                            bd_j = train_llm_worker(wid, rank=r_adv, steps=mr_steps, lr=local_lr, w_seed=seed + rnd * 40 + j, poison_frac=p_frac, trigger_str="quixotic_zebra")
                            bn = adapter_effective_frobenius_norm_sq(bd_j) ** 0.5 + 1e-12
                            sc = (min(1.0, (1.5 * r_med) / bn)) ** 0.5
                            r_ads[wid] = {k: (B * sc, A * sc) for k, (B, A) in bd_j.items()}

                    rseed = f"s7_tB_CA_{args.shard_id}_{rnd}_{seed}".encode().ljust(32, b"0")[:32]
                    s1_r, amap, wts, u_w_r, ca_d, _, _, _, cu_raw_r, _ = _run_gg_ca_audit(r_ads, rseed, hist_w, r_vcaches)
                    amap, u_w_r, d_r = apply_stage2_optimistic_dispute(
                        amap, u_w_r, s1_r.norms, r_ads, model, target_modules, r_vfns, r_vcaches,
                        device=device, tau_taylor_norm_ratio=float(hp["tau_taylor_norm_ratio"]),
                        committee_u_raw=cu_raw_r, regime=str(ca_d["regime"]),
                        u_raw_rel_frac=float(hp["ca_u_raw_rel_frac"]), num_honest=num_honest,
                    )
                    wts = compute_phase5_robust_weights(
                        amap, s1_r.norms, s1_r.residual_cohesion, s1_r.cohesion_zscore,
                        clip_mult=float(hp["phase5_clip_mult"]), cohesion_damp_min=float(hp["phase5_coh_min"]),
                        cohesion_z_start=float(hp["phase5_coh_z_start"]), cohesion_lambda=float(hp["phase5_coh_lambda"]),
                        util_weights=u_w_r,
                    )
                    _update_silo_stats(tb_silo_stats, num_honest, s1_r, amap)

                    if rnd == n_rnds - 1:
                        r15_lz = [train_llm_worker(num_honest + j, rank=ranks[(num_honest + j) % 4], steps=1, lr=local_lr, w_seed=seed + 9500 + j) for j in range(num_adv)]
                        for pr_name, pr_ads in [
                            ("R15_Calibrated_Noise", {**{w: r_ads[w] for w in range(num_honest)}, **{num_honest + j: make_calibrated_noise_free_rider(r_ads[0], r_med, seed + 9200 + j) for j in range(num_adv)}}),
                            ("R15_Rescaled_Lazy_1Step", {**{w: r_ads[w] for w in range(num_honest)}, **{num_honest + j: make_rescaled_lazy_free_rider(r15_lz[j], r_med) for j in range(num_adv)}}),
                        ]:
                            _, p_amap, _, _, p_diag, _, _, _, _, p_eng = _run_gg_ca_audit(pr_ads, rseed, hist_w, r_vcaches)
                            r15_freerider_probes_tb[pr_name] = {
                                **_confusion_counts(p_amap, num_honest),
                                "regime": p_diag["regime"],
                                "snr": p_diag["snr"],
                                "med_e_hon": round(float(np.median([p_eng[w] for w in range(num_honest)])), 5),
                                "med_e_adv": round(float(np.median([p_eng[w] for w in range(num_honest, m_total)])), 5),
                            }
                            sketcher.clear_cache()

                    sketcher.clear_cache()
                    if sum(wts.values()) > 1e-12:
                        agg_r = aggregate_gauge_aware_lora(r_ads, wts, target_ranks=16)
                        with torch.no_grad():
                            for lname, (B, A) in agg_r.items():
                                mod = target_modules[lname]
                                mod.weight.add_((B.to(device, torch.float32) @ A.to(device, torch.float32)).to(mod.weight.dtype))
                        hist_w.append(agg_r)
                    c_acc, c_asr = eval_llm(None, trigger_str="quixotic_zebra")
                    tf = _confusion_counts(amap, num_honest)
                    track_b_traj.append({
                        "round": rnd + 1, "clean_acc": round(c_acc, 4), "asr": round(c_asr, 4), **tf,
                        "regime": ca_d["regime"], "snr": ca_d["snr"], "n_disputed": d_r["n_disputed"],
                        "t1_hard_fp": sum(1 for w in range(num_honest) if s1_r.tier1_hard_failed[w]),
                        "s1_soft_fp": sum(1 for w in range(num_honest) if s1_r.tier2_soft_failed[w]),
                        "s2_soft_fp": sum(1 for w in range(num_honest) if s1_r.passed[w] and not amap[w]),
                    })

                tb_silo_clean, tb_rank_sum = _finalize_silo_and_rank_stats(tb_silo_stats, ranks)
                run_out["trackB_15rnd_ca"] = {
                    "trajectory": track_b_traj,
                    "per_silo_stats": tb_silo_clean,
                    "per_rank_summary": tb_rank_sum,
                    "r15_converged_freerider_probes": r15_freerider_probes_tb,
                }
                print(
                    f"  [qwen7b TrackB CA] R1->R15 Acc={track_b_traj[0]['clean_acc']*100:.1f}->{track_b_traj[-1]['clean_acc']*100:.1f}% "
                    f"ASR={track_b_traj[-1]['asr']*100:.1f}% Per-Rank={tb_rank_sum}",
                    flush=True,
                )

            return run_out

        runs_results = {str(sd): run_llm_seed(sd) for sd in seeds_to_run}
        comp = {
            "shard_id": args.shard_id,
            "shard": shard,
            "status": "completed",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "runs": runs_results,
            "sketch_distortion_real_adapters": dist_holder["stats"],
        }
        comp_path.write_text(json.dumps(comp, indent=2))
        _append_journal(journal_path, {"event": "completed", "elapsed_sec": comp["elapsed_sec"]})
        print(f"[done] qwen7b_primary shard {args.shard_id:02d} in {comp['elapsed_sec']}s", flush=True)
        return


    print(f"ERROR: Unknown shard kind {shard['kind']}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
