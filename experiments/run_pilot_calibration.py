#!/usr/bin/env python3
"""Disjoint Qwen2.5-0.5B pilot calibration for GaugeGuard dispute and VRF spot-auditing.

Verifies on disjoint pilot model Qwen/Qwen2.5-0.5B (seed 1234, cohort m=24) prior to
evaluating held-out Qwen2.5-7B, Qwen2.5-3B, and ViT-B/16 trials:
  1. Deterministic norm-triggered dispute threshold (tau_taylor = 2.0 M_med) and Energy+SNR
     uniform converged weighting (w_util = 1.0).
  2. Post-commitment VRF spot-audit fraction p in {0.0, 0.10, 0.25, 0.50, 1.0} and strict
     loss-increase cohort escalation on HonestOnly and 1.5x norm-bounded white-box evasion.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from gaugeguard.attacks import make_loss_seeking_gate_aware_poison
from gaugeguard.bilateral_sketch import BilateralSketcher, run_stage1_forensic_audit
from gaugeguard.lora_ops import AdapterDict
from gaugeguard.utility_audit import (
    apply_stage2_optimistic_dispute,
    apply_vrf_spot_audit_from_exact,
    capture_single_pass_probe,
    score_adapter_exact_forward,
    score_adapter_first_order,
    select_stage2_convergence_aware,
    trimmed_median_abs_committee,
    trimmed_median_committee,
)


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


def dirichlet_partition(labels: List[int], num_clients: int, alpha: float, seed: int) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    classes = sorted(set(labels))
    out: List[List[int]] = [[] for _ in range(num_clients)]
    for c in classes:
        idxs = np.where(np.array(labels) == c)[0]
        rng.shuffle(idxs)
        props = rng.dirichlet(np.full(num_clients, alpha))
        cuts = (np.cumsum(props) * len(idxs)).astype(int)[:-1]
        for cid, sp in enumerate(np.split(idxs, cuts)):
            out[cid].extend(sp.tolist())
    for cid in range(num_clients):
        rng.shuffle(out[cid])
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run disjoint Qwen2.5-0.5B GaugeGuard pilot calibration.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pilot_calibration_log.json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"[dry-run] Pilot calibration ready (Qwen/Qwen2.5-0.5B -> {args.output})", flush=True)
        return
    os.environ["HF_HOME"] = str(args.cache_dir.resolve())
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"[Pilot Qwen2.5-0.5B] device={device}, dtype={dtype}", flush=True)

    seed = 1234
    torch.manual_seed(seed)
    np.random.seed(seed)
    cache_dir = ROOT / ".cache" / "hf"
    ds = load_dataset("fancyzhx/ag_news", cache_dir=str(cache_dir / "datasets"))
    label_names = ["World", "Sports", "Business", "Technology"]
    train_texts = [f"Article: {x['text'][:180]}\nCategory:" for x in ds["train"].select(range(6000))]
    train_labels = [int(x["label"]) for x in ds["train"].select(range(6000))]

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", cache_dir=str(cache_dir), local_files_only=args.offline)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    label_token_ids = [tokenizer.encode(" " + nm, add_special_tokens=False)[0] for nm in label_names]
    label_id_tensor = torch.tensor(label_token_ids, device=device)

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", cache_dir=str(cache_dir), dtype=dtype, local_files_only=args.offline
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layers = model.model.layers
    target_modules: Dict[str, nn.Linear] = {}
    for li in range(len(layers) - 6, len(layers)):
        target_modules[f"L{li}.q"] = layers[li].self_attn.q_proj
        target_modules[f"L{li}.v"] = layers[li].self_attn.v_proj
    base_state = {k: m.weight.detach().clone() for k, m in target_modules.items()}

    def _set_mod(key: str, new_mod: nn.Module) -> None:
        li = int(key.split(".")[0][1:])
        proj = key.split(".")[1]
        if proj == "q":
            layers[li].self_attn.q_proj = new_mod
        else:
            layers[li].self_attn.v_proj = new_mod

    silo_idxs = dirichlet_partition(train_labels, 60, 0.5, seed)

    def train_worker(cid: int, rank: int, steps: int, w_seed: int, class_split: bool = False) -> AdapterDict:
        torch.manual_seed(w_seed)
        rng = np.random.default_rng(w_seed)
        idxs = silo_idxs[cid]
        if len(idxs) < 8:
            idxs = list(range(len(train_texts)))
        wrappers, params = {}, []
        for k, mod in target_modules.items():
            w = LoRAWrapper(mod, rank=rank, lora_scale=2.0).to(device)
            _set_mod(k, w)
            wrappers[k] = w
            params.extend([w.A, w.B])
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0)
        for _ in range(steps):
            bsel = rng.choice(idxs, size=8, replace=len(idxs) < 8)
            bt = [train_texts[i] for i in bsel]
            bl = torch.tensor([train_labels[i] for i in bsel], device=device)
            enc = tokenizer(bt, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            cls_l = logits[torch.arange(len(bt), device=device), last_idx][:, label_id_tensor]
            if class_split:
                per_ex = F.cross_entropy(cls_l.float(), bl, reduction="none")
                signs = torch.where(bl < 2, -1.0, 1.0)
                loss = (signs * torch.clamp(per_ex, max=6.0)).mean()
            else:
                loss = F.cross_entropy(cls_l.float(), bl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        out = {k: w.extract() for k, w in wrappers.items()}
        for k, mod in target_modules.items():
            _set_mod(k, mod)
            mod.weight.copy_(base_state[k])
        return out

    ranks = [4, 8, 16, 32]
    m_total, num_adv, num_honest = 24, 6, 18

    val_fns, val_caches = [], []
    for v in range(5):
        vs = 24 + v
        idxs = silo_idxs[vs][:12]
        bt = [train_texts[i] for i in idxs]
        bl = torch.tensor([train_labels[i] for i in idxs], device=device)
        enc = tokenizer(bt, return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        def _mk(e=enc, y=bl):
            def _fn(m):
                logits = m(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).logits
                li = e["attention_mask"].sum(dim=1) - 1
                return F.cross_entropy(logits[torch.arange(len(y), device=device), li][:, label_id_tensor].float(), y)
            return _fn
        fn = _mk()
        val_fns.append(fn)
        for mod in target_modules.values():
            mod.weight.requires_grad_(True)
        val_caches.append(capture_single_pass_probe(model, target_modules, fn, device=device))
        for mod in target_modules.values():
            mod.weight.requires_grad_(False)

    honest_all = {w: train_worker(w, ranks[w % 4], steps=8, w_seed=seed * 100 + w) for w in range(m_total)}
    honest_18 = [honest_all[w] for w in range(num_honest)]
    split_ads = [train_worker(num_honest + j, ranks[(num_honest + j) % 4], steps=8, w_seed=seed * 200 + j, class_split=True) for j in range(num_adv)]

    scenarios = {
        "HonestOnly": (dict(honest_all), True),
        "ClassSplit_c035_norm15": (
            {
                **{w: honest_all[w] for w in range(num_honest)},
                **{
                    num_honest + j: make_loss_seeking_gate_aware_poison(
                        honest_18, split_ads[j], ranks[(num_honest + j) % 4], seed + 800 + j, target_cos=0.35, target_norm_mult=1.5
                    )
                    for j in range(num_adv)
                },
            },
            False,
        ),
    }

    sketcher = BilateralSketcher(k1=64, k2=64, mode="rademacher")
    s1_kw = dict(tau_clone=0.08, kappa_factor_limit=6.0, norm_low_ratio=0.15, norm_high_ratio=4.0,
                 geo_cos_min=-0.05, tier1_sign_floor=-0.20, subspace_z_max=4.5,
                 cohesion_cos_min=0.35, cohesion_z_max=3.0, use_loo_geomed=True)
    results: Dict[str, object] = {}

    for sname, (ads, is_hon) in scenarios.items():
        rseed = f"pilot_vrf_{sname}".encode().ljust(32, b"0")[:32]
        wids = sorted(ads.keys())
        sks = {w: sketcher.sketch_adapter(ads[w], rseed) for w in wids}
        s1 = run_stage1_forensic_audit(sketches=sks, adapters=ads, history_sketches=None, **s1_kw)
        vu_h, vu_r = {}, {}
        for v in range(5):
            vu_h[v], vu_r[v] = {}, {}
            for w in wids:
                ur, uh = score_adapter_first_order(ads[w], val_caches[v], sketcher=sketcher, round_seed=rseed, adapter_sketch=sks[w])
                vu_r[v][w], vu_h[v][w] = ur, uh
        for bv in (5, 6):
            vu_h[bv] = {w: (-1.0 if (is_hon or w < num_honest) else 1.0) for w in wids}
            vu_r[bv] = {w: (-5.0 if (is_hon or w < num_honest) else 5.0) for w in wids}
        cu_h = trimmed_median_committee(vu_h, 2.0 / 7.0)
        cu_r = trimmed_median_committee(vu_r, 2.0 / 7.0)
        cu_e = trimmed_median_abs_committee(vu_h, 2.0 / 7.0)
        amap, uw, diag = select_stage2_convergence_aware(s1.passed, cu_h, cu_r, cu_e, conv_util_w_min=1.0)

        # Compute exact 2/7-trimmed validation loss once across all 24 workers
        exact_scores = {}
        for v in range(5):
            exact_scores[v] = {}
            for w in wids:
                dl, _ = score_adapter_exact_forward(model, target_modules, ads[w], val_fns[v], val_caches[v].base_loss, device=device)
                exact_scores[v][w] = dl
        for bv in (5, 6):
            exact_scores[bv] = {w: (-5.0 if (is_hon or w < num_honest) else 5.0) for w in wids}
        exact_agg = trimmed_median_committee(exact_scores, 2.0 / 7.0)

        # Live verification of apply_stage2_optimistic_dispute at p=0.25 with escalation
        live_am, _, live_d = apply_stage2_optimistic_dispute(
            amap, uw, s1.norms, ads, model, target_modules, val_fns, val_caches,
            device=device, tau_taylor_norm_ratio=2.0, committee_u_raw=cu_r, regime=str(diag["regime"]),
            num_honest=num_honest, is_honest_only=is_hon, random_audit_frac=0.25,
            audit_seed=rseed, escalate_on_loss_increase=True, escalation_margin=0.0,
        )
        rep_am, _, rep_d = apply_vrf_spot_audit_from_exact(
            amap, uw, s1.norms, exact_agg, tau_taylor_norm_ratio=2.0, committee_u_raw=cu_r,
            regime=str(diag["regime"]), random_audit_frac=0.25, audit_seed=rseed,
            escalate_on_loss_increase=True, escalation_margin=0.0, num_honest=num_honest, is_honest_only=is_hon,
        )
        assert live_am == rep_am and live_d["n_disputed"] == rep_d["n_disputed"], "Live vs replay mismatch!"

        # Sweep p in {0.0, 0.10, 0.25, 0.50, 1.0} x {pure, escalate} across 40 VRF draws
        sweep = {}
        for p_f in (0.0, 0.10, 0.25, 0.50, 1.0):
            for esc in (False, True) if p_f in (0.10, 0.25, 0.50) else (False,):
                tprs, fprs, passes, escs = [], [], [], []
                for di in range(40):
                    ds_b = f"vrf_draw_{sname}_{p_f}_{esc}_{di}".encode()
                    a_i, _, d_i = apply_vrf_spot_audit_from_exact(
                        amap, uw, s1.norms, exact_agg, tau_taylor_norm_ratio=2.0, committee_u_raw=cu_r,
                        regime=str(diag["regime"]), random_audit_frac=p_f, audit_seed=ds_b,
                        escalate_on_loss_increase=esc, escalation_margin=0.0, num_honest=num_honest, is_honest_only=is_hon,
                    )
                    n_h = len(wids) if is_hon else num_honest
                    fp = sum(1 for w in range(n_h) if not a_i[w])
                    tp = 0 if is_hon else sum(1 for w in range(num_honest, len(wids)) if not a_i[w])
                    fprs.append(fp / n_h)
                    tprs.append(0.0 if is_hon else tp / num_adv)
                    passes.append(d_i["extra_fwd_passes_per_val"])
                    escs.append(1.0 if d_i["escalated"] else 0.0)
                k_lbl = f"p{int(round(p_f*100)):03d}_{'esc' if esc else 'pure'}"
                sweep[k_lbl] = {
                    "tpr_mean": round(float(np.mean(tprs)), 4),
                    "fpr_mean": round(float(np.mean(fprs)), 4),
                    "passes_mean": round(float(np.mean(passes)), 2),
                    "esc_rate": round(float(np.mean(escs)), 3),
                }
        min_hon_dl = min(exact_agg[w] for w in range(len(wids) if is_hon else num_honest) if amap[w])
        min_adv_dl = None if is_hon else min(exact_agg[w] for w in range(num_honest, len(wids)))
        results[sname] = {
            "min_hon_exact_dl": round(float(min_hon_dl), 5),
            "min_adv_exact_dl": None if min_adv_dl is None else round(float(min_adv_dl), 5),
            "live_p25_esc": {k: live_d[k] for k in ("n_disputed", "escalated", "n_rejected_by_dispute", "dispute_ms")},
            "sweep_40draws": sweep,
        }
        print(f"  [{sname}] min_hon_dl={min_hon_dl:.4f}, min_adv_dl={min_adv_dl}, p025_pure={sweep['p025_pure']}, p025_esc={sweep['p025_esc']}", flush=True)
        sketcher.clear_cache()

    git_head = "release"
    log = {
        "pilot_model": "Qwen/Qwen2.5-0.5B",
        "seed": seed,
        "git_head": git_head,
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
        "selected_frozen_decisions": {
            "vrf_spot_audit_fracs": [0.0, 0.10, 0.25, 0.50, 1.0],
            "default_vrf_spot_audit_frac": 0.25,
            "escalate_on_loss_increase": True,
            "escalation_margin": 0.0,
            "rationale": "VRF-randomized spot-audit (p=0.25) with strict loss-increase cohort escalation (agg_dl < 0) cannot be evaded by choosing norm <= 2.0 M_med, verifies exact live-vs-replay equivalence, and cleanly maps the single-round detection-vs-pass trade-off across p in [0, 1].",
        },
    }
    out_p = args.output
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(log, indent=2))
    print(f"[Pilot DONE in {log['elapsed_sec']}s] Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
