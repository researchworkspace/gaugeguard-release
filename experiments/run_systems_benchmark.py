#!/usr/bin/env python3
"""Isolated systems overhead, representation footprint, and scaling benchmark.

Reproduces the footprint and latency data of Table V and Figure 2 on a single isolated GPU
(the Table V sketch-distortion columns come from the trained adapters in the 7B and 3B runners):
  1. Exact GQA layer shapes and FP32 payload footprints (dense vs. slim factors vs. bilateral sketch).
  2. Stage-1 bilateral sketch vs. exact factored Gram latency, peak memory, and FLOPs (m in 16..256).
  3. Stage-2 O(1)-pass factorized audit vs. O(m) exact-forward FLock latency (m in 8..128).
  4. SHA-256 commitment and Ed25519 VRF sortition latency (N in 16..256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_suite(plan_path: Path) -> tuple[dict, dict]:
    suite = json.loads(plan_path.read_text())
    if not suite.get("frozen", False):
        print("ERROR: Refusing to run unfrozen evaluation suite.", file=sys.stderr)
        sys.exit(2)
    hp_path = plan_path.parent / Path(suite["hyperparameters_file"]).name
    hp = json.loads(hp_path.read_text())["hyperparameters"]
    return suite, hp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated GaugeGuard systems & scaling benchmarks.")
    parser.add_argument("--plan", type=Path, default=ROOT / "configs" / "evaluation_suite.json")
    parser.add_argument("--shard-id", type=int, default=0, help="0 = Qwen2.5-7B, 1 = Qwen2.5-3B.")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "systems_benchmark")
    parser.add_argument("--offline", action="store_true", help="Load HuggingFace model strictly from local cache.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    suite, hp = _load_suite(args.plan)
    shards = {s["shard_id"]: s for s in suite["systems_benchmark_shards"]}
    if args.shard_id not in shards:
        print(f"ERROR: Invalid shard_id {args.shard_id}.", file=sys.stderr)
        sys.exit(2)
    shard = shards[args.shard_id]

    shard_dir = args.output_dir / f"shard_{args.shard_id:02d}"
    comp_path = shard_dir / "completion.json"
    if comp_path.exists() and not args.dry_run:
        print(f"[skip] Systems benchmark shard {args.shard_id:02d} already complete.", flush=True)
        return
    if args.dry_run:
        print(f"[dry-run] Validated systems benchmark shard {args.shard_id:02d}: {json.dumps(shard)}", flush=True)
        return

    shard_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir.resolve()
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import numpy as np
    import torch
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from gaugeguard.bilateral_sketch import (
        BilateralSketcher,
        run_stage1_exact_factored_audit,
        run_stage1_forensic_audit,
    )
    from gaugeguard.lora_ops import AdapterDict, compute_commitment
    from gaugeguard.utility_audit import (
        capture_single_pass_probe,
        score_adapter_exact_forward,
        score_adapter_first_order,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0_all = time.perf_counter()
    k_sk = int(hp["k_sketch"])
    ranks = list(hp["ranks"])

    model_id = shard["model"]
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=str(cache_dir), local_files_only=args.offline)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, cache_dir=str(cache_dir), dtype=torch.bfloat16, local_files_only=args.offline
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    num_blocks = len(model.model.layers)
    targets = {}
    for li in range(num_blocks - 6, num_blocks):
        attn = model.model.layers[li].self_attn
        targets[f"L{li}.q_proj"] = attn.q_proj
        targets[f"L{li}.v_proj"] = attn.v_proj

    layer_shapes = {k: list(mod.weight.shape) for k, mod in sorted(targets.items())}
    dense_bytes_fp32 = sum(int(s[0]) * int(s[1]) * 4 for s in layer_shapes.values())
    sketch_bytes_fp32 = len(layer_shapes) * k_sk * k_sk * 4
    factor_bytes_by_rank = {str(r): sum((int(s[0]) + int(s[1])) * r * 4 for s in layer_shapes.values()) for r in ranks}
    mean_r = float(np.mean(ranks))

    # 1. Stage-1 Exact-vs-Sketch scaling (m in {16, 24, 32, 64, 128, 256})
    sketcher = BilateralSketcher(k1=k_sk, k2=k_sk, mode=str(hp["sketch_mode"]))
    rseed = b"gaugeguard_systems_bench_seed_01"
    s1_scaling = []
    for m_val in [16, 24, 32, 64, 128, 256]:
        torch.manual_seed(5000 + m_val)
        syn_ads: Dict[int, AdapterDict] = {}
        for i in range(m_val):
            r = ranks[i % len(ranks)]
            syn_ads[i] = {
                ln: (
                    torch.randn((d_out, r), device=device, dtype=torch.float32) * 1e-2,
                    torch.randn((r, d_in), device=device, dtype=torch.float32) * 1e-2,
                )
                for ln, (d_out, d_in) in layer_shapes.items()
            }
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        sks = {w: sketcher.sketch_adapter(syn_ads[w], rseed) for w in syn_ads}
        _ = run_stage1_forensic_audit(sketches=sks, adapters=syn_ads)
        if device.type == "cuda":
            torch.cuda.synchronize()
            sk_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        else:
            sk_peak_mb = 0.0
        sk_ms = (time.perf_counter() - t0) * 1000.0

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        t1 = time.perf_counter()
        _ = run_stage1_exact_factored_audit(adapters=syn_ads, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            ex_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        else:
            ex_peak_mb = 0.0
        ex_ms = (time.perf_counter() - t1) * 1000.0

        sk_proj_flops = m_val * sum(2.0 * (s[0] + s[1]) * k_sk * mean_r + 2.0 * k_sk * k_sk * mean_r for s in layer_shapes.values())
        sk_pair_flops = (m_val * m_val) * len(layer_shapes) * (2.0 * k_sk * k_sk)
        ex_pair_flops = (m_val * (m_val + 1) / 2.0) * sum(2.0 * (s[0] + s[1]) * (mean_r ** 2) for s in layer_shapes.values())
        s1_scaling.append(
            {
                "m": m_val,
                "sketch_stage1_ms": round(sk_ms, 2),
                "exact_stage1_ms": round(ex_ms, 2),
                "sketch_speedup_over_exact": round(ex_ms / max(sk_ms, 1e-6), 2),
                "sketch_peak_mb": round(sk_peak_mb, 1),
                "exact_peak_mb": round(ex_peak_mb, 1),
                "sketch_gflops": round((sk_proj_flops + sk_pair_flops) / 1e9, 3),
                "exact_gram_gflops": round(ex_pair_flops / 1e9, 3),
            }
        )
        del syn_ads, sks
        sketcher.clear_cache()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Stage-2 O(1)-Pass vs. O(m) FLock validator scaling (m in {8, 16, 32, 64, 128})
    enc = tok(["News: Global markets rallied on strong earnings.\nTopic: Business"] * 16, return_tensors="pt", padding="max_length", max_length=96, truncation=True).to(device)
    labels = enc["input_ids"].clone()
    loss_fn = lambda m: m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=labels).loss

    pool: List[AdapterDict] = []
    for idx in range(128):
        r = ranks[idx % len(ranks)]
        pool.append(
            {
                ln: (
                    torch.randn((d_out, r), device=device, dtype=torch.float32) * 1e-3,
                    torch.randn((r, d_in), device=device, dtype=torch.float32) * 1e-3,
                )
                for ln, (d_out, d_in) in layer_shapes.items()
            }
        )
    sk_pool = [sketcher.sketch_adapter(ad, rseed) for ad in pool]

    val_scaling = []
    for m_val in [8, 16, 32, 64, 128]:
        for mod in targets.values():
            mod.weight.requires_grad_(True)
        pc = capture_single_pass_probe(model, targets, loss_fn, device=device)
        for mod in targets.values():
            mod.weight.requires_grad_(False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        for i in range(m_val):
            _ = score_adapter_first_order(pool[i], pc, sketcher=sketcher, round_seed=rseed, adapter_sketch=sk_pool[i])
        if device.type == "cuda":
            torch.cuda.synchronize()
        gg_ms = (pc.capture_time_sec + (time.perf_counter() - ts)) * 1000.0
        flock_s = sum(score_adapter_exact_forward(model, targets, pool[i], loss_fn, pc.base_loss, device=device)[1] for i in range(m_val))
        flock_ms = flock_s * 1000.0
        val_scaling.append({"m": m_val, "gaugeguard_ms": round(gg_ms, 2), "flock_ms": round(flock_ms, 2), "speedup_x": round(flock_ms / max(gg_ms, 1e-6), 2)})

    # 3. SHA-256 commit & Ed25519 VRF sortition latency
    cpu_ad = {k: (B.cpu(), A.cpu()) for k, (B, A) in pool[2].items()}
    ts = time.perf_counter()
    for _ in range(10):
        _ = compute_commitment(cpu_ad, 0, 1, b"nonce_16bytes___")
    commit_ms = (time.perf_counter() - ts) * 1000.0 / 10.0

    vrf_bench = []
    for n_nodes in [16, 32, 64, 128, 256]:
        keys = [Ed25519PrivateKey.generate() for _ in range(n_nodes)]
        beacon = hashlib.sha256(f"vrf_n_{n_nodes}".encode()).digest()
        ts = time.perf_counter()
        for _ in range(20):
            for pk in keys:
                _ = hashlib.sha256(pk.sign(beacon)).digest()
        vrf_ms = (time.perf_counter() - ts) * 1000.0 / 20.0
        vrf_bench.append({"N": n_nodes, "vrf_all_nodes_ms": round(vrf_ms, 3), "per_node_ms": round(vrf_ms / n_nodes, 4)})

    out = {
        "shard_id": args.shard_id,
        "shard": shard,
        "status": "completed",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "exact_vs_sketch_and_distortion": {
            "layer_shapes": layer_shapes,
            "dense_fp32_mb": round(dense_bytes_fp32 / (1024 * 1024), 3),
            "sketch_fp32_kb": round(sketch_bytes_fp32 / 1024.0, 2),
            "factor_fp32_mb_by_rank": {r: round(b / (1024 * 1024), 3) for r, b in factor_bytes_by_rank.items()},
            "mean_factor_fp32_mb": round(float(np.mean(list(factor_bytes_by_rank.values()))) / (1024 * 1024), 3),
            "exact_vs_sketch_scaling": s1_scaling,
        },
        "validator_scaling": val_scaling,
        "commit_sha256_ms": round(commit_ms, 3),
        "vrf_scaling": vrf_bench,
    }
    comp_path.write_text(json.dumps(out, indent=2))
    print(f"[done] Systems benchmark shard {args.shard_id:02d} -> {comp_path}", flush=True)


if __name__ == "__main__":
    main()
