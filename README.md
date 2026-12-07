# GaugeGuard

**Securing Decentralized Heterogeneous-Rank LoRA Fine-Tuning Against Poisoning and Free-Riding**

GaugeGuard is an integrity protocol for decentralized collaborative fine-tuning with heterogeneous-rank LoRA adapters ($r_i \in \{4, 8, 16, 32\}$). It resolves both bilinear reparameterization evasion ($\Delta W = (B Q)(Q^{-1} A)$ and rank lifting) and the $O(m)$-pass validation bottleneck without a trusted central coordinator.

## Protocol Overview

1. **Phase 1 — SHA-256 Commitments (`gaugeguard/lora_ops.py`)**: Workers bind their LoRA factor pairs $(B_{i,\ell}, A_{i,\ell})$ before the round randomness beacon $R_t$ is revealed.
2. **Phase 2 — Capped VRF Sortition & Bilateral Sketching (`gaugeguard/bilateral_sketch.py`, `gaugeguard/protocol_econ.py`)**: A capped sublinear Ed25519 VRF elects the validation committee, and each worker's update is compressed via post-commitment bilateral random sketching $\Phi_{i,\ell} = (S_{L,\ell} B_{i,\ell})(A_{i,\ell} S_{R,\ell}) \in \mathbb{R}^{k_1 \times k_2}$ ($k_1 = k_2 = 64$), achieving exact $\mathrm{GL}(r_i)$ and rank-lift invariance without forming dense updates.
3. **Phase 3 — Stage-1 Structural Forensics (`gaugeguard/bilateral_sketch.py`)**: Five reparameterization-invariant checks over concatenated sketches and re-sketched slim-factor history: factor conditioning guard, clone/stale-replay residual, effort norm band, leave-one-out Weiszfeld geometric median alignment (recomputed without any residual-cohesion coalition of at most $\lfloor m/3 \rfloor$ workers), and layer-centered subspace residual with residual cohesion.
4. **Phase 4 — Stage-2 $O(1)$-Pass Energy+SNR Audit, Optimistic Dispute & VRF Spot-Auditing (`gaugeguard/utility_audit.py`)**: Each validator executes a single forward+backward pass on a private validation micro-batch and scores all Stage-1 survivors via matrix-free trace cyclicity. Trimmed task-coupling energy $e_i$ and cohort sign-agreement ratio $\mathrm{SNR}_t$ switch cleanly between active descent ($\mathrm{SNR}_t > 1$ and $\mu_u > \mu_{\mathrm{act}} = 0.005$) and near-convergence uniform weighting ($w_i^{\mathrm{util}} = 1.0$). High-norm outliers ($> 2.0 M_{\mathrm{med}}$) trigger deterministic exact-loss dispute; deployments can optionally layer post-commitment VRF spot-auditing ($p \in (0, 1]$) with strict loss-increase escalation.
5. **Phase 5 — Clipped Slim QR-SVD Aggregation & 100\%-Burn Settlement (`gaugeguard/aggregation.py`, `gaugeguard/protocol_econ.py`)**: Surviving updates are clipped at $1.5 M_{\mathrm{med}}$, aggregated via matrix-free slim QR-SVD directly to native per-worker ranks, and settled under two-tier slashing with 100\% stake burn.

## Repository Structure

```text
.
├── configs/
│   ├── frozen_hyperparameters.json       # Unified frozen protocol & training hyperparameters
│   └── evaluation_suite.json             # Held-out Qwen2.5-7B, Qwen2.5-3B, ViT-B/16, and systems matrix
├── gaugeguard/
│   ├── __init__.py                       # Public library API
│   ├── lora_ops.py                       # Matrix-free LoRA norms, inner products, GL(r)/rank-lift ops, commitments
│   ├── bilateral_sketch.py               # Bilateral Rademacher/OSNAP sketching & Stage-1 structural forensics
│   ├── utility_audit.py                  # O(1)-pass utility scoring, Energy+SNR gating, dispute & VRF spot-auditing
│   ├── aggregation.py                    # Product-space norm clipping, slim QR-SVD readout & analytic Gaussian DP
│   ├── protocol_econ.py                  # 100%-burn two-tier settlement & capped Ed25519 VRF sortition
│   ├── attacks.py                        # Poisoning, GAP, free-riding, clone/replay, and white-box adaptive threats
│   └── baselines.py                      # Comparator defenses (NormClip, FLAME, FoolsGold, Multi-Krum, SketchGuard, Dense-*, FLock)
├── experiments/
│   ├── run_pilot_calibration.py          # Disjoint Qwen2.5-0.5B pilot calibration (dispute & VRF spot-audit)
│   ├── run_qwen7b_evaluation.py          # Primary Qwen2.5-7B / AG News 22-standard + 6-white-box + 15-round suite
│   ├── run_vrf_frontier_and_transfer.py  # Qwen2.5-7B VRF spot-audit frontier + Qwen2.5-3B & ViT-B/16 transfer
│   ├── run_systems_benchmark.py          # Isolated Stage-1/Stage-2 scaling, footprints, SHA-256 & Ed25519 VRF
│   ├── run_protocol_economics.py         # 1,000-round 100%-burn anti-oligopoly & persistent minority-silo IR/IC suite
│   └── run_threshold_sensitivity.py      # Offline Stage-1 & Stage-2 threshold sensitivity sweep
└── tests/
    ├── test_gaugeguard_protocol.py       # Unit & invariant tests covering Propositions 1–2 and Theorems 1–4
    └── test_cohesion_prepruning.py       # Collinear-coalition pre-pruning of the GeoMed alignment gate
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[eval,dev]"
```

Or using `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Tests

Run the unit and theoretical-invariant test suite (CPU, no model downloads):

```bash
pytest -v
```

## Reproducing Paper Experiments

All experiments share the single frozen configuration in [`configs/frozen_hyperparameters.json`](configs/frozen_hyperparameters.json) and the evaluation matrix in [`configs/evaluation_suite.json`](configs/evaluation_suite.json).

1. **Pilot Calibration (Disjoint Qwen2.5-0.5B):**
   ```bash
   python experiments/run_pilot_calibration.py --output outputs/pilot_calibration_log.json
   ```
2. **Primary Qwen2.5-7B / AG News Evaluation (5 Shards, 1× 80 GB GPU per shard):**
   ```bash
   for s in 0 1 2 3 4; do
     python experiments/run_qwen7b_evaluation.py --shard-id "$s" --output-dir outputs/qwen7b_primary
   done
   ```
3. **VRF Spot-Audit Frontier, Multi-Round Completion & Cross-Architecture Transfer (Qwen2.5-3B & ViT-B/16):**
   ```bash
   for s in 0 1 2 3 4; do
     python experiments/run_vrf_frontier_and_transfer.py --shard-id "$s" --output-dir outputs/vrf_and_transfer
   done
   ```
4. **Isolated Systems Overhead & Scaling Benchmarks (Qwen2.5-7B & Qwen2.5-3B):**
   ```bash
   for s in 0 1; do
     python experiments/run_systems_benchmark.py --shard-id "$s" --output-dir outputs/systems_benchmark
   done
   ```
5. **100\%-Burn Protocol Economics & Persistent Minority-Silo Simulations (CPU):**
   ```bash
   python experiments/run_protocol_economics.py --output outputs/protocol_economics.json
   ```
6. **Offline Threshold Sensitivity Sweep (CPU):**
   ```bash
   python experiments/run_threshold_sensitivity.py \
     --input-dir outputs/qwen7b_primary \
     --output outputs/threshold_sensitivity.json
   ```

Each script writes self-contained JSON logs under `outputs/` containing all per-trial and per-scenario evaluation metrics reported in the paper. Pass `--offline` to any HuggingFace runner if executing on an air-gapped compute node with a pre-populated `--cache-dir`.

The sketch-distortion columns of Table V are measured on the 24 trained honest adapters of the first trial in each shard and stored as `sketch_distortion_real_adapters` in the `completion.json` files of `run_qwen7b_evaluation.py` (Qwen2.5-7B) and shard 4 of `run_vrf_frontier_and_transfer.py` (Qwen2.5-3B).

This repository contains only the code that produces the experimental data; scripts that render the paper's figures and LaTeX tables from these logs are not included.

## License

Released under the [MIT License](LICENSE).
