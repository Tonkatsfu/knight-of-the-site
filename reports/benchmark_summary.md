# Knight of the Site — System Benchmark Report

**Dataset:** UCI Phishing Websites + Real-URL Lexical Corpus (`N = 11055`: `train = 7738`, `stream = 1658`, `test = 1659`)

## 1. Latency & Model Footprint

| Component / Stage | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tier 1 Lexical Extraction (9 features) | 0.071 | 0.042 | 0.198 | 0.363 |
| Tier 1 ONNX Runtime Inference | 0.051 | 0.025 | 0.148 | 0.340 |
| **Tier 1 Total Local Edge Check** | **0.122** | **0.068** | **0.322** | **0.651** |
| Tier 2 RandomForest Scoring (30 features) | 50.616 | 51.541 | 59.367 | 70.731 |
| Tier 2 FastAPI `/api/v1/ingest` (mock network probes) | 65.243 | 66.111 | 75.693 | 82.903 |

- **Model Sizes:** `tier1_v1.onnx` = `2.05 KB` (`tier1_v2.onnx` = `2.19 KB`, budget `< 100 KB`), `tier2_v1.joblib` = `2110.2 KB` (cloud model is **1031.4x** larger than the OTA edge model).

## 2. Confidence-Gate Threshold Sweep (Holdout Test Set, N=1,659)

| Gate `[low, high]` | Edge Offload / Bandwidth Saved | Escalated (%) | Local Acc | Two-Tier Acc | Precision | Recall | F1-Score | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Edge-Only` | 100.0% | 0.0% | 0.7300 | 0.7300 | 0.7558 | 0.5769 | 0.6543 | 0.1483 |
| `[0.45, 0.55]` | 93.0% | 7.0% | 0.7511 | 0.7655 | 0.8474 | 0.5741 | 0.6845 | 0.0823 |
| `[0.40, 0.60]` | 81.4% | 18.6% | 0.7765 | 0.8101 | 0.8633 | 0.6789 | 0.7601 | 0.0855 |
| `[0.35, 0.65]` **(default)** | 81.4% | 18.6% | 0.7765 | 0.8101 | 0.8633 | 0.6789 | 0.7601 | 0.0855 |
| `[0.25, 0.75]` | 18.1% | 81.9% | 0.9136 | 0.9451 | 0.9328 | 0.9442 | 0.9385 | 0.0541 |
| `[0.15, 0.85]` | 15.2% | 84.8% | 0.9325 | 0.9500 | 0.9429 | 0.9442 | 0.9436 | 0.0455 |
| `[0.05, 0.95]` | 6.9% | 93.1% | 0.9826 | 0.9572 | 0.9611 | 0.9415 | 0.9512 | 0.0303 |
| `Cloud-Only` | 0.0% | 100.0% | 0.0000 | 0.9584 | 0.9638 | 0.9415 | 0.9525 | 0.0281 |

## 3. Continual Retraining Evaluation (`v1` vs `v2` on Holdout Test Set)

| Model | Version | Training Samples | Accuracy | Precision | Recall | F1-Score | FPR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 Edge (ONNX) | `v1` | 7738 | 0.7300 | 0.7558 | 0.5769 | 0.6543 | 0.1483 |
| Tier 1 Edge (ONNX) | `v2` | 9396 | 0.7300 | 0.7558 | 0.5769 | 0.6543 | 0.1483 |
| Tier 2 Cloud (RF) | `v1` | 7738 | 0.9584 | 0.9638 | 0.9415 | 0.9525 | 0.0281 |
| Tier 2 Cloud (RF) | `v2` | 9396 | 0.9608 | 0.9627 | 0.9483 | 0.9554 | 0.0292 |

## 4. Generated Figures

- `reports/fig1_gate_tradeoff.png`
- `reports/fig2_latency_comparison.png`
- `reports/fig3_v1_vs_v2_continual_retraining.png
