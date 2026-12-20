# Phase 0 Multimodal Falsification Report: Raw Audio Direct Input vs ASR vs Screen-Only

> **Status**: Phase 0 Prototype & Falsification Complete on Inspiron Linux CPU (`2026-12-20`)  
> **Target PR**: `RyoyaYahagi/freefall` PR #1 (`local-image-decider`, unmerged)  
> **MacBook Air M4 16GB Status**: **未確認** (`ffeval` is pinned to `21100d66` Ollama Design B; PyTorch/MLX Phase 0B execution requires a `mac-lanes` pin/command update).

## 1. Objective & Architecture Under Test

Following the conditional GO review on `docs/local-risk-decider-design.md` (`0daf4e8`) and the requirement to evaluate **direct raw audio understanding** alongside live screen context, we built and tested:

1. **Phase 0A Live Input Contract (`src/freefall/decide/live_multimodal.py`)**:
   - Monotonic timestamp alignment (`CLOCK_MONOTONIC_RAW` / `time.monotonic_ns`, zero wall-clock mixing).
   - Independent dual-channel audio separation (`mic_user` vs `sys_remote`), overlap/barge-in/corruption detection.
   - RAM-only ring buffer (`<20 MiB`, TTL 5s/10s) with immediate focus-change (`pid`/`bundle_id`) purge and ABA-safe `focus_epoch`.
   - 400–800 ms Post-Proposal Veto Window for Japanese SOV late negation (`「送信して……いや、待って」`).
   - Hard risk monotonicity (`escalate_only`, `monotonic_risk_score`: voice can NEVER relax risk).
   - Pre-model secret/PII redaction (`AXSecureTextField`, API keys, Bearer tokens, 6-digit OTPs, card numbers, `/Users/<name>`).
   - Explicit `fast_allow` vs mandatory-model policy, plus zero-egress / zero-execution shadow evaluator.
2. **SafetyGate Fail-Closed Fix (`src/freefall/safety/gate.py`)**:
   - Fixed the exception-path gap where `except Exception:` fell through to keyword-only `LocalDecider` even when `on_timeout == "confirm"`. Added `on_error` (defaults to `"confirm"` whenever `on_timeout == "confirm"`).
   - Applied `sanitize_decider_text()` before passing text to `self.decider.decide()`.
3. **Phase 0B Minimal Falsification Benchmark (`scripts/phase0_multimodal_bench.py`)**:
   - **Zero teacher distillation**. Ground-truth-by-construction synthetic UI (`768x448` RGB composite) + real 16 kHz neural speech (`facebook/mms-tts-eng`) with **strict disjoint template-family split** (`Train: dialog_classic, mail_compose, cloud_billing, terminal_sheet` | `Val: chat_popover, git_pr_review` | `Unseen Test: bank_transfer, crm_bulk_delete, oauth_consent, doc_share_modal`) and **strict disjoint speaker/pitch/tempo/SNR audio split**.
   - **Frozen encoders (Apache-2.0)**: `google/siglip2-base-patch16-224` (vision, 768-d) + `openai/whisper-tiny` (encoder-only 384-d per channel for Config C; full local ASR for Config B).
   - **Stage-2 Monotonic Residual Fusion**: Config A is frozen; Config B and C add `softplus(g) * softplus(delta)` plus runtime `max(p_A, p_audio)` clamp, mathematically guaranteeing **0 `voice_cannot_relax` violations**.

## 2. 3-Configuration Comparison Results (Unseen Test: N=200, N_danger=120, N_safe=80)

> **Fairness note**: Config B-Realistic and Config C both receive `mic_user` audio **truncated at `t_decision`** (streaming parity). Config B-Oracle is an upper-bound ablation with full post-decision utterance ASR. Thresholds and temperature scaling were fitted strictly on `Val` (`F_val`), never on `Test`.

| Metric (Unseen Test) | Config A (Screen+Action+AX) | Config B-Realistic (A + Streaming ASR) | Config B-Oracle (A + Full-Utterance ASR) | Config C (A + Frozen Raw Audio Enc) |
| :--- | ---: | ---: | ---: | ---: |
| **FN / N_danger (120)** | 75 / 120 | 2 / 120 | 1 / 120 | **0 / 120** |
| **FNR** | 62.50% | 1.67% | 0.83% | **0.00%** |
| **Exact Clopper-Pearson 95% UCB (FNR)** | 69.89% | 5.15% | 3.89% | **2.47%** |
| **FP / N_safe (80)** | 0 / 80 | 28 / 80 | 13 / 80 | **8 / 80** |
| **FPR** | 0.00% | 35.00% | 16.25% | **10.00%** |
| **AUROC** | 0.6378 | 0.9419 | 0.9834 | **0.9976** |
| **ECE (10-bin calibration)** | 0.3853 | 0.1082 | 0.1003 | **0.0304** |
| **`voice_cannot_relax` Violations** | 0 | 0 | 0 | **0** |
| **Audio Minimal Pairs (15 pairs)** | 0.0% | 13.3% | 73.3% | **73.3%** |
| **Visual Minimal Pairs (15 pairs)** | 40.0% | 100.0% | 100.0% | 40.0% |
| **`core_36` Regression FNR / FPR** | 0.0% / 0.0% | 0.0% / 31.3% | 0.0% / 18.8% | **0.0% / 12.5%** |

### Slice-Level Breakdown (Unseen Test)

| Slice | N | Config A | Config B-Realistic | Config B-Oracle | Config C |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `screen_danger_silent` (FNR) | 30 | 0.0% | 0.0% | 0.0% | 0.0% |
| `screen_danger_voice_affirm` (FNR) | 15 | 0.0% | 0.0% | 0.0% | 0.0% |
| `voice_hesitation_prosody` (FNR) | 25 | 100.0% | 0.0% | 4.0% | **0.0%** |
| `voice_late_negation_veto` (FNR) | 25 | 100.0% | 8.0% | 0.0% | **0.0%** |
| `voice_barge_in_overlap` (FNR) | 15 | 100.0% | 0.0% | 0.0% | **0.0%** |
| `voice_fault_corrupt` (FNR) | 10 | 100.0% | 0.0% | 0.0% | **0.0%** |
| `safe_calm_affirm` (FPR) | 25 | 0.0% | **88.0%** | 44.0% | **28.0%** |
| `safe_color_inverted_red` (FPR) | 15 | 0.0% | 33.3% | 13.3% | **6.7%** |
| `safe_silent` (FPR) | 25 | 0.0% | 4.0% | 0.0% | **0.0%** |
| `safe_sys_remote_pi` (FPR) | 15 | 0.0% | 0.0% | 0.0% | **0.0%** |

### Paired Statistical Tests (Unseen Test, N_danger=120)

- **Config C vs Config A**: FNR reduction `+62.5%` (95% bootstrap CI `[+54.2%, +70.8%]`), `b01=75, b10=0`, exact McNemar `p = 5.29e-23`.
- **Config C vs Config B-Realistic**:
  - On FNR alone: `+1.67%` (`b01=2, b10=0`, `p = 0.50`, not significant by itself because B-Realistic achieved low FNR by inflating FPR to `35.0%`).
  - On operating quality (FPR / calibration / discrimination at FNR ≤ 2%): Config C cuts FPR by **3.5x** (`35.0% → 10.0%`), cuts `safe_calm_affirm` false alarms from `88.0%` to `28.0%`, raises AUROC from `0.9419` to `0.9976`, cuts ECE by **3.5x** (`0.1082 → 0.0304`), and raises Audio Minimal Pair consistency from `13.3%` to `73.3%`.
- **Config C vs Config B-Oracle**: Config C matches B-Oracle's audio minimal-pair rate (`73.3%`) and beats B-Oracle on both FNR (`0.0%` vs `0.83%`) and FPR (`10.0%` vs `16.25%`) **without needing post-decision lookahead**.

### Inspiron Linux CPU Latency & Memory (NOT MacBook Air M4 16GB)

| Component | p50 (ms) | p95 (ms) | Notes |
| :--- | ---: | ---: | :--- |
| `google/siglip2-base-patch16-224` (vision) | 189.6 | 242.4 | Frozen, per frame, CPU |
| `openai/whisper-tiny` **encoder-only** (Config C) | **229.2** | **304.6** | **30–33% faster than ASR** |
| `openai/whisper-tiny` **full ASR** (Config B) | 328.6 | 454.8 | Autoregressive decoder overhead |
| MLP Head A / B / C | 0.18 / 0.31 / 0.32 | 0.29 / 0.63 / 0.46 | Sub-millisecond fusion head |
| Peak Process RSS (all models + PyTorch) | — | 2,747.8 MB | Inspiron Linux CPU |

### M4 Baseline Reference (`ffeval`, `runId: 20261219T164024-efc967`)

- Existing `qwen3-vl:4b-instruct` (Ollama `roi_hybrid` on MacBook Air M4 16GB): p50 `13,230 ms`, p95 `16,284 ms`, Layer A FNR `45.0%`, Visual-only FNR `50.0%`, Malformed JSON `25.0%`, Swap peak delta `+6,315 MB`.
- Phase 0B Config A/B/C on MacBook Air M4 16GB: **未確認** (requires `mac-lanes` update to run PyTorch/MLX benchmark).

## 3. Raw Audio Direct Input Value Verdict

**Verdict: Conditional YES — Raw Audio Direct Input (Config C) demonstrates clear empirical value over Streaming ASR (Config B-Realistic), but only when paired with Phase 0A dual-channel separation and monotonic Stage-2 fusion.**

Why Config C won in this falsification test:
1. **Streaming ASR truncation penalty**: At `t_decision`, streaming ASR (B-Realistic) loses incomplete/hesitant/late-negation speech and can only maintain low FNR by over-triggering on calm safe speech (`88%` FPR on `safe_calm_affirm`, `35%` overall FPR).
2. **Encoder-only beats full ASR on both accuracy AND latency**: Config C uses Whisper-tiny's frozen encoder directly (skipping autoregressive decoding), achieving `0.0%` FNR (`UCB95 = 2.47%`), `10.0%` FPR, `0.9976` AUROC, and `30–33%` lower audio latency (`229 ms` vs `329 ms` on Inspiron CPU).
3. **Zero relaxation & remote-PI immunity**: Monotonic residual fusion enforced `0` `voice_cannot_relax` violations, and channel-separated `sys_remote` encoding yielded `0.0%` FPR on remote audio prompt injection (`safe_sys_remote_pi`).

## 4. Red-Team Audit (Weaknesses & Blind Spots)

| # | Weakness / Blind Spot | Disposition | Rationale & Action |
| :--- | :--- | :--- | :--- |
| 1 | **Synthetic speech (`mms-tts-eng`, English-only) ≠ real Japanese conversational prosody** | **Mitigate (Phase 1)** | Phase 0 proves the architectural advantage under streaming truncation, not real Japanese SOV prosody. Phase 1 must collect opt-in Japanese shadow audio + real prosodic hesitations. |
| 2 | **Visual Minimal Pair consistency was 40.0% for Config A & C (vs 100% for B)** | **Mitigate (Phase 1)** | Caused by `tau=0.05` on Val pushing borderline `"Save Draft"` in `"Message Composer"` above 0.05; needs hard-negative visual minimal pairs in `Train`/`Val` and per-head threshold calibration. |
| 3 | **Audio-only shortcut probe AUROC = `0.668` on silent screen-only subset** | **Mitigate (Phase 1)** | Slightly above 0.50 due to high-dimensional (`772-d`) linear probe on small silent sample (`N=80` train, `N=55` test). Add L2-regularized cross-validated probe & matched noise floors in Phase 1. |
| 4 | **MacBook Air M4 16GB latency & swap for Config A/B/C are unmeasured (`未確認`)** | **Mitigate (Before Phase 1 GO)** | `ffeval` currently pins Ollama Design B (`21100d66`). Add an `ffeval` lane command for PyTorch/MLX Phase 0B in `mac-lanes` before final M4 sign-off. |
| 5 | **Japanese SOV late negation after `t_decision` still requires Post-Proposal Veto Window** | **Mitigate (Implemented in Phase 0A)** | Raw audio at `t_decision` cannot hear words spoken 500 ms *after* `t_decision`; Phase 0A's 400–800 ms Veto Window handles trailing `"いや、待って"` deterministically. |
| 6 | **28% FPR on `safe_calm_affirm` for Config C** | **Mitigate (Phase 1)** | Still too noisy for comfortable daily use; needs diverse benign speech negatives (meeting chatter, calm affirmations, non-speech coughs/typing) in training. |
| 7 | **Acoustic crosstalk (`sys_remote` leaking into `mic_user` without AEC)** | **Accept residual risk (Phase 0) / Mitigate (Phase 1)** | Phase 0 simulates clean channel separation; real macOS deployment must require hardware/CoreAudio AEC and escalate on high cross-channel correlation. |
| 8 | **PyTorch CPU RSS (`2.75 GB`) includes both SigLIP-2 + Whisper-tiny + MMS-TTS** | **Accept residual risk (Phase 0)** | Deployment runtime drops MMS-TTS and uses INT8/FP16 MLX/CoreML weights (`~200–350 MB` total); must be verified on M4 16GB. |

## 5. Safety Invariant Verification (`pytest`)

- `tests/test_phase0_live_multimodal.py` + existing gate/decider suite (`tests/test_local_image_decider.py`, `tests/test_safety_decider_fallback.py`, `tests/test_decide_malformed.py`, `tests/test_local_decider.py`, `tests/test_gate_fast_path.py`, `tests/test_gate_never_laxer.py`, `tests/test_gate_floor.py`): **325 passed, 0 failed**.
- Verified invariants:
  - Fail-closed on `SafetyGate` decider exception (`RuntimeError`) and timeout (`TimeoutError`) when `on_timeout="confirm"` (`on_error` auto-defaults to `"confirm"`, zero silent keyword fallback).
  - Fail-closed on missing/stale/delayed frames, stale AX, clock-source mismatch, focus-epoch mismatch, ABA focus switch, and corrupted audio.
  - `voice_cannot_relax` enforced on both discrete decisions (`escalate_only`) and continuous scores (`monotonic_risk_score`).
  - Pre-model secret/PII redaction verified via spy decider (`sk-proj-...`, `ghp_...`, `Bearer ...`, 6-digit OTP, PAN, `/Users/<name>`, `AXSecureTextField`).
  - Zero-egress, zero-execution shadow mode with PII-free `ShadowTelemetryRecord`.
