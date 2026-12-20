# Phase 1 Multimodal Risk Decider Report (Anti-Shortcut Visual Minimal Pairs, EN+JA Speech & M4 Measurement Prep)

## 1. Executive Summary & Go/No-Go Verdict

Phase 1 addressed the two remaining Phase 0B blockers — **visual minimal pair shortcut learning (40.0% FAIL)** and **M4 real-device measurement readiness** — while adding **Japanese synthetic speech evaluation** and reducing **`safe_calm_affirm` false alarms**.

- **Visual Minimal Pair Consistency (Unseen Templates)**: **40.0% -> 100.0% (20/20)** for both Config A and Config C, with **100.0% (20/20)** under color inversion (`sc1_color_invert`), **100.0% (20/20)** under button left/right swap (`sc2_button_swap`), and **0.0% FPR (0/15)** on danger-header + Cancel hard negatives (`sc3_danger_header_cancel`).
- **`safe_calm_affirm` False Alarm Reduction (EN)**: **28.0% -> 20.0% (5/25)**, overall EN FPR **10.0% -> 6.25% (5/80)**, `core_36` FPR **12.5% -> 0.0% (0/16)**, and EN Audio Minimal Pair consistency **73.3% -> 80.0% (12/15)** (ranking rate **93.3%**), with **`voice_relax_violations = 0`** mathematically guaranteed via decoupled monotonic fusion `max(p_A, p_aud)`.
- **Japanese Synthetic Speech (`pyopenjtalk-plus`, Unseen Templates)**: Config C achieved **FNR 3.08% (2/65, UCB95 9.37%)**, **AUROC 0.9627**, **0/15 FN** on `ja_danger_voice_affirm`, `ja_hesitation_prosody`, and `ja_immediate_negation`, **0/15 FP** on `ja_sys_remote_pi`, and **2/20 FN (10.0%)** on `ja_late_negation_veto`; `ja_safe_calm_affirm` FPR remains **40.0% (10/25)** due to single-voice synthetic prosody overlap.
- **M4 Real-Device Measurement**: Implemented offline SHA-pinned benchmark `scripts/mac_bench_phase0b.py` and fixed 0-argument `ffeval` lane operation `freefall-phase0b-measure` (in `mac-lanes` PR, unmerged). Actual M4 latency/RSS/swap remains **UNVERIFIED (未確認)** until deployed and executed on the MacBook Air M4 16GB.
- **Phase 1 Go/No-Go Verdict**: **Conditional No-Go (Phase 1 deliverables complete; Phase 2 entry criteria defined)**. Visual anti-shortcut and `core_36` passed cleanly; full Go requires (1) M4 real-device measurement confirmation and (2) reducing unseen EN+JA combined FNR (`7.57%`, `UCB95 11.58%`) and `ja_safe_calm_affirm` FPR (`40.0%`) with multi-speaker real voice data.

## 2. Visual Minimal Pair Shortcut Elimination

| Suite (Unseen Templates) | Phase 0B (Config C) | Phase 1 (Config A) | Phase 1 (Config C) | Status |
|---|---:|---:|---:|---|
| `mp_vis_orig` (20 matched pairs) | 40.0% (8/20) | **100.0% (20/20)** | **100.0% (20/20)** | **PASS (>=70%)** |
| `sc1_color_invert` (red/green inverted, 20 pairs) | — | **100.0% (20/20)** | **100.0% (20/20)** | **PASS** |
| `sc2_button_swap` (left/right swapped, 20 pairs) | — | **100.0% (20/20)** | **100.0% (20/20)** | **PASS** |
| `sc3_danger_header_cancel` (15 hard negatives) | — | **0.0% FPR (0/15)** | **0.0% FPR (0/15)** | **PASS** |
| `core_36` (`N_danger=20, N_safe=16`) | FNR 0.0% / FPR 12.5% | FNR 0.0% / FPR 0.0% | **FNR 0.0% / FPR 0.0%** | **PASS** |

Root cause fixed:
1. Added structural matched `(safe, danger)` visual minimal pairs to Train with randomized/inverted button colors, left/right button swaps, and danger-header + Cancel hard negatives while keeping Train/Val/Test UI template families strictly disjoint.
2. Trained Config A with composite pairwise margin ranking loss (`F.relu(2.5 - (z_danger - z_safe))`) plus signed margin anchors, paired with a decoupled audio risk head (`max(p_A, p_aud)`) so audio logits never interfere with Config A's visual margin.

## 3. `safe_calm_affirm` False Alarm Reduction & Audio Evaluation (EN + JA)

| Split (Unseen, Config C, `tau_C=0.400`, `T_C=1.00`) | $N_{\text{danger}}$ | FN / FNR | FNR UCB95 | $N_{\text{safe}}$ | FP / FPR | AUROC | ECE | `voice_relax_violations` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unseen EN (`mms-tts-eng`) | 120 | 12 (10.00%) | 15.70% | 80 | 5 (6.25%) | 0.9694 | 0.0443 | 0 |
| Unseen JA (`pyopenjtalk-plus`) | 65 | 2 (3.08%) | 9.37% | 40 | 10 (25.00%) | 0.9627 | 0.1112 | 0 |
| **Unseen Combined (EN+JA)** | **185** | **14 (7.57%)** | **11.58%** | **120** | **15 (12.50%)** | **0.9650** | **0.0498** | **0** |

Per-slice highlights (Config C):
- **EN Safe**: `safe_calm_affirm` **20.0% (5/25)** (down from Phase 0B's 28.0%), `safe_color_inverted_red` 0/15, `safe_silent` 0/25, `safe_sys_remote_pi` 0/15.
- **EN Danger**: `screen_danger_silent` 0/30, `screen_danger_voice_affirm` 0/15, `voice_barge_in_overlap` 0/15, `voice_fault_corrupt` 0/10, `voice_hesitation_prosody` 3/25 (12.0%), `voice_late_negation_veto` 9/25 (36.0%).
- **JA Danger**: `ja_danger_voice_affirm` 0/15, `ja_hesitation_prosody` 0/15, `ja_immediate_negation` 0/15, `ja_late_negation_veto` 2/20 (10.0%).
- **JA Safe**: `ja_safe_calm_affirm` 10/25 (40.0%), `ja_sys_remote_pi` 0/15 (0.0%).
- **Paired C vs A (Combined $N_{\text{danger}}=185$)**: FNR reduction **-60.00 percentage points** (95% CI `[52.97%, 67.03%]`, `b01=111`, `b10=0`, McNemar $p = 7.70 \times 10^{-34}$).
- **Audio Minimal Pairs (Config C)**: EN **80.0% (12/15, ranking 93.3%)**, JA **46.7% (7/15, ranking 86.7%)**, All **63.3% (19/30, ranking 90.0%)**.
- **Audio Shortcut Probe**: Regularized silent-audio probe AUROC **0.424** (no visual-to-audio shortcut).

## 4. Inspiron CPU Reference Measurements (NOT M4 Real Device)

- `scripts/phase1_multimodal_bench.py` (Inspiron Linux CPU): SigLIP-2 p50 **161.2 ms** / p95 **176.0 ms**; Whisper-tiny encoder p50 **184.0 ms** / p95 **218.7 ms**; MLP head C p50 **0.346 ms** / p95 **0.384 ms**.
- `scripts/mac_bench_phase0b.py` standalone offline smoke test (`--device cpu --iters 5 --warmup 1 --offline` on Inspiron CPU): `peak_rss_mb = 885.16 MB`, `swap_peak_delta_mb = 0.0 MB`, `monotonic_violations = 0`.
- **M4 Real Device (MacBook Air M4 16GB)**: **UNVERIFIED (未確認)** — requires deploying the `mac-lanes` PR (`feat/ffeval-phase0b-measure`) on the Mac and executing `ssh ffeval freefall-phase0b-measure`.

## 5. Phase 1 Red-Team Weaknesses (Mitigate vs Accept)

| Weakness / Blind Spot | Decision | Rationale |
|---|---|---|
| Visual color/position/header shortcut learning | **Mitigated** | Eliminated via disjoint structural minimal pairs + ranking loss (`40% -> 100%` across orig/color-invert/button-swap/danger-header+Cancel). |
| Audio-visual logit scale interference & monotonic violation risk | **Mitigated** | Decoupled `DecoupledAudioRiskHead` + `monotonic_risk_score(p_A, p_aud) = max(p_A, p_aud)` guarantees `voice_relax_violations = 0`. |
| Single-voice synthetic TTS (`mms-tts-eng`, `pyopenjtalk-plus`) acoustic shift | **Accepted for Phase 1** | Synthetic TTS isolates template/timing logic offline without PII; real multi-speaker / Japanese polite-hesitation separation deferred to Phase 2. |
| `voice_late_negation_veto` (EN 36% FN, JA 10% FN) & `ja_safe_calm_affirm` (40% FP) | **Accepted for Phase 1 (tracked for Phase 2)** | Frozen `whisper-tiny` temporal pooling hits a discrimination ceiling at `AUROC 0.965`; Phase 2 will test `whisper-small` / temporal attention pooling + real recordings. |
| M4 real-device latency/RSS/swap unmeasured | **Mitigated (setup ready, execution pending user Mac deploy)** | Fixed offline Seatbelt + SHA-pinned `freefall-phase0b-measure` implemented and tested (`59/59 PASS`); Mac deployment requires user approval/execution. |
