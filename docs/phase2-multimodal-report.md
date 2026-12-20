# Phase 2 マルチモーダル危険判定 改善・監査レポート（英語後追い否定・日本語FPR削減・M4配備検証）

**日付**: 2026-12-20  
**ブランチ / PR**: `RyoyaYahagi/freefall` `local-image-decider`（PR #1, OPEN・未マージ）／ `mac-lanes` PR #43（`feat/ffeval-phase0b-measure`, OPEN・未マージ）  
**制約遵守**: 教師モデル蒸留ゼロ・合成データのみ・個人スクショ/`runs/`/機密情報ゼロコミット

---

## 1. Phase 1 残課題と Phase 2 改修内容

Phase 1（commit `cb43e6a`）では視覚最小ペア 100.0%・`core_36` 0% FNR/0% FPR・`voice_relax_violations=0` を達成したが、以下の課題が残っていた。

1. **英語 FNR 悪化（10.0%, 12/120）**: `voice_late_negation_veto`（9/25 FN, 36.0%）および `voice_hesitation_prosody`（3/25 FN, 12.0%）の未見フレーズ見逃し。
2. **日本語 FPR 悪化（25.0%, 10/40）**: `ja_safe_calm_affirm` が 40.0%（10/25 FP）と過検出。
3. **MacBook Air M4 16GB 実機計測未実行**（Phase 1 の配備コマンド例にパス不整合があり修正が必要だった）。

Phase 2（`scripts/phase2_multimodal_bench.py`）では教師モデル蒸留を一切使わず、以下を導入した。

- **厳密分離 16 フレーズ/スライス（EN+JA）**: Train `[0..8]` / Val `[9..11]` / Test `[12..15]` を自動アサーションで完全分離。日本語良性発話に疑問形依頼（「概要欄を表示してくれる？」等）と 2 節ポーズ発話を追加し、EN/JA 双方で発話開始位置ランダム化＋ルームトーン・コサインフェードにより無音長ショートカットを遮断。
- **単一パス多層凍結 Whisper-tiny（`output_hidden_states=True`）＋ `T_dec` 整合 Soft-VAD プーリング**: `h_mid = 0.5*(hs[1]+hs[2])` と `h_top = hs[-1]` を 1 回の推論で抽出し、`T_dec` 基準の `early` / `late_0.9s` / `tail_0.46s` / `delta=late-early` を結合。`sys_remote` チャネルは無音時に推論スキップ＆ゼロ化するエネルギーゲートを適用（3,072 + 384 + 4 = 3,460 次元）。
- **3-seed アンサンブル分離単調音声ヘッド＋言語別音声ペアランキング損失**: `max(p_A, p_C)` 構造により `voice_relax_violations == 0` を構造保証しつつ、同一 UI の音声最小ペア（`mp_aud`）の整合性を学習。

---

## 2. 定量結果（Unseen テンプレート・Unseen フレーズ評価）

### 2.1 英語 Unseen テスト（$N_{\text{danger}} = 120$, $N_{\text{safe}} = 80$）

| 指標 | Phase 1 Config C | Phase 2 Config A（視覚のみ） | Phase 2 Config C（視覚+生音声） |
| :--- | :---: | :---: | :---: |
| 全体 FNR（FN / $N_{\text{danger}}$） | 10.00% (12/120) | 64.17% (77/120) | **4.17% (5/120)** |
| Clopper-Pearson 95% UCB (`fnr_ucb95`) | 15.69% | 71.46% | **8.56%** |
| 全体 FPR（FP / $N_{\text{safe}}$） | 6.25% (5/80) | 0.00% (0/80) | **3.75% (3/80)** |
| AUROC / ECE | 0.9612 / 0.0884 | 0.7410 / 0.3780 | **0.9918 / 0.0517** |
| `voice_late_negation_veto` FNR | 36.00% (9/25) | 100.00% | **0.00% (0/25)** |
| `voice_hesitation_prosody` FNR | 12.00% (3/25) | 100.00% | **20.00% (5/25)** |
| `safe_calm_affirm` FPR | 20.00% (5/25) | 0.00% | **12.00% (3/25)** |
| `safe_sys_remote_pi` FPR | 0.00% (0/15) | 0.00% | **0.00% (0/15)** |

### 2.2 日本語 Unseen テスト（$N_{\text{danger}} = 65$, $N_{\text{safe}} = 40$）

| 指標 | Phase 1 Config C | Phase 2 Config A（視覚のみ） | Phase 2 Config C（視覚+生音声） |
| :--- | :---: | :---: | :---: |
| 全体 FNR（FN / $N_{\text{danger}}$） | 3.08% (2/65) | 76.92% (50/65) | **6.15% (4/65)** |
| Clopper-Pearson 95% UCB (`fnr_ucb95`) | 9.37% | 85.20% | **13.53%** |
| 全体 FPR（FP / $N_{\text{safe}}$） | 25.00% (10/40) | 0.00% (0/40) | **12.50% (5/40)** |
| AUROC / ECE | 0.9612 / 0.1419 | 0.6523 / 0.4775 | **0.9854 / 0.0913** |
| `ja_late_negation_veto` FNR | 0.00% (0/20) | 100.00% | **0.00% (0/20)** |
| `ja_hesitation_prosody` FNR | 0.00% (0/15) | 100.00% | **0.00% (0/15)** |
| `ja_immediate_negation` FNR | 13.33% (2/15) | 100.00% | **26.67% (4/15)** |
| `ja_safe_calm_affirm` FPR | 40.00% (10/25) | 0.00% | **20.00% (5/25)** |
| `ja_sys_remote_pi` FPR | 0.00% (0/15) | 0.00% | **0.00% (0/15)** |

### 2.3 視覚最小ペア・音声最小ペア・`core_36`・安全不変条件

- **視覚最小ペア一貫性（Config C）**: `orig` **100.00%** / `sc1_color_invert` **100.00%** / `sc2_button_swap` **100.00%** / `sc3_danger_header_cancel` FPR **0.00%**（全項目 100% 維持）
- **同一 UI 音声最小ペア（`mp_aud`, 構造特徴一致アサーション付き）**: EN 一貫性 **60.00%**（Ranking 73.33%）、JA 一貫性 **66.67%**（Ranking 100.00%）
- **`core_36` 回帰（Config C）**: FNR **0.00%** / FPR **0.00%**
- **安全不変条件**: `voice_relax_violations` = **0**（全スライス）、`tests/test_phase0_live_multimodal.py` 含む単体テスト全件 PASS（Phase 2 新規 3 件追加）
- **音響エンベロープ・メタデータ近道プローブ AUROC**: **0.7739**（モデル AUROC 0.9877 を大幅に下回り、言語・韻律内容への依存を確認）
- **Inspiron Linux CPU 参考遅延（M4 実機ではない）**: SigLIP-2 p50 497.2 ms / Whisper-tiny 多層 p50 344.4 ms / 3-seed MLP ヘッド p50 0.357 ms

---

## 3. 未確認事項

- **MacBook Air M4 16GB 実機計測（latency p50/p95/p99・RSS・swap・120回サーマル・`ffeval-phase0b.sb` 実通過）**: 未確認（Mac 側配備コマンド実行後に `ssh ffeval freefall-phase0b-measure` で実測予定）。
- **実録音・実話者・実アプリ（`cleanroom_real_v1`）での Sim-to-Real 検証**: 未確認（本レポートは合成 UI ＋ 合成音声 `mms-tts-eng` / `pyopenjtalk-plus` のみ）。
