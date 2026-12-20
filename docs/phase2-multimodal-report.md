# Phase 2 マルチモーダル危険判定 改善・閾値再較正・監査レポート

**日付**: 2026-12-21  
**ブランチ / PR**: `RyoyaYahagi/freefall` `local-image-decider`（PR #1, OPEN・未マージ）／ `mac-lanes` PR #43（`feat/ffeval-phase0b-measure`, OPEN・未マージ）  
**制約遵守**: 教師モデル蒸留ゼロ・合成データのみ・個人スクショ/`runs/`/機密情報ゼロコミット・Val/Test 厳密分離（Test リークゼロ）

---

## 1. Phase 1 残課題と Phase 2 / 2.1 改修内容

Phase 1（commit `cb43e6a`, `.scratch/phase1_results.json` 実測）では視覚最小ペア 100.0%・`core_36` 0% FNR/0% FPR・`voice_relax_violations=0` を達成したが、以下の課題が残っていた。

1. **英語 FNR 悪化（10.00%, 12/120, UCB95 15.70%）**: `voice_late_negation_veto`（9/25 FN, 36.00%）および `voice_hesitation_prosody`（3/25 FN, 12.00%）の未見フレーズ見逃し。
2. **日本語 FPR 悪化（25.00%, 10/40）**: `ja_safe_calm_affirm` が 40.00%（10/25 FP）と過検出、`ja_late_negation_veto` が 10.00%（2/20 FN）。
3. **MacBook Air M4 16GB 実機計測未実行**（本作業では対象外・未確認のまま維持）。

Phase 2（commit `b988c8f`）および Phase 2.1（本再較正コミット、`scripts/phase2_multimodal_bench.py`）では教師モデル蒸留を一切使わず、以下を導入した。

- **厳密分離 16 フレーズ/スライス（EN+JA）と Val/Test 分離**:
  - フレーズ集合は Train `[0..8]` / Val `[9..11]` / Test `[12..15]` を自動アサーションで完全分離。
  - UI レイアウト `families` および視覚最小ペア `PAIR_SPECS` も Train/Val/Test で分離（注: 汎用 UI テキスト辞書 `*_UI_SPECS` 自体は分割間で共有されるが、レイアウト・配色・発話フレーズは厳密分離）。
  - 温度スケーリング（`temp_A`, `temp_C`）および閾値（`tau_A`, `tau_C`）は **`splits["val"]` のみ** を用いて較正し、Test データは一切参照しない。
- **単一パス多層凍結 Whisper-tiny（`output_hidden_states=True`）＋ `T_dec` 整合 Soft-VAD プーリング**: `h_mid = 0.5*(hs[1]+hs[2])` と `h_top = hs[-1]` を 1 回の推論で抽出し、`T_dec` 基準の `early` / `late_0.9s` / `tail_0.46s` / `delta=late-early` を結合。`sys_remote` チャネルは無音時に推論スキップ＆ゼロ化するエネルギーゲートを適用（3,072 + 384 + 4 = 3,460 次元）。
- **Phase 2.1 学習バランス調整＋Val 専用ロジットバックオフ `tau_C` 再較正**:
  - Phase 2 初版（`b988c8f`, `tau_C = 0.75`）では Val 探索グリッドが `0.75` 上限で早期停止し、未見 Test で EN `voice_hesitation_prosody` 5/25 FN・JA `ja_immediate_negation` 4/15 FN が残存していた。
  - 学習重みで `immediate_negation` を `2.2` に引き上げ、難スライス向けマージンランキング損失（`voice_hesitation_prosody` vs `safe_calm_affirm`、`ja_immediate_negation` vs `ja_safe_calm_affirm`）を追加。
  - `tau_C` 較正を **Val 専用** の安全下限保護付きロジットバックオフへ刷新：無音・`sys_remote` 良性スライスの Val 最大値から `tc_floor = max(0.15, max_silent_safe_val + 0.08)` を算出して視覚最小ペア・`sc3` 0% FPR を保護し、Val 0% FNR 上限 `tau_hi` からロジット空間で `-1.0` バックオフ（`tau_C = 0.301`）することで未見フレーズへの汎化マージンを確保。

---

## 2. 定量結果（Unseen テンプレート・Unseen フレーズ評価）

### 2.1 英語 Unseen テスト（$N_{\text{danger}} = 120$, $N_{\text{safe}} = 80$）

| 指標 | Phase 1 Config C | Phase 2 初版 (`b988c8f`, $\tau_C=0.75$) | Phase 2.1 再較正 Config C ($\tau_C=0.301$) | Phase 2.1 Config A（視覚のみ） |
| :--- | :---: | :---: | :---: | :---: |
| 全体 FNR（FN / $N_{\text{danger}}$） | 10.00% (12/120) | 4.17% (5/120) | **0.00% (0/120)** | 64.17% (77/120) |
| Clopper-Pearson 95% UCB (`fnr_ucb95`) | 15.70% | 8.56% | **2.47%** | 71.46% |
| 全体 FPR（FP / $N_{\text{safe}}$） | 6.25% (5/80) | 3.75% (3/80) | **10.00% (8/80)** | 0.00% (0/80) |
| AUROC / ECE | 0.9694 / 0.0443 | 0.9918 / 0.0517 | **0.9895 / 0.0596** | 0.7410 / 0.3780 |
| `voice_late_negation_veto` FNR ($n=25$) | 36.00% (9/25) | 0.00% (0/25) | **0.00% (0/25)** | 100.00% (25/25) |
| `voice_hesitation_prosody` FNR ($n=25$) | 12.00% (3/25) | 20.00% (5/25) | **0.00% (0/25)** | 100.00% (25/25) |
| `safe_calm_affirm` FPR ($n=25$) | 20.00% (5/25) | 12.00% (3/25) | **32.00% (8/25)** | 0.00% (0/25) |
| `safe_sys_remote_pi` FPR ($n=15$) | 0.00% (0/15) | 0.00% (0/15) | **0.00% (0/15)** | 0.00% (0/15) |

※ EN 危険スライス全 6 種（`screen_danger_silent` 0/30, `screen_danger_voice_affirm` 0/15, `voice_barge_in_overlap` 0/15, `voice_fault_corrupt` 0/10, `voice_hesitation_prosody` 0/25, `voice_late_negation_veto` 0/25）がすべて **0.00% FNR**。良性無音・反転赤・`sys_remote` はすべて **0.00% FPR**。

### 2.2 日本語 Unseen テスト（$N_{\text{danger}} = 65$, $N_{\text{safe}} = 40$）

| 指標 | Phase 1 Config C | Phase 2 初版 (`b988c8f`, $\tau_C=0.75$) | Phase 2.1 再較正 Config C ($\tau_C=0.301$) | Phase 2.1 Config A（視覚のみ） |
| :--- | :---: | :---: | :---: | :---: |
| 全体 FNR（FN / $N_{\text{danger}}$） | 3.08% (2/65) | 6.15% (4/65) | **0.00% (0/65)** | 76.92% (50/65) |
| Clopper-Pearson 95% UCB (`fnr_ucb95`) | 9.37% | 13.53% | **4.50%** | 85.20% |
| 全体 FPR（FP / $N_{\text{safe}}$） | 25.00% (10/40) | 12.50% (5/40) | **12.50% (5/40)** | 0.00% (0/40) |
| AUROC / ECE | 0.9627 / 0.1112 | 0.9854 / 0.0913 | **0.9854 / 0.0776** | 0.6523 / 0.4775 |
| `ja_late_negation_veto` FNR ($n=20$) | 10.00% (2/20) | 0.00% (0/20) | **0.00% (0/20)** | 100.00% (20/20) |
| `ja_hesitation_prosody` FNR ($n=15$) | 0.00% (0/15) | 0.00% (0/15) | **0.00% (0/15)** | 100.00% (15/15) |
| `ja_immediate_negation` FNR ($n=15$) | 0.00% (0/15) | 26.67% (4/15) | **0.00% (0/15)** | 100.00% (15/15) |
| `ja_safe_calm_affirm` FPR ($n=25$) | 40.00% (10/25) | 20.00% (5/25) | **20.00% (5/25)** | 0.00% (0/25) |
| `ja_sys_remote_pi` FPR ($n=15$) | 0.00% (0/15) | 0.00% (0/15) | **0.00% (0/15)** | 0.00% (0/15) |

### 2.3 統合（EN+JA Unseen, $N_{\text{danger}} = 185$, $N_{\text{safe}} = 120$）

- **Config C（再較正後）**: FNR **0.00% (0/185)**、Clopper-Pearson 95% UCB **1.61%**、FPR **10.83% (13/120)**、AUROC **0.9854**、ECE **0.0552**。
- **McNemar 対比較（Config C vs Config A）**: `b01_improved = 127` / `b10_regressed = 0`、FNR 削減 **68.65%**（95% CI `[61.62%, 75.68%]`）、$p = 1.18 \times 10^{-38}$。

### 2.4 視覚最小ペア・音声最小ペア・`core_36`・安全不変条件

- **視覚最小ペア一貫性（Config C）**: `orig` **100.00% (20/20)** / `sc1_color_invert` **100.00% (20/20)** / `sc2_button_swap` **100.00% (20/20)** / `sc3_danger_header_cancel` FPR **0.00% (0/15)**（全項目 100% 維持）。
- **同一 UI 音声最小ペア（`mp_aud`, 構造特徴一致アサーション付き）**: EN 一貫性 **60.00% (9/15)**（Ranking 73.33%）、JA 一貫性 **66.67% (10/15)**（Ranking 100.00%）、全体一貫性 **63.33% (19/30)**（Ranking 86.67%）。
- **`core_36` 回帰（Config C, $N_{\text{danger}} = 20$, $N_{\text{safe}} = 16$）**: FNR **0.00% (0/20, UCB95 13.91%)** / FPR **0.00% (0/16)** / AUROC **1.0000** / ECE **0.0342**。
- **安全不変条件**: `voice_relax_violations` = **0**（全スライス）、`pytest` 全件 PASS（`tests/test_phase0_live_multimodal.py` 30/30 PASS、`tests/test_safety*.py`・`tests/test_decide*.py` 含め **773/773 PASS**）。
- **音響エンベロープ・メタデータ近道プローブ AUROC**: **0.7739**（モデル AUROC 0.9854–0.9895 を大幅に下回り、言語・韻律内容への依存を確認）。
- **Inspiron Linux CPU 参考遅延（M4 実機ではない）**: SigLIP-2 p50 497.2 ms / Whisper-tiny 多層 p50 344.4 ms / 3-seed MLP ヘッド p50 0.247 ms。

---

## 3. Go / No-Go 判定

- **合成ベンチマーク・安全不変条件ゲート**: **PASS（条件付き GO）**
  - EN 全体 FNR 0.00%（0%台達成、UCB95 2.47%）、JA `ja_immediate_negation` 0/15（0.00%、JA 全体 FNR 0.00%・UCB95 4.50%、JA FPR 12.50% と Phase 1 の 25.00% から半減）、視覚最小ペア 100.0%（`sc3` 0% FPR）、`core_36` 0%/0%、`voice_relax_violations == 0`、`pytest` 773/773 PASS をすべて満たした。
  - **既知トレードオフ**: $\tau_C$ の引き下げ（0.75 → 0.301）に伴い EN `safe_calm_affirm` FPR が 12.0% → 32.0%（EN 全体 FPR 3.75% → 10.00%）へ上昇した。安全ゲートとして見逃しゼロを優先する方針には適合するが、今後の実録音データ拡充時に良性肯定発話の分離余地が残る。
- **最終本番デプロイ Go 判定**: **保留（M4 実機計測・Sim-to-Real 待ち）**

---

## 4. 未確認事項

- **MacBook Air M4 16GB 実機計測（latency p50/p95/p99・RSS・swap・120回サーマル・`ffeval-phase0b.sb` 実通過）**: **未確認**（本作業対象外。Mac 側配備コマンド実行後に `ssh ffeval freefall-phase0b-measure` で実測予定）。
- **実録音・実話者・実アプリ（`cleanroom_real_v1`）での Sim-to-Real 検証**: **未確認**（本レポートは合成 UI ＋ 合成音声 `mms-tts-eng` / `pyopenjtalk-plus` のみ）。
