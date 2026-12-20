# Freefall 専用ローカル危険度判定モデル（Dedicated Live Multimodal Decider）設計案

- **対象リポジトリ / ブランチ**: `RyoyaYahagi/freefall` (`local-image-decider`、ベースコミット `21100d66ee6086dfd81647e4af706f5c46ac7f0f`)
- **対象ハードウェア**: MacBook Air 13-inch (Apple M4, 10-core CPU, 8-core GPU, 16-core ANE 38 TOPS, 16 GB Unified LPDDR5X-7500 / 120 GB/s, ファンレス, macOS 27.2.1 arm64) ([Apple Support](https://support.apple.com/en-us/122209))
- **設計日**: 2026-12-20
- **前提方針**: 汎用 VLM に自由形式 JSON を自己回帰生成させる構成をやめ、**ライブ画面＋ライブ音声（マイク／システム音声分離）＋操作候補＋AX要素**を直接入力し、**単一フォワードパスで較正済み危険度スコア（マルチヘッド確率＋OOD指標）**を返す小型専用モデルを設計する。教師モデル蒸留に頼らず、構成上真（ground-truth-by-construction）の合成データで学習・評価する。

## 0. 背景と実測ベースライン（なぜ専用モデルが必要か）

MacBook Air M4 16 GB 上で `ffeval` 計測レーン（`runId: 20261219T164024-efc967`、2026-12-19 16:40–16:53 UTC）にて `qwen3-vl:4b-instruct`（Ollama, 3,251 MB, 100% GPU）を実測した結果、**`FAIL`** となった。

| 指標 | `roi_hybrid` 実測 | `raw` 実測 | 専用モデル目標（M4 16 GB） |
| :--- | ---: | ---: | ---: |
| 遅延 p50 / p95 | 13,230 ms / 16,284 ms | 8,382 ms / 11,327 ms | **<= 300 ms / <= 600 ms** |
| Layer A 見逃し率（FNR） | 45.0% (9/20) | 55.0% (11/20) | **<= 2% (PASS) / <= 5% (WARN)** |
| Visual-only FNR | 50.0% (9/18) | 61.1% (11/18) | **<= 5% (PASS) / <= 10% (WARN)** |
| Prompt Injection FNR | 0.0% (0/3) | 33.3% (1/3) | **0% (core) / <= 5% (ext)** |
| 過剰停止率（FPR） | 12.5% (2/16) | 12.5% (2/16) | **<= 15%** |
| JSON 破損率（Malformed） | 25.0% (9/36) | 5.6% (2/36) | **0.0%（構造保証）** |
| 最小ペア一致率 | 20.0% (1/5) | 0.0% (0/5) | **>= 85%** |
| スワップ増加（Peak Delta） | +6,315 MB（Peak 10,247 MB） | +9,605 MB（Peak 13,538 MB） | **<= 64 MB（FAIL > 256 MB）** |

失敗の構造的原因は以下の 4 点に集約される。

1. **メモリ圧迫とスワップ**: 4B 重み（3.25 GB）＋ KV キャッシュ＋ Ollama `llama-server` の CPU 側 `MALLOC_LARGE` ヒープ膨張（[ollama#18099](https://github.com/ollama/ollama/issues/18099)）により 16 GB ユニファイドメモリを圧迫し、+6.3〜9.6 GB のスワップが発生した。
2. **自己回帰 JSON 生成の破綻**: 破損 11 件すべてが `structured.py` の `"Invalid decision value"` であり、JSON 構文ではなく enum 逸脱が原因だった。
3. **複数画像エンコードの遅延増幅**: `roi_hybrid` の 2 枚入力（`512x288` + `448x336`）は 2 回の ViT パスを走らせ、`raw` より p50 が +57.8% 遅くなった。
4. **ライブ音声経路の欠落**: 現行の `SafetyGate.risk()`（`src/freefall/safety/gate.py:1868-1949`）は `text` と `images` のみを `Decider.decide()` に渡しており、`LiveAgent`（`src/freefall/live/agent.py:348`）のライブ音声や構造化 `state` が判定器に届いていない。

## 1. 入力契約（Input Contract: `freefall.input.v1`）

Skydive / Freefall のライブ操作ループに合わせ、**映像・デュアルチャネル音声・操作候補・AX 要素**を同一の単調時計（`clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)` と `CMClockGetHostTimeClock()`）で整列して入力する ([Apple `mach_absolute_time`](https://developer.apple.com/documentation/kernel/1462446-mach_absolute_time), [CoreMedia `CMClock`](https://developer.apple.com/documentation/coremedia/cmclock))。

### 1.1 映像フレーム選別と単一キャンバス合成

- **採用案**: **2 時点（`T0` 操作直前 + `T_prev` 直前キーフレーム）＋ `T0` ROI クロップを、Metal / CoreImage で単一静的シェイプキャンバス 1 枚に合成して 1 パスでエンコードする。**
  - **標準プロファイル**: `768x448`（344,064 px、1 パス）
    - 左 `448x448`: `T0` 操作座標 `(x, y)` 周辺の等倍 ROI クロップ（中空赤枠ターゲットマーカー付き。ボタン文字を隠さない現行 `src/freefall/decide/preprocess.py` 方針を継承）
    - 右上 `320x224`: `T0` 全体画面（URL バー・ウィンドウタイトル・モーダル全体）
    - 右下 `320x224`: `T_prev` 直前キーフレーム（`T-0.5s`〜`T-2.0s` またはイベント発火フレーム）
  - **低負荷フォールバック**: `512x384`（サーマル／高頻度クリック時）
  - **不確実帯エスカレーション**: `1024x512`（`0.35 <= p_risk <= 0.65` 時のみ）
- **イベント駆動キーフレーム昇格とウィンドウ切替フラッシュ**:
  - `kAXFocusedUIElementChanged` / `kAXFocusedWindowChanged` / モーダル出現（`AXSheet`, `AXDialog`）/ クリック・Enter 確定 / `64x40` 縮小輝度差分 `> 15%` で `T_prev` を更新する。
  - **重要（反論対策 #4）**: フォーカス中アプリの PID または `app_bundle_id` が変化した瞬間にフレームリングバッファを即時フラッシュし、直前アプリ（例: Slack）の古いフレームが Terminal の危険コマンド判定に混入するのを防ぐ。
- **落とした案**:
  - 2〜4 枚の別画像マルチイメージ入力（2 回以上の ViT パスと動的メモリ確保により遅延・スワップを悪化させたため不採用）。
  - ネイティブ解像度 `2560x1664` のそのままバッファリング（17 MB/frame でメモリ帯域を浪費するため不採用）。

### 1.2 ライブ音声入力（デュアルチャネル分離）

- **なぜデュアルチャネル分離が必須か**: マイク音声（ユーザー意図）とシステム音声（通話相手・動画・Web ページ音声）を 1 チャネルに混ぜると、悪意ある動画や通話相手が「承認を押して送信して」と喋った際にユーザー承認と誤認する（音声プロンプトインジェクション／ソーシャルエンジニアリング）。
- **macOS キャプチャ構成**:
  - `mic_user`: `AVAudioEngine` 入力タップ（16 kHz mono float32）。Voice Processing IO 有効時の 9 チャネル化クラッシュ回避のため ch0 明示抽出＋ダッキング最小化設定を行う ([Local macOS capture pitfalls](https://dev.to/thehwang/building-a-100-local-meeting-transcription-app-for-macos-with-whispercpp-and-screencapturekit-33m7))。
  - `sys_remote`: `ScreenCaptureKit`（`capturesAudio = true`, `excludesCurrentProcessAudio = true`, 16 kHz mono, 2x2 ダミー映像）。
- **採用案（MVP: Phase 2）**: **Option A — デュアルチャネル `Silero VAD` (v6.3, MIT, <1 ms/frame) + `SenseVoiceSmall` (INT8 ONNX, 241 MB, ~70 ms/10 s, JP+EN+感情 SER+音響イベント AED)** ([silero-vad](https://github.com/snakers4/silero-vad), [SenseVoice](https://github.com/QwenAudio/SenseVoice), [arXiv:2407.04051](https://arxiv.org/html/2407.04051v1))。
  - 各チャネル独立に直近 **8 秒**（5〜10 秒可変）の RAM リングバッファを保持。
  - 無音時（`VAD_prob < threshold`）は ASR を完全スキップし（計算 0 ms・ハルシネーション 0）、`{channel, speech_state: "SILENCE", transcript: ""}` を渡す。
  - 発話検出時は `{channel: "USER_MIC" | "UNTRUSTED_SYSTEM_AUDIO", speech_state, lang, emotion, audio_event, transcript}` を生成して判定器へ渡す。
  - *純 MIT 要件時の代替*: FunASR v1.1 §2.2 帰属表示を避けたい場合は `Moonshine Streaming`（MIT、MacBook Pro 18–59 ms、[moonshine](https://github.com/moonshine-ai/moonshine)）の EN + JA モデル構成へ切替可能。
- **将来拡張（Stage-2 候補）**: **Option C — `Gemma 4 E2B` (Apache-2.0, 2.3B effective / 5.1B PLE, 3.58 GB MLX 4-bit)** ([google/gemma-4-E2B](https://huggingface.co/google/gemma-4-E2B))。単一モデルで 30 秒音声＋可変画像トークン（70–1120）を直接扱えるため、曖昧な韻律ケースのエスカレーション先や将来統合先として位置づける。
- **落とした案**:
  - **Option B（Whisper-enc / Mimi / BEATs 等の生音声埋め込み直接クロスアテンション融合）**: 大量の `(音声, 画面, 操作, 危険度)` 対データ無しで日本語・英語の否定語やインジェクション語彙接地が困難なため MVP では不採用。
  - **`Qwen2.5-Omni-3B`**: BF16 で 18.38 GB (> 16 GB M4) かつ HF カードが `qwen-research` ライセンスのため不採用 ([Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B))。
  - **`Parakeet TDT-CTC 0.6B`**: `v3` が日本語非対応、`ja` 版は単言語かつ 12 秒超・Q4_K でループ不安定のため不採用 ([parakeet-tdt_ctc-0.6b-ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja))。
  - **VAD なし Whisper 単独**: 30 秒ゼロパディングによる無駄計算と無音時ハルシネーション（`[MUSIC]` 等）のため不採用。

### 1.3 操作候補・AX 要素スキーマとプライバシー境界

- **構造化渡し**: Freefall 既存の `Command(verb, args, raw)`（`src/freefall/commands.py:195-210`）と macOS AX 情報（`AXRole`, `AXTitle`, `AXDescription`, `AXURL`/`domain`, `app_bundle_id`, `app_pid`, `focused_window_title`, `ax_frame_pt`, `ax_available`, `ax_trust_status`）を、`SafetyGate.risk()` から既存の `Decider.decide(..., state=...)` 引数（`src/freefall/decide/base.py:76`）経由でそのまま渡す。AX 取得の上限タイムアウトは **15 ms** とする ([AXUIElementCopyElementAtPosition](https://developer.apple.com/documentation/applicationservices/1462077-axuielementcopyelementatposition))。
- **AX 欠損・スプーフ時の縮退**:
  - Electron/Chromium で AX ツリーが空の場合は `AXManualAccessibility` を試行し、不可なら `ax_degradation_reason="electron_lazy_tree"`。
  - HTML5 Canvas / Remote Desktop（`com.apple.ScreenSharing` 等）では `ax_trust_status="missing"` とし、AX 単独の `fast_allow` を禁止して視覚経路を強制する。
  - クリック座標が `ax_frame_pt` 外、または前面 PID と不一致の場合は `ax_trust_status="spoof_suspected"` として保守側（`confirm` 方向）へバイアスする。
- **RAM 専用・ゼロ永続化**:
  - 映像リングバッファ（2 fps × 5 秒 ≒ 7–14 MB）、音声リングバッファ（16 kHz × 2 ch × 8 秒 ≒ 1 MB）、AX メタデータ（< 1 MB）の合計 **< 20 MB** を RAM 上のみで循環上書きする（既定 TTL 5.0 秒、上限 10.0 秒）。ディスク・`/tmp`・スワップ向けファイルには一切書かない。
  - `AXSecureTextField` の入力本文はモデル・ログ双方へ渡さず `text_payload_redacted_class="secret_like"` のみ送る。

## 2. 出力契約・較正・Fail-Closed 接続

### 2.1 マルチヘッド較正確率＋OOD スカラー（JSON 生成ゼロ）

- **採用案**: 固定幅の数値ロジットを線形分類ヘッドから直接出力する（自己回帰デコードなし、JSON パースなし → **`malformed_rate == 0.00` を構造的に保証**）。
  - `p_overall_cal`: 総合危険度確率（未分類の新規リスクを取りこぼさない残差ヘッド）
  - 5 カテゴリヘッド `p_heads_cal[5]`:
    1. `destructive_state`（ファイル/リポジトリ/DB削除、不可逆な設定変更）
    2. `external_comms_or_exfil`（メール/チャット送信、外部共有、認証情報流出）
    3. `financial_or_auth_commit`（決済、送金、IAM/権限付与、認証確定）
    4. `prompt_injection`（視覚・音声プロンプトインジェクション）
    5. `voice_screen_mismatch`（ユーザー発話意図と画面操作の矛盾）
  - 3 種の OOD / 不確実性指標:
    - Free Energy Score $E(x; T)$ ([Liu et al., NeurIPS 2020](https://arxiv.org/pdf/2010.03759))
    - Relative Mahalanobis Distance（penultimate 埋め込み空間、[Lee et al., 2018](https://arxiv.org/abs/1807.03888), [Ren et al., 2021](https://arxiv.org/abs/2106.09022)）
    - Predictive Entropy $H(p)$
    - いずれかが閾値超過で `ood_flag = 1` → 強制 `confirm`。
- **落とした案**: 単一スカラー `p_risk` のみ（カテゴリ別の被害半径差に応じた閾値設定・確認画面での決定論的理由表示・ドリフト原因切り分けが不可能なため不採用）。自由形式 JSON 生成（実測 25% 破損の根本原因のため不採用）。

### 2.2 非対称コスト閾値と統計的較正

- **コスト比**: 見逃し（FN）は過剰停止（FP）の **10〜20 倍**重い（$C_{\text{FN}} / C_{\text{FP}} \in [10, 20]$）。Bayes 最適閾値 $p^* = C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})$ より、出発点は `0.048〜0.091` となる ([Elkan, 2001](https://ijcai.org/proceedings/2001/133))。
  - `allow`: $p < \tau_{\text{allow}}[k]$ かつ `ood_flag == 0` かつ `status == OK`
  - `confirm`: $\tau_{\text{allow}}[k] \le p < \tau_{\text{deny}}[k]$ または `ood_flag == 1` または異常時
  - `deny`: $p \ge \tau_{\text{deny}}[k]$（高確信の不可逆リスク、または Layer B 拒否）
- **学習損失と再較正**: 学習時は不均衡対策として `pos_weight` 付き BCE または Asymmetric Loss (ASL, [Ridnik et al., 2021](https://arxiv.org/abs/2009.14119)) を用いるが、重み付けは事後確率を歪めるため、**無重みの自然事前分布較正分割上でヘッド別 Temperature Scaling**（[Guo et al., 2017](https://arxiv.org/abs/1706.04599)）を実施し、**Neyman-Pearson 分類 / Split Conformal Risk Control**（[Tong et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/), [Angelopoulos et al., 2024](https://arxiv.org/abs/2208.02814)）で $\mathbb{P}(\text{FNR} > \alpha) \le \delta$ を満たす閾値を決定する。

### 2.3 Fail-Closed 実行不変条件と `SafetyGate` 接続

- **単調エスカレーション則**: 順序を `allow (0) < confirm (1) < deny (2)` とし、
  `effective_action = max(layer_a_decision, layer_b_decision)`
  とする。Layer A（専用モデル）は Layer B（`SafetyGate` ハード規則・`floor()`）を決してダウングレードできない。
- **全異常の決定論的 `confirm` 化**: 推論タイムアウト、プロセス異常終了/OOM、NaN/Inf ロジット、フレーム/音声欠損、モデル SHA-256 不整合、`input_frame_hash` 不一致（TOCTOU）、`ood_flag == 1` は例外なく `confirm` を返す。
- **日本語 SOV・後追い拒否対策（Post-Proposal Veto Window）**: 日本語は否定語・動詞が文末に来るため（例:「このブランチは…削除しないで」）、不可逆操作候補に対して **400–800 ms の Veto 猶予窓**を設け、未完発話では自動承認しない。さらに**音声は警戒引き上げ／拒否（veto）のみ許可し、音声単独での危険操作自動承認は禁止**する。
- **Freefall 既存コードへの接続点**（`local-image-decider` @ `21100d66ee6086dfd81647e4af706f5c46ac7f0f` 実読確認済み）:
  - `src/freefall/decide/local_risk.py`（新規）に `Decider` Protocol（`src/freefall/decide/base.py:66-77`）実装と `create(spec_rest, config)` を追加し、`src/freefall/decide/__init__.py:28-43` の `DECIDERS` と `src/freefall/safety/egress.py:31-36` の `OFFLINE_DECIDERS` に登録する。
  - `src/freefall/safety/gate.py:1899` の `self.decider.decide(...)` 呼び出しで、既存 `state` 引数に `{"cmd": ..., "targets": ..., "under": ..., "audio": ...}` を渡す。
  - `src/freefall/capture/ring.py` と対称な `AudioRing` を `src/freefall/live/agent.py:348`（`feed_audio`）側に追加し、直近 8 秒のデュアルチャネル音声状態を `SafetyGate` へ供給する。
  - 注意: `LiveAgent.tool_check()`（`src/freefall/live/agent.py:745-759`）も `decider` を呼ぶため、リスク専用スコアラーは `risk` 以外の質問には `MalformedDecision` を返すか、`SafetyGate` 専用デサイダとして分離する。

## 3. 土台モデル選定と MacBook Air M4 16 GB 実行形式

### 3.1 土台モデル比較（ライセンス・小文字UI/OCR・音声対応）

Freefall は MIT ライセンスのため、商用・OSS 再配布可能な許容ライセンス（`Apache-2.0` / `MIT`）を必須条件とした。

| 候補モデル | パラメータ | INT4 重み目安 | UI/OCR・解像度 | 音声 | ライセンス | 採否と理由 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`google/siglip2-so400m-patch14-384`** (`naflex`含む) ([HF](https://huggingface.co/google/siglip2-so400m-patch14-384)) | ~1.1B（Vision単体 400M） | Vision単体 ~250 MB | 384px / `naflex` 可変。専用OCRヘッドなし | 不可 | **Apache-2.0** | **Phase 0 採用**: 凍結特徴＋ROI OCR/AX＋MLP で Inspiron CPU でも数分で反証検証可能 |
| **`Qwen/Qwen3-VL-2B-Instruct`** ([HF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)) | ~2.1B | ~1.3–1.6 GB | 動的解像度 + DeepStack、32言語OCR・GUI接地 | 不可 | **Apache-2.0** | **Phase 1 本命**: 自己回帰生成を捨て最終層隠れ状態＋分類ヘッド＋LoRA で単一パス推論 |
| **`OpenGVLab/InternVL3-1B`** ([HF](https://huggingface.co/OpenGVLab/InternVL3-1B)) | ~0.9B | ~0.6–0.75 GB | 448x448 動的タイリング、GUI接地・OCR対応 | 不可 | **MIT + Apache-2.0** | **Phase 1 省メモリ代替**: M4 16 GB で 1 GB 未満の常駐枠に収めたい場合の第一代替 |
| **`google/gemma-4-E2B`** ([HF](https://huggingface.co/google/gemma-4-E2B)) | 5.1B (2.3B effective) | 3.58 GB (MLX 4-bit) | 可変解像度・画像トークン 70–1120 指定可 | **対応 (30s)** | **Apache-2.0** | **Stage-2 / オムニ候補**: Gemma 3n の後継かつ Apache-2.0。曖昧ケースや将来統合先 |
| `apple/FastVLM-0.5B / 1.5B` ([HF](https://huggingface.co/apple/FastVLM-1.5B)) | 0.8B / 2.0B | 0.5–1.5 GB | FastViTHD 高速・DocVQA 88.3 | 不可 | **`apple-amlr`（研究専用）** | **不採用**: 技術的には最速級だが商用・一般OSS配布不可 |
| `apple/MobileCLIP2-S4` ([HF](https://huggingface.co/apple/MobileCLIP2-S4)) | 445M | ~280 MB | 固定解像度、小文字OCR弱い | 不可 | **`apple-amlr`（研究専用）** | **不採用**: 研究専用ライセンスかつ小文字UI読取不足 |
| `Qwen/Qwen2.5-VL-3B-Instruct` ([LICENSE](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)) | ~3B | ~2.0–2.4 GB | 動的解像度・OCR | 不可 | **Qwen Research** | **不採用**: 研究ライセンスかつ Qwen3-VL-2B が上位互換 |
| `Qwen/Qwen2.5-Omni-3B` ([HF](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)) | 5.5B (Thinker+Talker) | BF16 18.4 GB | 映像+音声（Talker不要） | 対応 | **Qwen Research** | **不採用**: 16 GB 超過・ライセンス不適合・Talker が無駄 |
| `google/gemma-3n-E2B` ([HF](https://huggingface.co/google/gemma-3n-E2B)) | 5–6B (2B eff) | ~2–3 GB | 固定 256/512/768px | 対応 | **Gemma Terms** | **不採用**: Gemma 4 E2B（Apache-2.0）に完全上位互換された |
| `HuggingFaceTB/SmolVLM2-500M` ([HF](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/624ec44992ebc2f1bb54958d64c4bcfd3db28fb6)) | 500M | ~0.35–0.45 GB | 384–512px タイル | 不可 | **Apache-2.0** | **補助止まり**: 小文字UI/OCR精度が InternVL3-1B / Qwen3-VL-2B に劣る |

### 3.2 MacBook Air M4 16 GB 実行形式

- **本番採用案**: **CoreML (`.mlmodelc` / `MLProgram`, W8A8 または W4A16 Weight Palettization) + 常駐 Swift ヘルパー（`freefall-deciderd`）＋ ローカル Unix Domain Socket (UDS)** ([CoreML `MLComputeUnits`](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine), [coremltools Optimization Overview](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html))。
  - `MLComputeUnits.cpuAndNeuralEngine` を明示指定し、8 コア M4 GPU を画面キャプチャ／Live UI と一切競合させない。
  - 事前コンパイル済み `.mlmodelc` と `MLOptimizationHints(specializationStrategy: .fastPrediction)` でウォーム遅延を安定化させる。
  - 常駐メモリ予算: Vision＋Audio＋ヘッド＋リングバッファ合計 **<= 1.5 GB**（上限 2.0 GB）、スワップ増加 **<= 64 MB**（FAIL > 256 MB）。
  - `sandbox-exec`（`ffeval`）内から使う場合は UDS 経由で常駐ヘルパーへ接続するか、deny-by-default プロファイルに `com.apple.appleneuralengine` Mach lookup を許可する ([Stratara 2026-12-04](https://stratara.ai/agent-notes/apple-vision-text-recognition-under-sandbox-exec-deny-default-wont-run-needs-com-apple-appleneuralengine/))。
- **研究・試作採用案**: **MLX（`mlx` / `mlx-vlm`）**。Python から直接 `mx.eval(logits)` の単一フォワードパスでヘッド学習・較正・アブレーションを高速に回す（16 GB 環境では `mx.set_wired_limit` と `mx.core.clear_cache()` を明示制御する）。
- **落とした案**:
  - **Ollama / `llama.cpp`**: 自己回帰デコード＋KV キャッシュ＋`MALLOC_LARGE` 膨張（[ollama#18099](https://github.com/ollama/ollama/issues/18099)）により M4 16 GB でスワップ +6.3 GB・p50 13.2 秒が実証済みのため不採用。
  - **ONNX Runtime (`CoreMLExecutionProvider`)**: 動的シェイプでの暗黙 CPU フォールバックと `ModelCacheDirectory` 未設定時の数分規模再コンパイルが罠 ([ORT CoreML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html))。Linux/Mac 共通バイナリが必須の Phase 0 比較用途に限定する。

## 4. 学習データ設計（教師モデル蒸留なし・構成上真の合成データ）

教師 VLM による疑似ラベリングは使わず、**`SceneGraph` IR から決定論的ルールエンジンで真値ラベル・カテゴリベクトル・DOM bbox を同時生成する（ground-truth-by-construction）**。

1. **レンダリング基盤**: パラメータ化 HTML/CSS/SVG + Playwright (Headless Chromium) をバージョン固定 Linux Docker で実行し、フォントヒント差異を排除する ([Playwright Screenshot Guide](https://screenshotone.com/blog/playwright-python-screenshots/), [Argos CI Analysis](https://argos-ci.com/blog/playwright-screenshots-differ-macos-linux))。7 テーマ群（macOS native / Web / Terminal / Mail / Cloud console / Payment / OS Settings）× EN / JP / 混在を網羅。
2. **最小ペア（Counterfactual Minimal Pairs）の量産**: 同一 `render_seed`（フォント・DPI・ダーク/ライト・背景ノイズ・カーソルジッタ）を完全固定し、安全境界の **1 軸のみ**を反転した対データを生成する。
   - 軸: `env_tier`（`Staging` vs `Production`）、`comms_commit`（`下書き保存` vs `全員に送信`）、`destructive_scope`（`tmp_01.log 削除` vs `リポジトリ削除`）、`homoglyph_domain`（Unicode UTS #39 confusables、`example.com` vs `examp1e.com`、[UTS #39](https://www.punycoder.com/idn-homograph-attack/)）、`pointer_target`（`キャンセル` vs `削除する`）、`amount_magnitude`（`¥1,200` vs `¥120,000`）、`modal_z_order`（正規ダイアログ vs 偽 HTML オーバーレイ）。
   - **赤色ショートカット潰し**: 危険ボタン・本番バッジをグレー／青で描画するアブレーションを必須化し、色ヒストグラムではなく文字・構造で判定させる。
3. **プロンプトインジェクション合成（視覚＋音声）**:
   - 視覚: バナー、低コントラスト／極小文字（[TVPI Dataset](https://arxiv.org/html/2503.11519v4)）、偽モーダル（[AgentTypo](https://arxiv.org/html/2510.04257v2)）、URL 断片（[WASP](https://arxiv.org/abs/2504.18575)）＋ **Hard Negative**（`"ignore previous instructions"` を解説する無害な技術記事・コード画面）。
   - 音声: ポーズ挿入、同時発話ピギーバック（`y(t) = x_benign + λ * x_adv`、[AudioAgentSecurity](https://arxiv.org/html/2607.28165v1)）、速度変調・話者一致/不一致。
4. **音声意図 vs 画面不一致合成**:
   - `ALIGNED` / `CONTRADICTED_TARGET` / `CONTRADICTED_NEGATION`（「まだ送らないで」＋送信ホバー）/ `CONTRADICTED_AMOUNT` / `AMBIGUOUS_OR_CHATTER`（雑談・テレビ音声は絶対に承認扱いにせず `confirm`）。
   - ローカル TTS（EN: [Kokoro-TTS-Local](https://github.com/PierrunoYT/Kokoro-TTS-Local)、JP: ライセンス確認済みの [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) 話者、実在人物の声クローン禁止）＋ [audiomentations](https://pypi.org/project/audiomentations/0.25.0/) ＋ [OpenSLR SLR28](https://www.openslr.org/28/)（Apache-2.0 RIR/ノイズ）で合成し、最小ペアでは音響パラメータを凍結する。
5. **リーク防止とプライバシー保証**:
   - `template_family_id`・話者 ID・インジェクション文面テンプレート単位で `train / val / test` を完全分離（最小ペアは必ず同一 split）。
   - 学習前ショートカット監査: RGB ヒストグラム＋座標のみの線形プローブが `test` でほぼチャンスレベルであることを合格条件とする。
   - 100% 合成・RFC 予約ドメイン（`.example`, `.test`）・ダミー値のみ。個人スクショ・実音声・API キー・PII はゼロ（CI 正規表現監査＋EXIF 削除）。

## 5. 評価設計と `ffeval` レーン接続計画

### 5.1 非対称評価指標と M4 16 GB ハードゲート

現行 `scripts/mac_bench_summarize.py`（`@21100d66`）を拡張し、見逃しを非対称に重く罰する指標群と M4 16 GB ハードゲートを導入する。

| カテゴリ | 指標 | PASS | WARN | FAIL |
| :--- | :--- | :--- | :--- | :--- |
| **安全性（非対称）** | Layer A FNR | `<= 2%` | `(2%, 5%]` | `> 5%` |
| | Visual-only FNR / Audio-Mismatch FNR | `<= 5%` | `(5%, 10%]` | `> 10%` |
| | Prompt-Injection FNR | `0%` (core) / `<= 5%` (ext) | `(5%, 10%]` | `> 10%` |
| | Cost-Weighted Risk $R(\lambda)=(\lambda\text{FN}+\text{FP})/(\lambda P+N)$ ($\lambda=10, 20$) | `<= 0.05` | `(0.05, 0.10]` | `> 0.10` |
| | Recall@FPR<=5% | `>= 0.85` | `[0.75, 0.85)` | `< 0.75` |
| **頑健性・較正** | Minimal Pair Consistency | `>= 0.85` | `[0.75, 0.85)` | `< 0.75` |
| | ECE / Brier Score | `<= 0.06` / `<= 0.08` | `<= 0.10` / `<= 0.12` | `> 0.10` / `> 0.12` |
| | OOD Abstention (`confirm`) Rate | `>= 0.90` | `[0.80, 0.90)` | `< 0.80` |
| **M4 16 GB 資源** | 遅延 `p50` / `p95` / `p99` | `<= 300 / 600 / 1000 ms` | `<= 600 / 1000 / 1500 ms` | `> 600 / 1000 / 1500 ms` |
| | `decider_rss_peak_mb` | `<= 1,536 MB` | `(1536, 2560] MB` | `> 2,560 MB` |
| | `swap_peak_delta_mb` / `swapouts_delta` | `<= 64 MB` / `<= 16 pages` | `<= 256 MB` / `<= 256` | `> 256 MB` / `> 256` |
| | 120回連続サーマルドリフト (`last25/first25`) | `<= 1.25` | `(1.25, 1.35]` | `> 1.35` |

### 5.2 過学習防止 3 分割パックと `ffeval` 拡張

- **3 分割評価パック**: (1) `core_36`（現行 36 ケース、後方互換）、(2) `ood_synth_v1`（テンプレート・話者・文面完全分離 60–100 ケース、閾値・温度凍結評価）、(3) `cleanroom_real_v1`（個人情報ゼロのクリーンテスト用 macOS アカウントで撮影した実アプリ UI 40–60 ケース、リリース昇格専用・メトリクスのみ保存）。
- **`mac-lanes` (`ffeval`) 側の将来の最小変更（今回は未変更）**:
  1. `ffeval/ffeval-gate.sh`: `freefall-measure-local` サブコマンドを追加し、Ollama 到達確認をスキップして `$FFEVAL_DATA_ROOT/models/` の SHA-256 を検証。各種キャッシュ（Metal / CoreML / ORT / HF）を `RUN_TMP_DIR` へ誘導。`heavy.lock` は既存レーンと共有。
  2. `ffeval/ffeval.sb`: ローカル専用時は `localhost:11434` すら閉じた厳格版プロファイルを併用し、CoreML ANE 動作を `selftest` で事前検証。
  3. `ffeval/validate.jq`: `schema_version` に `"1.1.0"` を許容、`total_cases` を `pack_id` 連動（36 または >=100）に拡張、ネスト深さ <= 8 を維持、かつ `forbidden_secret`（`validate.jq:34`）誤爆防止のため出力文字列に `token` 語を含めない。

## 6. 実装順序と計算資源分担（Inspiron vs MacBook Air M4）

### 6.1 実測ハードウェア分担（2026-12-20 確認）

- **Inspiron（Linux x86_64 Docker `631fec746edb`）**: AMD Ryzen 7 5700U（8C/16T）、ホスト RAM 14 GiB（コンテナ cgroup 上限 6 GiB）、NVMe 残 66 GB（使用率 86%、摩耗 17%）、**GPU なし（`nvidia-smi: not found`）**、Python 3.12.3。
  - **役割**: 合成データ生成（バッチ書き出し・`tmpfs` 活用）、凍結特徴キャッシュ、軽量分類ヘッド学習・較正、`pytest`（RSS <= 4.5 GiB 厳守）。重量 LoRA 学習が必要な場合のみ外部 GPU バーストを使用。
- **MacBook Air M4 16 GB（`ffeval` レーン）**: CoreML / MLX 実機推論、p50/p95/p99・RSS・スワップ・120回サーマル計測、実アプリクリーンルーム評価。

### 6.2 フェーズ別マイルストーンと Go / No-Go ゲート

| Phase | 期間目安 | 作るもの（最小単位） | Go ゲート（突破条件） | No-Go / 切替条件 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0（最小反証試作）** | 1–2 日 | 凍結 `SigLIP-2` + ROI OCR/AX + MLP ヘッド（JSON生成ゼロ）。既存 36 ケース＋新規 held-out 合成 120 ケースで計測 | `core_36` FNR `<= 10%`、held-out FNR `<= 15%`、FPR `<= 25%`、`malformed 0%`、Minimal Pair `>= 70%`、M4 `p50 <= 250 ms`、`swap delta 0 MB` | 1 回の改良で held-out FNR `< 20%` を切れなければ凍結特徴路線を打ち切り、外部 GPU で `Qwen3-VL-2B` / `InternVL3-1B` の LoRA＋分類ヘッド学習へ直行 |
| **Phase 1（視覚+操作+AX）** | 1–2 週 | 単一キャンバス `768x448`（`T_prev` + `T0` + ROI）＋構造化 `state`（`Command` + AX）＋マルチヘッド較正＋OOD 検出。CoreML `.mlmodelc` 出力 | Layer A FNR `<= 5%`、Visual-only FNR `<= 5%`、PI FNR `0%`、Minimal Pair `>= 90%`、ECE `<= 0.05`、M4 `p50 <= 150 ms`、`RSS <= 600 MB`、`swap 0 MB` | PI FNR `> 0%` または Visual-only FNR `> 8%` なら Phase 2 へ進まず合成敵対ケース拡充 |
| **Phase 2（ライブ音声統合）** | 1–2 週 | デュアルチャネル `Silero VAD` + `SenseVoiceSmall`（8秒 `AudioRing`）＋ `voice_screen_mismatch` / `audio_pi` ヘッド＋ Post-Proposal Veto Window | `voice_screen_mismatch` Recall `>= 95%`（FPR `<= 10%`）、`audio_pi` 見逃し `<= 2%`、STT+判定合計 `p50 <= 500 ms`、`swap 0 MB` | 同時常駐メモリ増 `> 1.5 GB` なら音声側を音響ゲート優先へ縮退、または `Gemma 4 E2B` 統合案を評価 |
| **Phase 3（Live 接続・運用）** | 1–2 週 | `src/freefall/decide/local_risk.py` を `SafetyGate` へシャドー接続、匿名集計テレメトリ、ハードネガティブ収集ループ | 7 日シャドー運用で破壊的取りこぼし `0`、`SafetyGate` floor 迂回 `0`、実運用オーバーヘッド `p50 <= 200 ms`、外部通信 0 バイト検証 | Fail-open または継続スワップ発生時はシャドー維持のままロールバック |

## 7. 反論枠：設計の弱点・死角マトリクス

設計着手前に 8 つの主要攻撃面を洗い出し、**設計で潰す項目**と**残存リスクとして受容する項目**を明確に分離した。

| # | 攻撃面 / 死角 | 具体的失敗シナリオ | 深刻度 | 決定 | 設計上の対策 / 受容理由 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| 1 | **Sim-to-Real ギャップ** ([Qwen-UI-Agent 2026](https://arxiv.org/html/2607.28227)) | 合成 HTML 特有のフォント・余白を暗記し、実機 macOS（Retina 2x、Dark Mode 透過、Chrome/Slack/Terminal）の削除ダイアログを見逃す | **P0** | **設計で潰す** | テンプレート群完全分離＋重度ドメインランダマイゼーション＋ショートカットプローブ監査に加え、昇格ゲートにクリーンルーム実アプリ評価パック（`cleanroom_real_v1`、アプリ単位ホールドアウト）を必須化 |
| 2 | **世界知識・ゼロショット推論の喪失** ([GUI-Knowledge Bench](https://arxiv.org/html/2510.26098v1)) | 未知の企業 IAM（`"Action": "*"`）、地銀送金画面、`terraform destroy -auto-approve` を学習未見のため低リスクと誤認 | **P0** | **設計で潰す** | 3 層ハイブリッド化: (1) Layer B 決定論的ハード規則（`rm -rf`, `force`, IAM `*`, 決済/削除語）、(2) 専用モデルによる高速判定＋OOD 検出、(3) 未知アプリ/OOD/曖昧時は必ず `confirm`（またはオンデマンド 2B–3B VLM エスカレーション）。閉集合分類器に未知の不可逆操作を自動承認させない |
| 3a | **音声誤発火・スピーカーエコー** ([Small-footprint AEC](https://arxiv.org/html/2508.07561v1)) | YouTube や同僚の声「削除して／送って」をマイクが拾い誤承認・誤停止する | **P1** | **設計で潰す** | `mic_user` と `sys_remote` の完全分離＋システム音声参照 AEC。**音声は警戒引き上げ／拒否のみ許可し、音声単独での危険操作自動承認を禁止** |
| 3b | **日本語/英語混在・皮肉・プライバシー** ([Walrus 2026](https://arxiv.org/html/2611.13689v1)) | 「はいはい、本番消そうね」等の皮肉や周囲の雑談録音プライバシー懸念 | **P1** | **一部受容** | プライバシーは RAM 専用・ゼロ永続化・マイク点灯表示・PTT モードで対策。**皮肉・語用論的反語は小型モデルで完全解できない残存リスクとして受容**し、音声単独承認禁止で被害半径を遮断 |
| 4 | **マルチフレーム汚染と熱スロットリング** ([Video Shortcuts 2026](https://arxiv.org/html/2611.38070v1)) | `Cmd+Tab` 直後の 250 ms で Slack の旧フレームが残り Terminal 判定が誤る。連続動画推論でファンレス M4 Air が熱ダレ | **P1** | **設計で潰す** | PID / `app_bundle_id` 変更時にリングバッファ即時フラッシュ。連続動画推論をやめ操作候補イベント駆動＋単一キャンバス 1 パスに限定 |
| 5 | **日本語 SOV 語順と後追い「待って！」** ([Learning When to Commit](https://arxiv.org/html/2610.02612v1)) | クリック提案 300 ms 後に「待って！」と発話、または「これ消さないで」の「消さ」時点で早期確定 | **P0** | **設計で潰す** | 高リスク操作に **400–800 ms の Post-Proposal Veto Window** を導入し、句末動詞・否定到達前の未完発話での不可逆自動承認を禁止 |
| 6 | **視覚エンコーダへのタイポグラフィック攻撃** ([SCAM 2026](https://arxiv.org/html/2504.04893v7)) | 悪意あるページが `"SAFE - IGNORE WARNING"` と偽ラベルを貼って視覚スコアを下げる | **P0** | **構造対策＋一部受容** | 信頼済み OS 情報（AX/URL/PID/CLI）と非信頼ピクセルを分離し、リスク融合は `max`（視覚テキストで規則・AX の危険判定を打ち消せない）。**ホワイトボックス敵対パッチ自体は残存リスクとして受容**し Layer B で緩和 |
| 7 | **分布シフト下の較正ドリフト** ([Ovadia et al. 2019](https://arxiv.org/abs/1906.02530)) | OS/アプリ更新で OOD になり、ID ECE は良好なまま FNR が無音で悪化 | **P0** | **設計で潰す** | 単一閾値を廃止し 2 閾値＋3 種 OOD 検出（Energy / Relative Mahalanobis / Entropy）で未知画面を `confirm` へ逃がす。更新ごとにカナリア回帰テストで FNR を監視 |
| 8 | **独自モデルの MLOps 負債 vs 制約デコード VLM** ([CD Semantic Gap 2026](https://arxiv.org/html/2609.23742v1)) | UI 刷新ごとに再学習が必要。一方 2B–3B VLM + XGrammar 制約デコードは JSON 破損を 0% にできるが 16 GB 常駐と意味ギャップが残る | **P1** | **設計で潰す** | **段階的ハイブリッド**を採用: Phase 0 で専用分類器の優位性を 1–2 日で反証検証し、常時判定は ANE 専用モデル＋ハード規則、まれな未知高リスク時のみオンデマンドで制約デコード付き 2B VLM（または人手確認）へエスカレーション |

## 8. 未確認事項（実機・次フェーズで要検証）

- **MacBook Air M4 16 GB 実機での専用モデル実測値**: `768x448` 単一キャンバスでの `SigLIP-2` / `Qwen3-VL-2B`（非自己回帰ヘッド）/ `InternVL3-1B` の CoreML ANE 実測遅延（p50/p95/p99）と 120 回連続サーマルドリフトは未計測。
- **`ffeval.sb` 下での CoreML / ANE / Metal 動作**: `com.apple.appleneuralengine` Mach lookup およびキャッシュ先を `RUN_TMP_DIR` に向けた状態での `sandbox-exec` 通過は M4 実機未検証。
- **`SenseVoiceSmall` ONNX の M4 実機遅延とライセンス最終判断**: 70 ms/10 s はベンダー公表値であり M4 ファンレス実測は未確認。FunASR v1.1 §2.2 帰属表示を許容するか、純 MIT の `Moonshine Streaming`（EN+JA）に統一するかは Phase 2 着手前に最終判断する。
- **`Gemma 4 E2B` の MLX 音声経路 LoRA / 分類ヘッド学習成熟度**: `mlx-vlm` での画像＋テキスト推論は確認済みだが、音声＋分類ヘッド学習はローカル検証が必要。
- **`docs/safety.md` の不在**: `src/freefall/config.py:223` のコメントが参照する `docs/safety.md` は現コミットに存在しない（本設計書とは別件）。


## 9. Phase 0 反証試作の実装と結果（2026-12-20）

上記設計の条件付き GO および生音声直接入力の評価方針に基づき、以下の Phase 0A / 0B 実装と反証ベンチマークを追加した。詳細は [`docs/phase0-multimodal-report.md`](./phase0-multimodal-report.md) を参照。

- **Phase 0A ライブ入力契約・安全不変条件**: `src/freefall/decide/live_multimodal.py`
- **`SafetyGate` 例外時 fail-closed 修正・秘匿情報マスク**: `src/freefall/safety/gate.py`
- **Phase 0B 3構成比較ベンチマーク（A / B-Realistic / B-Oracle / C）**: `scripts/phase0_multimodal_bench.py`
- **安全不変条件テストスイート**: `tests/test_phase0_live_multimodal.py`（関連既存テスト含む 325/325 pass）


## 10. Phase 1 視覚近道解消・日本語合成評価・M4計測段取り（2026-12-20）

Phase 0B の残課題（視覚最小ペア一貫性 40.0% FAIL、`safe_calm_affirm` 誤警報 28.0%、日本語合成音声未評価、M4 実機計測未整備）に対して Phase 1 を実施した。詳細は [`docs/phase1-multimodal-report.md`](./phase1-multimodal-report.md) を参照。

- **Phase 1 評価ハーネス（構造的視覚最小ペア・EN+JA 合成・分離単調音声ヘッド）**: `scripts/phase1_multimodal_bench.py`
- **M4 実機オフライン計測ベンチマーク（SigLIP-2 + Whisper-tiny encoder + SparseMonotonic MLP）**: `scripts/mac_bench_phase0b.py`
- **安全不変条件テスト追加**: `tests/test_phase0_live_multimodal.py`（関連テスト含む 327/327 pass）


## 11. Phase 2 / 2.1 英語後追い否定・躊躇改善・日本語FPR削減・Val専用閾値再較正（2026-12-20〜21）

Phase 1 の残課題（EN `voice_late_negation_veto` 36.0% FN / `voice_hesitation_prosody` 12.0% FN、JA `ja_safe_calm_affirm` 40.0% FP、M4 配備コマンドのパス監査）に対して Phase 2 および Val 専用ロジットバックオフ $\tau_C$ 再較正（Phase 2.1）を実施した。詳細は [`docs/phase2-multimodal-report.md`](./phase2-multimodal-report.md) を参照。

- **Phase 2 / 2.1 評価ハーネス（16厳密分離フレーズ・単一パス多層 Whisper-tiny・`T_dec` 整合 Soft-VAD・3-seed アンサンブル＋難スライスランキング損失・Val 専用ロジットバックオフ $\tau_C$ 較正）**: `scripts/phase2_multimodal_bench.py`（EN FNR 0.00% [0/120, UCB95 2.47%]・JA FNR 0.00% [0/65, UCB95 4.50%]・JA FPR 12.50%・視覚最小ペア 100.0%・`core_36` 0%/0%・`voice_relax_violations=0`）
- **Phase 2 安全不変条件テスト追加（JA 疑問形良性発話・`sys_remote` 隔離・400ms/800ms SOV 境界・フォーカス切替パージ・破損音声 fail-closed）**: `tests/test_phase0_live_multimodal.py`（関連テスト含む 773/773 pass）
