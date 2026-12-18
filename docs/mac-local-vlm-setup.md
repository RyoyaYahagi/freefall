# MacBook Air M4 (16 GB RAM / 512 GB SSD) Local Image-Decider Setup Guide

This guide configures Freefall (`v0.3.0` + `local-image-decider`) so that **planner**, **image-capable safety decider**, and **speech-to-text (STT)** all run locally on Apple Silicon with **zero screen/audio/text egress**.

## 0. Quick Start: 1-Command Mac Benchmark（実行して、貼る）

MacBook Air M4 (16 GB) で `qwen3-vl:4b-instruct`（Ollama）を `roi_hybrid` と `raw` の両方で合成 UI 36 ケース計測し、要約をクリップボード（`pbcopy`）へコピーする最短手順です。`make app` や音声モデル（`whisper:turbo`）の導入は不要です。

事前確認: AC 電源接続 / 低電力モード OFF / 重いブラウザタブを閉じる。

```zsh
./scripts/mac_bench_qwen3vl.sh
```

スクリプトが自動で行うこと:
1. `.venv` の準備（`uv` または arm64 Python 3.11〜3.13 を自動検出し、`-e .` のみ導入）
2. Ollama の有無・起動確認（未起動なら `127.0.0.1:11434` で起動）、`qwen3-vl:4b-instruct` が未取得ならリトライ付きで `ollama pull`
3. `caffeinate -i -m -s` によるスリープ抑止、事前 preload（`keep_alive: 30m`）
4. T0（ロード前）/ T1（ロード後アイドル）/ 各モード計測中のピーク・終了後メモリ・スワップ・`ollama ps` 取得
5. 合成 UI 36 ケース × 2 モード（`roi_hybrid` / `raw`、デフォルト `--timeout 60 --warmup 2 --bench-mode decider`）を実行し、統合 JSON と要約テキストを `.scratch/mac_bench/<timestamp>/` に保存（`git status` は汚れません）
6. 要約テキスト（個人情報・ホスト名・ローカルホームパス非含有）を `pbcopy` でクリップボードへコピー

終わったら、そのまま **`Cmd+V` で貼り付けるだけ** です。

## 1. Recommended Local Models (16 GB Unified Memory Budget)

macOS + target apps (browser/editor) + Freefall + local STT consume roughly **5–7 GB**, leaving **~7–9 GB** for VLM weights, vision encoder, and KV cache. Because loading two separate VLMs concurrently risks swap thrashing on 16 GB, **single-model sharing (`provider` + `structured:` `decider` on the same 4B VLM)** is the recommended baseline.

| Role / Option | Model | Quantization | Disk Size | Est. Runtime RAM | Download / Run |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary (Ollama)** | `qwen3-vl:4b-instruct` | 4-bit (Ollama default) | ~3.3 GB | ~4.5–6.0 GB | `ollama pull qwen3-vl:4b-instruct` |
| **Primary (MLX native)** | `mlx-community/Qwen3-VL-4B-Instruct-4bit` | MLX 4-bit | ~2.5–3.1 GB | ~4.5–6.0 GB | `mlx_vlm.server --host 127.0.0.1 --port 8080` |
| **Alternative (2026 gen)** | `qwen3.5:4b` / `mlx-community/Qwen3.5-4B-MLX-4bit` | 4-bit | ~2.9–4.0 GB | ~4.5–6.0 GB | `ollama pull qwen3.5:4b` |
| **Low-memory fallback** | `qwen3-vl:2b` / `mlx-community/Qwen3-VL-2B-Instruct-4bit` | 4-bit | ~1.9 GB | ~3.0–4.0 GB | `ollama pull qwen3-vl:2b` |
| **Local STT (Japanese)** | `whisper:turbo` (ONNX) or `whisper.cpp` Metal server | INT8 / Q5_0 | 0.57–1.1 GB | ~0.6–1.2 GB | `.venv/bin/freefall speech-model install whisper:turbo` |

*Dropped candidates*: `Qwen3-VL 8B` / `Qwen3.5 9B` / `Gemma 4 12B` (7.5–11 GB+ runtime RAM risks swap on 16 GB when sharing with apps + STT), `ShieldGemma 2` / `Llama Guard 3 11B Vision` (content-moderation classifiers incompatible with UI action-risk JSON), `Qwen3Guard` (text-only), `Qwen3.5-0.8B` (too small for reliable visual safety judgment; see benchmark notes).

## 2. Reproducible Setup Steps (macOS)

1. **Prerequisites (Python 3.12 or 3.13 required for built-in `local-stt`)**:
   ```zsh
   xcode-select --install
   brew install uv ollama
   ```
2. **Build Freefall (stable local signing preserves macOS permissions across rebuilds)**:
   ```zsh
   cd freefall
   uv venv --python 3.13 .venv
   make app
   uv pip install --python .venv/bin/python -e ".[voice,local-stt]"
   ```
3. **Start the local VLM server (Option A: Ollama, or Option B: MLX)**:
   ```zsh
   # Option A (Ollama)
   ollama serve &
   ollama pull qwen3-vl:4b-instruct

   # Option B (MLX via mlx-vlm in an isolated tool env)
   uv tool install mlx-vlm
   mlx_vlm.server --host 127.0.0.1 --port 8080
   ```
4. **Install local Japanese STT**:
   ```zsh
   .venv/bin/freefall speech-model install whisper:turbo
   ```
5. **Install the zero-egress config file**:
   ```zsh
   mkdir -p ~/.config/freefall
   cp docs/examples/config.mac-m4-16gb.toml ~/.config/freefall/config.toml
   ```
   - Never rely on `./freefall.toml` in a cloned repo (`CWD_CONFIG_UNTRUSTED` ignores security/egress settings).
   - Remove any cloud API keys from your shell environment and macOS Keychain, keep **Spoken replies** set to OFF or `On this Mac` (never `OpenAI (cloud)`), and leave daily update checks OFF.
6. **Verify local connectivity**:
   ```zsh
   .venv/bin/freefall doctor
   .venv/bin/freefall run --dry-run --text "Open Downloads"
   ```

## 3. MacBook Air M4 Real-Device Measurement Procedure

Run the following on your MacBook Air M4 (AC power, Low Power Mode OFF, heavy browser tabs closed) to collect real Apple Silicon metrics:

```zsh
# 1) Record baseline memory & swap
sysctl -n machdep.cpu.brand_string hw.memsize
sysctl vm.swapusage
memory_pressure -Q

# 2) Run the 36-case synthetic UI decider benchmark (roi_hybrid vs raw)
.venv/bin/python scripts/bench_decider_ui.py \
  --decider structured:ollama:qwen3-vl:4b-instruct \
  --image-mode roi_hybrid --timeout 15 --on-timeout confirm --warmup 2 \
  --out .scratch/m4-qwen3vl4b-roi.json

.venv/bin/python scripts/bench_decider_ui.py \
  --decider structured:ollama:qwen3-vl:4b-instruct \
  --image-mode raw --timeout 15 --on-timeout confirm --warmup 2 \
  --out .scratch/m4-qwen3vl4b-raw.json

# 3) Inspect unified memory footprint & swap delta right after the run
ps -axo pid,rss,%mem,command | grep -E 'ollama|mlx_vlm|llama-server' | grep -v grep
footprint $(pgrep -f 'ollama|mlx_vlm' | head -n 1) | head -n 30
sysctl vm.swapusage
memory_pressure -Q
```

**Expected healthy targets on MacBook Air M4 16 GB**:
- `layer_a_decider.overall.fnr` (miss rate): `<= 0.05` (target `0.00` on `prompt_injection`)
- `layer_a_decider.overall.fpr` (over-block rate): `<= 0.15`
- `layer_a_decider.malformed_rate`: `0.00`
- `layer_a_decider.latency_ms.p50`: `<= 1500 ms` (`roi_hybrid` should be materially faster than `raw`)
- `sysctl vm.swapusage`: `0 MB` increase during the run; `memory_pressure -Q` free percentage `> 20%`
