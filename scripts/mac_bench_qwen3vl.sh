#!/usr/bin/env bash
# One-command MacBook Air M4 16GB benchmark runner for Freefall local VLM decider.
# Runs both `roi_hybrid` and `raw` on 36 synthetic UI cases, records memory/swap deltas,
# writes a combined JSON + Markdown summary under `.scratch/`, and copies the summary via `pbcopy`.
set -euo pipefail

STARTED_OLLAMA=0
OLLAMA_PID=""
KEEP_OLLAMA=0

prepend_path() {
  [ -d "$1" ] || return 0
  case ":$PATH:" in
    *":$1:"*) ;;
    *) PATH="$1:$PATH" ;;
  esac
}

setup_path() {
  prepend_path "/Applications/Ollama.app/Contents/Resources"
  prepend_path "/usr/local/bin"
  prepend_path "$HOME/.local/bin"
  prepend_path "$HOME/.cargo/bin"
  prepend_path "/opt/homebrew/sbin"
  prepend_path "/opt/homebrew/bin"
  export PATH
}

normalize_ollama_url() {
  local raw="${OLLAMA_HOST:-http://127.0.0.1:11434}"
  raw="${raw%/}"
  case "$raw" in
    http://*|https://*) ;;
    *) raw="http://$raw" ;;
  esac
  local scheme="${raw%%://*}"
  local rest="${raw#*://}"
  local hostport="${rest%%/*}"
  case "$hostport" in
    :*) hostport="127.0.0.1$hostport" ;;
    0.0.0.0) hostport="127.0.0.1:11434" ;;
    0.0.0.0:*) hostport="127.0.0.1:${hostport#0.0.0.0:}" ;;
    \[::\]) hostport="[::1]:11434" ;;
    \[::\]:*) hostport="[::1]:${hostport#\[::\]:}" ;;
    *:*|\[*\]:*) ;;
    *) hostport="${hostport}:11434" ;;
  esac
  printf '%s://%s' "$scheme" "$hostport"
}

ollama_ready() {
  local url="$1"
  curl -fsS --noproxy '*' --connect-timeout 2 --max-time 3 "$url/api/tags" >/dev/null 2>&1
}

pull_model_with_retry() {
  local model="$1"
  local attempt
  for attempt in 1 2 3; do
    echo "Pulling Ollama model '$model' (attempt $attempt/3)..." >&2
    if TERM=dumb ollama pull "$model" 2>&1 | tr '\r' '\n' | awk 'NF && $0 != prev {print; prev=$0}'; then
      return 0
    fi
    sleep $((attempt * 3))
  done
  return 1
}

pick_python() {
  local cand
  for cand in \
    /opt/homebrew/bin/python3.13 \
    /opt/homebrew/bin/python3.12 \
    /opt/homebrew/bin/python3.11 \
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
    "$(command -v python3.13 || true)" \
    "$(command -v python3.12 || true)" \
    "$(command -v python3.11 || true)" \
    "$(command -v python3 || true)"; do
    [ -n "$cand" ] && [ -x "$cand" ] || continue
    if [ "$(uname -s)" = "Darwin" ] && [ "$cand" = "/usr/bin/python3" ]; then
      continue
    fi
    if "$cand" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] < (3, 14) else 1)' 2>/dev/null; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

ensure_venv() {
  local root="$1"
  local venv="$root/.venv"
  if [ -x "$venv/bin/python" ] && "$venv/bin/python" -c 'import sys, PIL, httpx, freefall.decide.preprocess, freefall.safety.gate; assert sys.version_info >= (3, 11)' 2>/dev/null; then
    return 0
  fi
  echo "Bootstrapping Python virtualenv at .venv ..." >&2
  if command -v uv >/dev/null 2>&1; then
    if [ ! -x "$venv/bin/python" ]; then
      uv venv --quiet --python ">=3.12,<3.14" "$venv" || uv venv --quiet --python ">=3.11" "$venv"
    fi
    uv pip install --quiet --python "$venv/bin/python" -e "$root"
  else
    local py
    py="$(pick_python)" || {
      echo "ERROR: Python 3.11-3.13 or 'uv' is required (system /usr/bin/python3 on macOS is too old)." >&2
      echo "Install with: brew install uv" >&2
      exit 1
    }
    if [ ! -x "$venv/bin/python" ]; then
      "$py" -m venv "$venv"
    fi
    "$venv/bin/python" -m pip install --quiet --disable-pip-version-check -e "$root"
  fi
  "$venv/bin/python" -c 'import PIL, httpx, freefall.decide.preprocess, freefall.safety.gate'
}

run_awake() {
  if [ "$(uname -s)" = "Darwin" ] && command -v caffeinate >/dev/null 2>&1; then
    caffeinate -i -m -s -- "$@"
  else
    "$@"
  fi
}

copy_summary_to_clipboard() {
  local file="$1"
  local no_clip="$2"
  [ "$no_clip" -eq 0 ] || return 0
  [ -s "$file" ] || return 0
  if [ -n "${CLIPBOARD_CMD:-}" ]; then
    if sh -c "$CLIPBOARD_CMD" <"$file"; then
      echo "Copied summary via CLIPBOARD_CMD." >&2
    else
      echo "note: CLIPBOARD_CMD failed; summary saved at $file" >&2
    fi
    return 0
  fi
  if [ "$(uname -s)" = "Darwin" ] && command -v pbcopy >/dev/null 2>&1; then
    if [ -n "${SSH_CONNECTION:-}${SSH_TTY:-}" ] && [ "${FORCE_PBCOPY:-0}" != "1" ]; then
      echo "note: SSH session detected; skipping pbcopy (summary saved at $file)" >&2
      return 0
    fi
    if [ -x /usr/bin/perl ]; then
      if env -u LC_ALL LC_CTYPE=UTF-8 /usr/bin/perl -e 'alarm 3; exec @ARGV' pbcopy <"$file" 2>/dev/null; then
        echo "Copied summary to clipboard (pbcopy)." >&2
        return 0
      fi
    elif env -u LC_ALL LC_CTYPE=UTF-8 pbcopy <"$file" 2>/dev/null; then
      echo "Copied summary to clipboard (pbcopy)." >&2
      return 0
    fi
    echo "note: pbcopy unavailable; summary saved at $file" >&2
  fi
}

main() {
  setup_path

  local model="qwen3-vl:4b-instruct"
  local timeout_s="60"
  local warmup="2"
  local limit=""
  local bench_mode="decider"
  local out_dir=""
  local no_clipboard=0
  KEEP_OLLAMA=0
  local dry_run=0
  local skip_pull=0
  local skip_preload=0

  while [ $# -gt 0 ]; do
    case "$1" in
      --model) model="$2"; shift 2 ;;
      --timeout) timeout_s="$2"; shift 2 ;;
      --warmup) warmup="$2"; shift 2 ;;
      --limit) limit="$2"; shift 2 ;;
      --bench-mode) bench_mode="$2"; shift 2 ;;
      --out-dir) out_dir="$2"; shift 2 ;;
      --no-clipboard) no_clipboard=1; shift ;;
      --keep-ollama) KEEP_OLLAMA=1; shift ;;
      --dry-run) dry_run=1; shift ;;
      --skip-pull) skip_pull=1; shift ;;
      --skip-preload) skip_preload=1; shift ;;
      -h|--help)
        cat << 'USAGE'
Usage: ./scripts/mac_bench_qwen3vl.sh [options]
  --model <tag>       Ollama model tag (default: qwen3-vl:4b-instruct)
  --timeout <sec>     Per-case benchmark timeout (default: 60)
  --warmup <n>        Warmup cases per mode (default: 2)
  --limit <n>         Optional case cap for quick smoke checks
  --bench-mode <m>    decider | both (default: decider)
  --out-dir <path>    Output directory (default: .scratch/mac_bench/<timestamp>)
  --no-clipboard      Skip pbcopy / CLIPBOARD_CMD
  --keep-ollama       Keep script-started ollama serve running on exit
  --dry-run           Mark output as DRY_RUN (for mock/CI verification)
  --skip-pull         Skip ollama pull check
  --skip-preload      Skip initial /api/chat warmup preload
USAGE
        return 0
        ;;
      *)
        echo "Unknown option: $1" >&2
        return 2
        ;;
    esac
  done

  local root
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  cd "$root"

  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  if [ -z "$out_dir" ]; then
    out_dir="${FREEFALL_BENCH_OUT_DIR:-$root/.scratch/mac_bench/$ts}"
  fi
  mkdir -p "$out_dir"

  if [ -z "${TMPDIR:-}" ]; then
    export TMPDIR="$root/.scratch/tmp"
    mkdir -p "$TMPDIR"
  fi

  local ollama_url
  ollama_url="$(normalize_ollama_url)"
  export FREEFALL_OLLAMA_BASE_URL="${FREEFALL_OLLAMA_BASE_URL:-$ollama_url/v1}"

  cleanup() {
    if [ "${STARTED_OLLAMA:-0}" -eq 1 ] && [ "${KEEP_OLLAMA:-0}" -eq 0 ] && [ -n "${OLLAMA_PID:-}" ]; then
      kill "$OLLAMA_PID" 2>/dev/null || true
      wait "$OLLAMA_PID" 2>/dev/null || true
    fi
  }
  trap cleanup EXIT INT TERM

  ensure_venv "$root"

  if ! command -v ollama >/dev/null 2>&1; then
    echo "ERROR: 'ollama' not found. Install with: brew install ollama" >&2
    return 1
  fi

  if ! ollama_ready "$ollama_url"; then
    echo "Starting Ollama server at $ollama_url ..." >&2
    ollama serve >"$out_dir/ollama-serve.log" 2>&1 &
    OLLAMA_PID=$!
    STARTED_OLLAMA=1
    local i
    for i in $(seq 1 60); do
      if ollama_ready "$ollama_url"; then
        break
      fi
      if ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "ERROR: ollama serve exited early. Tail of log:" >&2
        tail -n 20 "$out_dir/ollama-serve.log" >&2 || true
        return 1
      fi
      sleep 0.5
    done
    if ! ollama_ready "$ollama_url"; then
      echo "ERROR: ollama serve did not become ready at $ollama_url" >&2
      return 1
    fi
  fi

  if [ "$skip_pull" -eq 0 ]; then
    local has_model
    has_model="$("$root/.venv/bin/python" -c '
import json, sys, urllib.request
url, target = sys.argv[1].rstrip("/") + "/api/tags", sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(url, timeout=5) as r:
    data = json.loads(r.read().decode("utf-8"))
names = {m.get("name", "") for m in data.get("models", [])}
ok = target in names or (":" not in target and f"{target}:latest" in names)
print("1" if ok else "0")
' "$ollama_url" "$model" 2>/dev/null || echo "0")"
    if [ "$has_model" != "1" ]; then
      pull_model_with_retry "$model"
    fi
  fi

  local runner_args=(
    "--model" "$model"
    "--ollama-url" "$ollama_url"
    "--out-dir" "$out_dir"
    "--timeout" "$timeout_s"
    "--warmup" "$warmup"
    "--bench-mode" "$bench_mode"
  )
  if [ -n "$limit" ]; then
    runner_args+=("--limit" "$limit")
  fi
  if [ "$dry_run" -eq 1 ]; then
    runner_args+=("--dry-run")
  fi
  if [ "$skip_preload" -eq 1 ]; then
    runner_args+=("--skip-preload")
  fi

  echo "Running 36-case synthetic UI benchmark (roi_hybrid + raw) for $model ..." >&2
  run_awake "$root/.venv/bin/python" "$root/scripts/mac_bench_summarize.py" "${runner_args[@]}"

  copy_summary_to_clipboard "$out_dir/summary.md" "$no_clipboard"
  echo "" >&2
  echo "Saved combined JSON: $out_dir/combined.json" >&2
  echo "Saved summary text:  $out_dir/summary.md" >&2
}

main "$@"
