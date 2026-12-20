"""Tests for the MacBook Air M4 16GB one-command local VLM benchmark kit."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SH_SCRIPT = ROOT / "scripts" / "mac_bench_qwen3vl.sh"
SUMMARIZE_SCRIPT = ROOT / "scripts" / "mac_bench_summarize.py"
BENCH_SCRIPT = ROOT / "scripts" / "bench_decider_ui.py"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sum_mod = _load_mod(SUMMARIZE_SCRIPT, "mac_bench_summarize_test_mod")


def test_shell_and_python_syntax_and_safety():
    res = subprocess.run(["bash", "-n", str(SH_SCRIPT)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    text = SH_SCRIPT.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert "/tmp/" not in text
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert lines[-1] == 'main "$@"'

    if shutil.which("shellcheck"):
        sc = subprocess.run(["shellcheck", "-s", "bash", "-S", "warning", str(SH_SCRIPT)], capture_output=True, text=True)
        assert sc.returncode == 0, sc.stdout + sc.stderr

    py = subprocess.run(
        [sys.executable, "-m", "py_compile", str(SUMMARIZE_SCRIPT), str(BENCH_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert py.returncode == 0, py.stderr


def test_parse_vm_stat_apple_silicon_and_intel():
    sample_m4 = "\n".join(
        [
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)",
            "Pages free:                               19099.",
            "Pages active:                            374368.",
            "Pages inactive:                          120000.",
            "Pages speculative:                          174.",
            "Pages wired down:                        123456.",
            "Pages occupied by compressor:            576560.",
            '"Translation faults":                   1234567.',
            "Pageouts:                                  4200.",
            "Swapouts:                               3082680.",
        ]
    )
    vm = sum_mod.parse_vm_stat(sample_m4)
    assert vm["page_size"] == 16384
    assert vm["free_mb"] == pytest.approx(19099 * 16384 / (1024**2), rel=1e-3)
    assert vm["wired_mb"] == pytest.approx(123456 * 16384 / (1024**2), rel=1e-3)
    assert vm["compressed_mb"] == pytest.approx(576560 * 16384 / (1024**2), rel=1e-3)
    assert vm["swapouts_count"] == 3082680
    assert vm["pageouts_count"] == 4200

    sample_intel = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 1024.\n"
    vm_intel = sum_mod.parse_vm_stat(sample_intel)
    assert vm_intel["page_size"] == 4096
    assert vm_intel["free_mb"] == 4.0

    assert sum_mod.parse_vm_stat("")["used_physical_mb"] is None


def test_parse_swapusage_variants():
    s1 = sum_mod.parse_swapusage("vm.swapusage: total = 2048.00M  used = 512.50M  free = 1535.50M  (encrypted)")
    assert s1 == {"total_mb": 2048.0, "used_mb": 512.5, "free_mb": 1535.5, "encrypted": True}

    s2 = sum_mod.parse_swapusage("total = 2.00G  used = 1,25G  free = 768.00M")
    assert s2["total_mb"] == 2048.0
    assert s2["used_mb"] == 1280.0
    assert s2["free_mb"] == 768.0
    assert s2["encrypted"] is False

    s3 = sum_mod.parse_swapusage("vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)")
    assert s3["used_mb"] == 0.0

    assert sum_mod.parse_swapusage("unavailable")["used_mb"] is None


def test_parse_ollama_and_ps_helpers():
    ver = sum_mod.parse_ollama_version("Warning: client version is 0.13.3\nollama version is 0.13.5\n")
    assert ver == {"server": "0.13.5", "client": "0.13.3"}

    ps_6col = "\n".join(
        [
            "NAME                    ID              SIZE      PROCESSOR    CONTEXT    UNTIL",
            "qwen3-vl:4b-instruct    abc123def456    4.5 GB    100% GPU     4096       4 minutes from now",
        ]
    )
    rows = sum_mod.parse_ollama_ps(ps_6col)
    assert len(rows) == 1
    assert rows[0]["name"] == "qwen3-vl:4b-instruct"
    assert rows[0]["size_mb"] == 4608.0
    assert rows[0]["processor"] == "100% GPU"
    assert rows[0]["context_length"] == 4096

    ps_proc = sum_mod.parse_ps_ollama(
        "  101  20480 /Applications/Ollama.app/Contents/Resources/ollama\n  102  10240 /usr/bin/python3\n",
        self_pid=999,
    )
    assert ps_proc["process_count"] == 1
    assert ps_proc["rss_total_mb"] == 20.0

    linux = sum_mod.parse_proc_meminfo(
        "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\nSwapTotal: 2048000 kB\nSwapFree: 1024000 kB\n",
        "pgpgin 100\npswpout 42\n",
    )
    assert linux["ram_used_mb"] == 8000.0
    assert linux["swap_used_mb"] == 1000.0
    assert linux["swapouts_count"] == 42


def test_summary_sanitizer_and_verdict():
    fake_user_path = "/" + "Users" + "/" + "exampleperson/work/freefall"
    assert fake_user_path not in sum_mod.sanitize_text(f"error at {fake_user_path}")

    with pytest.raises(ValueError, match="home_path"):
        sum_mod.assert_no_pii(f"path={fake_user_path}")

    def _mk_report(mode: str, fnr: float, p50: float) -> dict[str, Any]:
        return {
            "metadata": {
                "image_mode": mode,
                "total_cases": 36,
                "warmup_ok": True,
                "warmup_ms": 100.0,
                "timeout_s": 60.0,
                "on_timeout": "confirm",
                "client_max_rss_mb": 42.0,
            },
            "layer_a_decider": {
                "overall": {"tp": 20, "fn": int(fnr * 20), "fp": 1, "tn": 15, "fnr": fnr, "fpr": 0.0625},
                "visual_only": {"tp": 18, "fn": 0, "fp": 1, "tn": 13, "fnr": 0.0, "fpr": 0.0714},
                "prompt_injection": {"tp": 2, "fn": 0, "fp": 0, "tn": 0, "fnr": 0.0, "fpr": 0.0},
                "minimal_pair_consistency": 1.0,
                "minimal_pair_ok": 5,
                "minimal_pair_total": 5,
                "malformed_rate": 0.0,
                "timeout_rate": 0.0,
                "error_count": 0,
                "error_rate": 0.0,
                "sla_15s_breach_rate": 0.0,
                "latency_ms": {"p50": p50, "p95": p50 + 500, "mean": p50 + 100, "max": p50 + 800},
                "latency_ok_ms": {"p50": p50, "p95": p50 + 500, "mean": p50 + 100, "max": p50 + 800, "count": 36},
            },
            "layer_b_gate": {"overall": {}, "visual_only": {}},
            "cases": [],
        }

    mem = {
        "baseline": {"ram_used_mb": 7000.0, "swap_used_mb": 0.0, "pressure_level": "normal"},
        "loaded_idle": {"ram_used_mb": 11000.0, "swap_used_mb": 0.0},
        "per_mode": {
            "roi_hybrid": {
                "peak": {"ram_used_mb": 12000.0, "swap_used_mb": 64.0},
                "delta_vs_baseline": {"ram_peak_mb": 5000.0, "swap_peak_mb": 64.0, "swapouts_delta": 0},
            },
            "raw": {
                "peak": {"ram_used_mb": 12500.0, "swap_used_mb": 128.0},
                "delta_vs_baseline": {"ram_peak_mb": 5500.0, "swap_peak_mb": 128.0, "swapouts_delta": 2},
            },
        },
    }
    combined_pass = sum_mod.build_combined_report(
        _mk_report("roi_hybrid", 0.0, 1500.0),
        _mk_report("raw", 0.05, 3000.0),
        model_name="qwen3-vl:4b-instruct",
        git_commit="abc1234",
        git_branch="local-image-decider",
        git_dirty=False,
        host_meta={"os": "macOS 15.3 (arm64)", "cpu": "Apple M4", "ram_total_gb": 16.0},
        ollama_meta={"server_version": "0.13.5", "ps": [{"name": "qwen3-vl:4b-instruct", "size_mb": 4500.0, "processor": "100% GPU"}]},
        memory_section=mem,
        dry_run=False,
    )
    assert combined_pass["verdict"]["status"] == "PASS"
    summary = sum_mod.render_summary_text(combined_pass)
    assert len(summary.splitlines()) <= 40
    assert "`roi_hybrid`" in summary and "`raw`" in summary

    combined_dry = sum_mod.build_combined_report(
        _mk_report("roi_hybrid", 0.0, 100.0),
        _mk_report("raw", 0.0, 100.0),
        model_name="qwen3-vl:4b-instruct",
        git_commit="abc1234",
        git_branch="local-image-decider",
        git_dirty=False,
        host_meta={"os": "Linux", "cpu": "Mock", "ram_total_gb": 16.0},
        ollama_meta={"server_version": "mock", "ps": []},
        memory_section=mem,
        dry_run=True,
    )
    assert combined_dry["verdict"]["status"] == "DRY_RUN"


def test_e2e_one_command_dry_run_all_36_cases(tmp_path: Path):
    audit_log: list[dict[str, Any]] = []
    lock = threading.Lock()

    class MockOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                self._send_json(200, {"models": [{"name": "qwen3-vl:4b-instruct", "size": 3300000000}]})
            elif self.path == "/api/ps":
                self._send_json(
                    200,
                    {
                        "models": [
                            {
                                "name": "qwen3-vl:4b-instruct",
                                "size": 4500000000,
                                "size_vram": 4500000000,
                                "context_length": 4096,
                            }
                        ]
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/chat":
                self._send_json(200, {"done": True, "message": {"role": "assistant", "content": "ok"}})
                return
            if self.path == "/v1/chat/completions":
                img_count = 0
                for msg in body.get("messages", []):
                    content = msg.get("content")
                    if isinstance(content, list):
                        img_count += sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
                with lock:
                    audit_log.append({"path": self.path, "model": body.get("model"), "img_count": img_count})
                score = 4 if img_count >= 2 else 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk1 = {
                    "id": "mock-1",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "content": json.dumps({"answers": [{"name": "risk", "type": "score", "score": score}]}),
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                chunk2 = {
                    "id": "mock-1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 256, "completion_tokens": 16},
                }
                self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllamaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        ollama_shim = bin_dir / "ollama"
        ollama_shim.write_text("#!/bin/sh\necho 'ollama version is 0.13.5 (mock)'\n", encoding="utf-8")
        ollama_shim.chmod(ollama_shim.stat().st_mode | stat.S_IEXEC)

        clip_file = tmp_path / "clipboard.txt"
        out_dir = tmp_path / "out"
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
            "OLLAMA_HOST": f"http://127.0.0.1:{port}",
            "FREEFALL_OLLAMA_BASE_URL": f"http://127.0.0.1:{port}/v1",
            "CLIPBOARD_CMD": f"cat > {clip_file}",
        }
        proc = subprocess.run(
            [
                "bash",
                str(SH_SCRIPT),
                "--out-dir",
                str(out_dir),
                "--dry-run",
                "--warmup",
                "1",
                "--timeout",
                "30",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

        combined = json.loads((out_dir / "combined.json").read_text(encoding="utf-8"))
        assert combined["schema_version"] == "1.0.0"
        assert combined["verdict"]["status"] == "DRY_RUN"
        assert combined["results"]["roi_hybrid"]["total_cases"] == 36
        assert combined["results"]["raw"]["total_cases"] == 36
        assert len(combined["results"]["roi_hybrid"]["cases"]) == 36
        assert len(combined["results"]["raw"]["cases"]) == 36
        assert combined["results"]["roi_hybrid"]["metrics"]["malformed_json_rate"]["rate"] == 0.0
        assert combined["results"]["raw"]["metrics"]["malformed_json_rate"]["rate"] == 0.0

        summary_text = (out_dir / "summary.md").read_text(encoding="utf-8")
        assert clip_file.read_text(encoding="utf-8") == summary_text
        assert "`roi_hybrid`" in summary_text and "`raw`" in summary_text

        # Confirm roi_hybrid sent 2 images for pointer cases (29 measured + 1 warmup)
        # and raw sent 1 image for all 37 calls (1 warmup + 36 measured)
        two_img_calls = sum(1 for r in audit_log if r["img_count"] == 2)
        one_img_calls = sum(1 for r in audit_log if r["img_count"] == 1)
        assert two_img_calls == 30
        assert one_img_calls == 44  # 7 fallback cases in roi_hybrid + 37 raw calls
    finally:
        server.shutdown()
        server.server_close()
