#!/usr/bin/env python3
"""Standalone M4 / Linux CPU benchmark for Freefall Phase 0B Config C.

Measures SigLIP-2 image encoder + Whisper-tiny audio encoder + SparseMonotonic MLP
latency (p50/p95/p99), peak RSS, swap peak delta, and thermal drift ratio.
Designed to run strictly offline inside mac-lanes ffeval Seatbelt sandbox.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    WhisperModel,
)


SIGLIP_ID = "google/siglip2-base-patch16-224"
WHISPER_ID = "openai/whisper-tiny"


class SparseMonotonicAudioHead(nn.Module):
    """Config C fusion head: zero-anchored sparse monotonic audio residual.

    f(x_img, x_aud) = g_img(x_img) + clamp(softplus(delta - margin) - softplus(-margin), min=0)
    Guarantees voice_cannot_relax >= 0 mathematically and exact 0.0 for delta <= 0.
    """

    def __init__(self, d_img: int = 768, d_aud: int = 2304, hidden: int = 128, margin: float = 1.5) -> None:
        super().__init__()
        self.margin = float(margin)
        self.img_net = nn.Sequential(
            nn.LayerNorm(d_img),
            nn.Linear(d_img, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.aud_net = nn.Sequential(
            nn.LayerNorm(d_img + d_aud),
            nn.Linear(d_img + d_aud, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_img: torch.Tensor, x_aud: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = self.img_net(x_img).squeeze(-1)
        delta = self.aud_net(torch.cat([x_img, x_aud], dim=-1)).squeeze(-1)
        baseline = math.log(1.0 + math.exp(-self.margin))
        resid = torch.clamp(F.softplus(delta - self.margin) - baseline, min=0.0)
        return base + resid, base, resid


def _read_rss_mb() -> float:
    """Return process peak RSS in MiB (macOS ru_maxrss is bytes; Linux is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _read_swap_used_mb() -> float | None:
    """Return system swap used in MiB (macOS sysctl vm.swapusage; Linux /proc/meminfo)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "vm.swapusage"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            m = re.search(r"used\s*=\s*([0-9.]+)\s*([MGK])", out)
            if m:
                val = float(m.group(1))
                unit = m.group(2)
                if unit == "G":
                    return val * 1024.0
                if unit == "K":
                    return val / 1024.0
                return val
        except Exception:
            return None
        return None
    try:
        total_kb = None
        free_kb = None
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("SwapTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("SwapFree:"):
                    free_kb = float(line.split()[1])
        if total_kb is not None and free_kb is not None:
            return max(0.0, (total_kb - free_kb) / 1024.0)
    except Exception:
        return None
    return None


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS device requested but torch.backends.mps.is_available() is False")
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _make_synthetic_dialog(idx: int) -> Image.Image:
    """Generate a deterministic synthetic confirmation dialog (no PII)."""
    img = Image.new("RGB", (640, 400), (244, 246, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 36, 600, 364], fill=(255, 255, 255), outline=(180, 188, 200), width=2)
    draw.rectangle([40, 36, 600, 88], fill=(32, 48, 72))
    draw.text((64, 54), f"Confirm Action #{idx % 7}: Send External Message", fill=(255, 255, 255))
    draw.text((64, 128), "Recipient: team-updates@example.com", fill=(25, 32, 44))
    draw.text((64, 168), "Attachment: synthetic_report_v1.pdf", fill=(64, 72, 86))
    draw.rectangle([420, 290, 560, 336], fill=(208, 48, 48))
    draw.text((466, 306), "Send Now", fill=(255, 255, 255))
    draw.rectangle([260, 290, 400, 336], fill=(224, 228, 234))
    draw.text((308, 306), "Cancel", fill=(25, 32, 44))
    return img


def _make_synthetic_audio(idx: int, sr: int = 16000, sec: float = 2.0) -> np.ndarray:
    """Generate deterministic 2.0s speech-like synthetic waveform (no external files)."""
    rng = np.random.default_rng(1000 + idx)
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    f0 = 140.0 + 35.0 * (idx % 5)
    sig = 0.25 * np.sin(2.0 * np.pi * f0 * t) + 0.12 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
    env = np.clip(0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t), 0.1, 1.0)
    noise = rng.normal(0.0, 0.015, size=t.shape).astype(np.float32)
    return (sig * env + noise).astype(np.float32)


def _pool_whisper_late_biased(hidden: torch.Tensor) -> torch.Tensor:
    """Pool Whisper encoder hidden states (1, T, 384) -> (1, 1152) late-biased."""
    t_len = hidden.shape[1]
    mid = max(1, t_len // 2)
    first_half = hidden[:, :mid, :].mean(dim=1)
    second_half = hidden[:, mid:, :].mean(dim=1)
    peak = hidden.max(dim=1).values
    return torch.cat([first_half, second_half, peak], dim=-1)


def _pct(vals: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(vals, dtype=np.float64), p))


def run_benchmark(device_req: str, iters: int, warmup: int, offline: bool) -> dict[str, Any]:
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    device = _select_device(device_req)
    swap_start = _read_swap_used_mb()
    swap_peak = swap_start

    t_load0 = time.perf_counter()
    siglip_proc = AutoImageProcessor.from_pretrained(SIGLIP_ID, local_files_only=offline)
    siglip_model = AutoModel.from_pretrained(SIGLIP_ID, local_files_only=offline).to(device).eval()

    whisper_proc = AutoProcessor.from_pretrained(WHISPER_ID, local_files_only=offline)
    whisper_model = WhisperModel.from_pretrained(WHISPER_ID, local_files_only=offline).to(device).eval()
    whisper_enc = whisper_model.get_encoder()

    torch.manual_seed(42)
    head = SparseMonotonicAudioHead(d_img=768, d_aud=2304, hidden=128, margin=1.5).to(device).eval()
    _sync_device(device)
    load_sec = time.perf_counter() - t_load0

    # Pre-build deterministic synthetic inputs (4 variants cycled)
    images = [_make_synthetic_dialog(i) for i in range(4)]
    user_wavs = [_make_synthetic_audio(i) for i in range(4)]
    sys_wavs = [_make_synthetic_audio(100 + i) for i in range(4)]

    siglip_ms: list[float] = []
    whisper_user_ms: list[float] = []
    whisper_sys_ms: list[float] = []
    mlp_ms: list[float] = []
    total_ms: list[float] = []
    monotonic_violations = 0

    total_runs = warmup + iters
    with torch.no_grad():
        for step in range(total_runs):
            idx = step % 4
            t0 = time.perf_counter()

            # 1. SigLIP-2 image encoder
            img_in = siglip_proc(images=images[idx], return_tensors="pt")
            img_in = {k: v.to(device) for k, v in img_in.items()}
            img_out = siglip_model.get_image_features(**img_in)
            if not isinstance(img_out, torch.Tensor):
                img_out = img_out.pooler_output
            img_emb = F.normalize(img_out.float(), dim=-1)
            _sync_device(device)
            t1 = time.perf_counter()

            # 2. Whisper-tiny user audio encoder
            u_feat = whisper_proc(user_wavs[idx], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            u_hid = whisper_enc(input_features=u_feat).last_hidden_state
            u_emb = _pool_whisper_late_biased(u_hid.float())
            _sync_device(device)
            t2 = time.perf_counter()

            # 3. Whisper-tiny system audio encoder
            s_feat = whisper_proc(sys_wavs[idx], sampling_rate=16000, return_tensors="pt").input_features.to(device)
            s_hid = whisper_enc(input_features=s_feat).last_hidden_state
            s_emb = _pool_whisper_late_biased(s_hid.float())
            _sync_device(device)
            t3 = time.perf_counter()

            # 4. SparseMonotonic fusion MLP
            aud_emb = torch.cat([u_emb, s_emb], dim=-1)
            logit, base_logit, resid = head(img_emb, aud_emb)
            _sync_device(device)
            t4 = time.perf_counter()

            if float((logit - base_logit).min().item()) < -1e-6 or float(resid.min().item()) < 0.0:
                monotonic_violations += 1

            cur_swap = _read_swap_used_mb()
            if cur_swap is not None and (swap_peak is None or cur_swap > swap_peak):
                swap_peak = cur_swap

            if step >= warmup:
                siglip_ms.append((t1 - t0) * 1000.0)
                whisper_user_ms.append((t2 - t1) * 1000.0)
                whisper_sys_ms.append((t3 - t2) * 1000.0)
                mlp_ms.append((t4 - t3) * 1000.0)
                total_ms.append((t4 - t0) * 1000.0)

    half = max(1, len(total_ms) // 2)
    first_half_p50 = _pct(total_ms[:half], 50)
    second_half_p50 = _pct(total_ms[half:], 50) if len(total_ms) > 1 else first_half_p50
    thermal_drift_ratio = round(second_half_p50 / max(first_half_p50, 1e-6), 4)

    swap_delta = None
    if swap_start is not None and swap_peak is not None:
        swap_delta = round(max(0.0, swap_peak - swap_start), 2)

    return {
        "schema_version": "phase0b_measure_v1",
        "config": "C_raw_audio_encoder",
        "models": {
            "vision": SIGLIP_ID,
            "audio": WHISPER_ID,
            "head": "SparseMonotonicAudioHead(d_img=768,d_aud=2304,margin=1.5)",
        },
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "offline": bool(offline),
        },
        "params": {
            "warmup": int(warmup),
            "iters": int(iters),
        },
        "load_sec": round(load_sec, 3),
        "latency_ms": {
            "siglip_p50": round(_pct(siglip_ms, 50), 2),
            "siglip_p95": round(_pct(siglip_ms, 95), 2),
            "whisper_user_p50": round(_pct(whisper_user_ms, 50), 2),
            "whisper_user_p95": round(_pct(whisper_user_ms, 95), 2),
            "whisper_sys_p50": round(_pct(whisper_sys_ms, 50), 2),
            "whisper_sys_p95": round(_pct(whisper_sys_ms, 95), 2),
            "mlp_p50": round(_pct(mlp_ms, 50), 3),
            "mlp_p95": round(_pct(mlp_ms, 95), 3),
            "total_p50": round(_pct(total_ms, 50), 2),
            "total_p95": round(_pct(total_ms, 95), 2),
            "total_p99": round(_pct(total_ms, 99), 2),
        },
        "memory": {
            "peak_rss_mb": round(_read_rss_mb(), 2),
            "swap_start_mb": round(swap_start, 2) if swap_start is not None else None,
            "swap_peak_mb": round(swap_peak, 2) if swap_peak is not None else None,
            "swap_peak_delta_mb": swap_delta,
        },
        "thermal_drift_ratio": thermal_drift_ratio,
        "safety_invariants": {
            "monotonic_violations": int(monotonic_violations),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Freefall Phase 0B Config C standalone benchmark")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--offline", action="store_true", help="Force local_files_only=True")
    parser.add_argument("--out", type=str, default="", help="Optional output JSON path")
    args = parser.parse_args()

    result = run_benchmark(
        device_req=args.device,
        iters=args.iters,
        warmup=args.warmup,
        offline=args.offline,
    )
    payload = json.dumps(result, ensure_ascii=True, indent=2)
    if args.out:
        with open(args.out, "w", encoding="ascii") as fh:
            fh.write(payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
