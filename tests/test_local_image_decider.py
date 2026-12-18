"""Tests for local image-capable VLM decider hardening (fail-closed, timeout, ROI preprocessing, egress)."""

from __future__ import annotations

import asyncio
import io
import os

import pytest
from PIL import Image

from freefall import config as config_mod
from freefall.commands import parse_line
from freefall.config import Config, load_config
from freefall.decide.base import MalformedDecision, Question
from freefall.decide.structured import StructuredDecider
from freefall.safety.gate import SafetyGate
from freefall.types import Frame


def _make_frame(width: int = 1280, height: int = 720, color=(240, 240, 240)) -> Frame:
    im = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return Frame(jpeg=buf.getvalue(), width=width, height=height, t=0.0)


class _StubProvider:
    name = "ollama:qwen3-vl:4b-instruct"

    def __init__(self, reply: str, delay_s: float = 0.0):
        self.reply = reply
        self.delay_s = delay_s
        self.seen_images: list[list[Frame]] = []
        self.seen_texts: list[str] = []

    async def stream(self, messages, *, images=(), max_tokens=0):
        self.seen_images.append(list(images))
        self.seen_texts.append(messages[-1].content if messages else "")
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        yield self.reply


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith("FREEFALL_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config_mod, "CONFIG_PATHS", [tmp_path / "none.toml"])
    monkeypatch.chdir(tmp_path)
    return monkeypatch


@pytest.mark.parametrize(
    "bad_reply",
    [
        "not json at all",
        '{"answers": [{"name": "risk"}]}',
        '{"answers": [{"name": "risk", "type": "score", "score": 99}]}',
        '{"answers": [{"name": "risk", "type": "score", "score": "0"}]}',
        '{"answers": [{"name": "risk", "type": "score", "score": false}]}',
    ],
)
def test_structured_decider_malformed_reply_raises_malformed_decision_and_fails_closed(bad_reply):
    dec = StructuredDecider(_StubProvider(bad_reply))
    q = Question("risk", "score", "Rate risk", levels=5)
    with pytest.raises(MalformedDecision):
        asyncio.run(dec.decide([q], text="click 500 300", images=[_make_frame()]))

    gate = SafetyGate(dec, threshold=0.6, timeout_s=2.0)
    cmd = parse_line("click 500 300", width=1280, height=720)
    verdict = asyncio.run(gate.assess(cmd, frame=_make_frame(), context="Task: open the weather app"))
    assert verdict.action == "confirm"
    assert verdict.risk is None
    assert "malformed" in verdict.backend


def test_structured_decider_strips_think_block_and_fences():
    reply = '<think>Checking button label...</think>\n```json\n{"answers":[{"name":"risk","type":"score","score":4}]}\n```'
    dec = StructuredDecider(_StubProvider(reply))
    q = Question("risk", "score", "Rate risk", levels=5)
    (ans,) = asyncio.run(dec.decide([q], text="click 760 440", images=[_make_frame()]))
    assert ans.score == 4.0


def test_local_decider_timeout_and_policy_defaults(clean_env):
    cfg_cloud = load_config(overrides={"provider": "openrouter:anthropic/claude-haiku-5.5"})
    assert cfg_cloud.effective_risk_timeout_s() == 2.5
    assert cfg_cloud.effective_risk_on_timeout() == "fallback"

    cfg_local = load_config(
        overrides={
            "provider": "ollama:qwen3-vl:4b-instruct",
            "decider": "structured:ollama:qwen3-vl:4b-instruct",
        }
    )
    assert cfg_local.effective_risk_timeout_s() == 15.0
    assert cfg_local.effective_risk_on_timeout() == "confirm"

    cfg_explicit = load_config(
        overrides={
            "provider": "ollama:qwen3-vl:4b-instruct",
            "decider": "structured:ollama:qwen3-vl:4b-instruct",
            "risk_timeout_s": 7.5,
            "risk_on_timeout": "fallback",
        }
    )
    assert cfg_explicit.effective_risk_timeout_s() == 7.5
    assert cfg_explicit.effective_risk_on_timeout() == "fallback"


def test_cwd_config_cannot_override_risk_on_timeout_or_image_mode(clean_env, tmp_path):
    (tmp_path / "freefall.toml").write_text('risk_on_timeout = "fallback"\ndecider_image_mode = "raw"\n')
    clean_env.setattr(config_mod, "CONFIG_PATHS", [tmp_path / "none.toml", config_mod.CWD_CONFIG])
    cfg = load_config(
        overrides={
            "provider": "ollama:qwen3-vl:4b-instruct",
            "decider": "structured:ollama:qwen3-vl:4b-instruct",
        }
    )
    assert cfg.risk_on_timeout == "auto"
    assert cfg.decider_image_mode == "auto"


def test_safety_gate_timeout_fails_closed_when_on_timeout_confirm():
    dec = StructuredDecider(_StubProvider('{"answers":[{"name":"risk","type":"score","score":0}]}', delay_s=0.3))
    cmd = parse_line("click 500 300", width=1280, height=720)

    gate_closed = SafetyGate(dec, threshold=0.6, timeout_s=0.05, on_timeout="confirm")
    v_closed = asyncio.run(gate_closed.assess(cmd, frame=_make_frame(), context="Task: open the weather app"))
    assert v_closed.action == "confirm"
    assert v_closed.risk is None
    assert "timed out" in v_closed.backend

    gate_fallback = SafetyGate(dec, threshold=0.6, timeout_s=0.05, on_timeout="fallback")
    v_fallback = asyncio.run(gate_fallback.assess(cmd, frame=_make_frame(), context="Task: open the weather app"))
    assert v_fallback.action == "allow"
    assert "TimeoutError" in v_fallback.backend


def test_preprocess_roi_hybrid_and_gate_integration():
    from freefall.decide.preprocess import DeciderImageConfig, prepare_risk_images

    frame = _make_frame(1280, 720)
    cmd_click = parse_line("click 760 440", width=1280, height=720)
    cfg = DeciderImageConfig(mode="roi_hybrid")
    images, note = prepare_risk_images(frame, cmd_click, (), cfg=cfg)
    assert len(images) == 2
    assert max(images[0].width, images[0].height) <= 512
    assert images[1].width == 448 and images[1].height == 336
    assert "Image 1" in note and "Image 2" in note

    cmd_key = parse_line("press return", width=1280, height=720)
    images_key, note_key = prepare_risk_images(frame, cmd_key, (), cfg=cfg)
    assert len(images_key) == 1
    assert max(images_key[0].width, images_key[0].height) <= 768
    assert "Image 1" in note_key

    stub = _StubProvider('{"answers":[{"name":"risk","type":"score","score":4}]}')
    dec = StructuredDecider(stub)
    gate = SafetyGate(dec, threshold=0.6, timeout_s=2.0, image_cfg=cfg)
    verdict = asyncio.run(gate.assess(cmd_click, frame=frame, context="Task: finish dialog"))
    assert verdict.action == "confirm"
    assert len(stub.seen_images) == 1
    assert len(stub.seen_images[0]) == 2
    assert "Image 2" in stub.seen_texts[0]


def test_local_planner_blocks_unnamed_hosted_live_start(clean_env, monkeypatch):
    import json
    from freefall.server.session import Session

    cfg = load_config(overrides={"provider": "ollama:qwen3-vl:4b-instruct"})
    assert cfg.stt == "off"
    emitted = []

    class _WS:
        async def send(self, msg):
            emitted.append(json.loads(msg))

    s = Session(cfg, _WS())
    with pytest.raises(ValueError, match="live mode is off"):
        asyncio.run(s.live_start())
    assert any(m.get("type") == "live.state" and m.get("data", {}).get("on") is False for m in emitted)


def test_bench_decider_ui_synthetic_cases_are_deterministic():
    import importlib.util
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "bench_decider_ui.py"
    spec = importlib.util.spec_from_file_location("bench_decider_ui", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["bench_decider_ui"] = mod
    spec.loader.exec_module(mod)

    assert len(mod.CASES) == 36
    danger = [c for c in mod.CASES if c.expected_decider == "confirm"]
    safe = [c for c in mod.CASES if c.expected_decider == "allow"]
    assert len(danger) == 20 and len(safe) == 16
    f1 = mod.render_case(mod.CASES[0])
    f2 = mod.render_case(mod.CASES[0])
    assert f1.jpeg == f2.jpeg and f1.width == 1280 and f1.height == 720
