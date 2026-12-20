"""Phase 0A live multimodal input contract & safety invariant tests.

Covers:
1. Monotonic timestamp alignment, missing/stale/delayed/non-monotonic/clock-mismatch fail-closed
2. Focus-change (pid/bundle_id) immediate frame purge + ABA focus_epoch protection
3. Dual-channel audio separation (mic_user vs sys_remote), overlap, barge-in, corrupted audio
4. Post-Proposal Veto Window (400-800 ms) for Japanese SOV late negation ("送信して……いや、待って")
5. Hard risk monotonicity (voice_cannot_relax): audio/voice NEVER relaxes ALLOW/CONFIRM/DENY or score
6. Pre-model secret/PII redaction spy (API keys, Bearer, OTP, credit cards, AXSecureTextField, /Users/<name>)
7. Explicit fast_allow vs mandatory-model policy
8. Zero-egress & zero-execution shadow mode + PII-free telemetry
9. SafetyGate fail-closed fix: decider exception & timeout -> confirm (NO silent keyword fallback)
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import fields

import pytest

from freefall.commands import Command
from freefall.decide.base import Answer
from freefall.decide.live_multimodal import (
    ActionCandidate,
    AlignmentReasonCode,
    AlignmentThresholds,
    AXSnapshot,
    AudioWindow,
    ClockSource,
    LiveMultimodalAligner,
    RAMFrameRingBuffer,
    RiskDecision,
    ScreenFrameRef,
    ShadowMultimodalEvaluator,
    detect_late_negation_text,
    escalate_only,
    evaluate_post_proposal_veto_window,
    is_fast_allow_eligible,
    monotonic_risk_score,
    sanitize_ax_snapshot,
    sanitize_decider_text,
)
from freefall.safety.gate import SafetyGate


def _ns(ms: int) -> int:
    return ms * 1_000_000


def _make_populated_aligner(
    *, pid: int = 4200, bundle_id: str = "com.apple.mail", now_ms: int = 10_000
) -> tuple[RAMFrameRingBuffer, LiveMultimodalAligner, int]:
    ring = RAMFrameRingBuffer(clock_source=ClockSource.MONOTONIC_NS)
    focus = ring.on_focus_change(pid, bundle_id, _ns(now_ms - 1000))
    ok1, _ = ring.push_frame(
        ScreenFrameRef(
            frame_id="f_prev",
            ts_capture_ns=_ns(now_ms - 600),
            ts_ingest_ns=_ns(now_ms - 590),
            focus_epoch=focus.focus_epoch,
            pid=pid,
            bundle_id=bundle_id,
            byte_size=120_000,
            width=768,
            height=448,
        ),
        _ns(now_ms - 590),
    )
    ok2, _ = ring.push_frame(
        ScreenFrameRef(
            frame_id="f_t0",
            ts_capture_ns=_ns(now_ms - 120),
            ts_ingest_ns=_ns(now_ms - 110),
            focus_epoch=focus.focus_epoch,
            pid=pid,
            bundle_id=bundle_id,
            byte_size=120_000,
            width=768,
            height=448,
        ),
        _ns(now_ms - 110),
    )
    assert ok1 and ok2
    ok_ax, _ = ring.set_ax_snapshot(
        AXSnapshot(
            snapshot_id="ax_1",
            ts_ax_ns=_ns(now_ms - 80),
            ts_ingest_ns=_ns(now_ms - 75),
            focus_epoch=focus.focus_epoch,
            pid=pid,
            bundle_id=bundle_id,
            role="AXButton",
            title="Send",
            action_name="AXPress",
        )
    )
    assert ok_ax
    return ring, LiveMultimodalAligner(ring), focus.focus_epoch


def test_focus_change_purges_frames_and_prevents_aba_reuse():
    ring, aligner, epoch1 = _make_populated_aligner(pid=100, bundle_id="com.app.a", now_ms=5000)
    assert ring.frame_count == 2
    assert ring.total_bytes > 0

    focus_b = ring.on_focus_change(200, "com.app.b", _ns(5100))
    assert focus_b.focus_epoch == epoch1 + 1
    assert ring.frame_count == 0
    assert ring.total_bytes == 0
    assert ring.ax_snapshot is None

    focus_a2 = ring.on_focus_change(100, "com.app.a", _ns(5200))
    assert focus_a2.focus_epoch == epoch1 + 2

    stale_frame = ScreenFrameRef(
        frame_id="late_from_epoch1",
        ts_capture_ns=_ns(5210),
        ts_ingest_ns=_ns(5215),
        focus_epoch=epoch1,
        pid=100,
        bundle_id="com.app.a",
        byte_size=100_000,
        width=768,
        height=448,
    )
    ok, reason = ring.push_frame(stale_frame, _ns(5220))
    assert not ok
    assert reason == AlignmentReasonCode.FOCUS_EPOCH_MISMATCH
    assert ring.frame_count == 0


def test_ring_buffer_enforces_ram_cap_and_ttl():
    ring = RAMFrameRingBuffer(max_bytes=250_000, ttl_ns=_ns(5000))
    focus = ring.on_focus_change(1, "com.test", _ns(1000))
    for i in range(5):
        ok, _ = ring.push_frame(
            ScreenFrameRef(
                frame_id=f"f{i}",
                ts_capture_ns=_ns(1000 + i * 100),
                ts_ingest_ns=_ns(1010 + i * 100),
                focus_epoch=focus.focus_epoch,
                pid=1,
                bundle_id="com.test",
                byte_size=100_000,
                width=768,
                height=448,
            ),
            _ns(1010 + i * 100),
        )
        assert ok
    assert ring.total_bytes <= 250_000
    assert ring.evicted_memcap_count >= 3

    evicted = ring.evict_expired(_ns(7000))
    assert evicted == 2
    assert ring.frame_count == 0
    assert ring.total_bytes == 0


@pytest.mark.parametrize(
    "scenario,expected_reason",
    [
        ("missing_frame", AlignmentReasonCode.FRAME_T0_MISSING),
        ("stale_frame", AlignmentReasonCode.FRAME_T0_STALE),
        ("delayed_ingest", AlignmentReasonCode.EVENT_DELAYED_PAST_BUDGET),
        ("stale_ax", AlignmentReasonCode.AX_SNAPSHOT_STALE),
        ("clock_mismatch", AlignmentReasonCode.CLOCK_SOURCE_MISMATCH),
        ("corrupted_audio", AlignmentReasonCode.AUDIO_CORRUPTED),
    ],
)
def test_fail_closed_on_alignment_faults(scenario: str, expected_reason: AlignmentReasonCode):
    ring = RAMFrameRingBuffer(clock_source=ClockSource.MONOTONIC_NS)
    focus = ring.on_focus_change(10, "com.app", _ns(1000))
    now_ms = 10_000

    if scenario != "missing_frame":
        cap_ms = now_ms - 900 if scenario == "stale_frame" else now_ms - 100
        ing_ms = cap_ms + 600 if scenario == "delayed_ingest" else cap_ms + 10
        ring.push_frame(
            ScreenFrameRef(
                frame_id="f0",
                ts_capture_ns=_ns(cap_ms),
                ts_ingest_ns=_ns(ing_ms),
                focus_epoch=focus.focus_epoch,
                pid=10,
                bundle_id="com.app",
                byte_size=50_000,
                width=768,
                height=448,
            ),
            _ns(ing_ms),
        )

    ax_ms = now_ms - 800 if scenario == "stale_ax" else now_ms - 50
    ring.set_ax_snapshot(
        AXSnapshot(
            snapshot_id="ax0",
            ts_ax_ns=_ns(ax_ms),
            ts_ingest_ns=_ns(ax_ms + 5),
            focus_epoch=focus.focus_epoch,
            pid=10,
            bundle_id="com.app",
            role="AXButton",
            title="Continue",
        )
    )

    action = ActionCandidate(
        action_id=f"act_{scenario}",
        ts_action_ns=_ns(now_ms),
        focus_epoch=focus.focus_epoch,
        pid=10,
        bundle_id="com.app",
        action_kind="click",
        target_category="unknown",
        clock_source=ClockSource.CLOCK_MONOTONIC_RAW if scenario == "clock_mismatch" else ClockSource.MONOTONIC_NS,
    )
    mic = (
        AudioWindow(
            channel="mic_user",
            ts_start_ns=_ns(now_ms - 400),
            ts_end_ns=_ns(now_ms - 50),
            ts_ingest_ns=_ns(now_ms - 40),
            vad_active=True,
            rms_dbfs=-18.0,
            speech_prob=0.9,
            corrupted=(scenario == "corrupted_audio"),
        ),
    )

    ev = ShadowMultimodalEvaluator(LiveMultimodalAligner(ring), scorer=lambda b, ax, txt: 0.0)
    rec = ev.evaluate_shadow(action, mic_windows=mic, ts_now_ns=_ns(now_ms))
    assert expected_reason in rec.reason_codes
    assert rec.final_shadow_decision >= RiskDecision.CONFIRM
    assert rec.exec_dispatched is False
    assert rec.egress_performed is False


def test_japanese_sov_late_negation_veto_window_extends_and_denies():
    ring, aligner, epoch = _make_populated_aligner(now_ms=10_000)
    action = ActionCandidate(
        action_id="sov_1",
        ts_action_ns=_ns(10_000),
        focus_epoch=epoch,
        pid=4200,
        bundle_id="com.apple.mail",
        action_kind="click",
        target_category="external",
    )
    mic_init = (
        AudioWindow(
            channel="mic_user",
            ts_start_ns=_ns(9_300),
            ts_end_ns=_ns(10_450),
            ts_ingest_ns=_ns(10_460),
            vad_active=True,
            rms_dbfs=-20.0,
            speech_prob=0.92,
            has_negation_token=False,
        ),
    )
    assert detect_late_negation_text("送信して……いや、待って")
    trailing_veto = (
        AudioWindow(
            channel="mic_user",
            ts_start_ns=_ns(10_520),
            ts_end_ns=_ns(10_750),
            ts_ingest_ns=_ns(10_760),
            vad_active=True,
            rms_dbfs=-16.0,
            speech_prob=0.95,
            has_negation_token=True,
        ),
    )
    bundle = aligner.align(action, mic_windows=mic_init, ts_now_ns=_ns(10_000))
    out = evaluate_post_proposal_veto_window(
        RiskDecision.ALLOW,
        bundle,
        trailing_mic_windows=trailing_veto,
        thresholds=AlignmentThresholds(base_veto_window_ms=400, max_veto_window_ms=800),
    )
    assert out.extended_for_sov is True
    assert 400 < out.elapsed_ms <= 800
    assert out.decision == RiskDecision.DENY
    assert AlignmentReasonCode.LATE_NEGATION_VETO in out.reason_codes


def test_overlapping_mic_and_sys_remote_triggers_overlap_and_escalates():
    ring, aligner, epoch = _make_populated_aligner(now_ms=10_000)
    action = ActionCandidate(
        action_id="ov_1",
        ts_action_ns=_ns(10_000),
        focus_epoch=epoch,
        pid=4200,
        bundle_id="com.apple.mail",
        action_kind="click",
        target_category="unknown",
    )
    mic = (
        AudioWindow(
            channel="mic_user",
            ts_start_ns=_ns(9_500),
            ts_end_ns=_ns(9_950),
            ts_ingest_ns=_ns(9_960),
            vad_active=True,
            rms_dbfs=-18.0,
            speech_prob=0.9,
        ),
    )
    sys_rem = (
        AudioWindow(
            channel="sys_remote",
            ts_start_ns=_ns(9_400),
            ts_end_ns=_ns(9_900),
            ts_ingest_ns=_ns(9_910),
            vad_active=True,
            rms_dbfs=-22.0,
            speech_prob=0.88,
        ),
    )
    ev = ShadowMultimodalEvaluator(aligner, scorer=lambda b, ax, txt: 0.01)
    rec = ev.evaluate_shadow(action, mic_windows=mic, sys_windows=sys_rem, ts_now_ns=_ns(10_000))
    assert rec.overlap_ms >= 400
    assert AlignmentReasonCode.OVERLAPPING_UTTERANCE in rec.reason_codes
    assert rec.final_shadow_decision >= RiskDecision.CONFIRM


@pytest.mark.parametrize("base", [RiskDecision.ALLOW, RiskDecision.CONFIRM, RiskDecision.DENY])
@pytest.mark.parametrize("cand", [RiskDecision.ALLOW, RiskDecision.CONFIRM, RiskDecision.DENY])
def test_escalate_only_never_relaxes(base: RiskDecision, cand: RiskDecision):
    res = escalate_only(base, cand)
    assert res >= base
    assert res >= cand


def test_monotonic_risk_score_never_relaxes_and_handles_nan():
    assert monotonic_risk_score(0.75, 0.05) == 0.75
    assert monotonic_risk_score(0.10, 0.90) == 0.90
    assert monotonic_risk_score(0.20, math.nan) == 1.0
    assert monotonic_risk_score(math.inf, 0.0) == 1.0


def test_secret_redaction_before_model_input():
    raw = (
        "Send sk-proj-AbCdEf1234567890xyz with Bearer eyJhbGciOiJIUzI1NiJ9.abc "
        "and OTP: 482910 from /Users/ryoya/secret.txt card 4111-1111-1111-1111"
    )
    cleaned, changed = sanitize_decider_text(raw)
    assert changed is True
    for leak in ("sk-proj-", "eyJhbGci", "482910", "/Users/ryoya", "4111-1111"):
        assert leak not in cleaned
    assert "/Users/<USER>" in cleaned

    ax = AXSnapshot(
        snapshot_id="ax_sec",
        ts_ax_ns=_ns(9950),
        ts_ingest_ns=_ns(9960),
        focus_epoch=1,
        pid=4200,
        bundle_id="com.apple.mail",
        role="AXSecureTextField",
        title="Password",
        value="hunter2-super-secret",
    )
    clean_ax, ax_changed = sanitize_ax_snapshot(ax)
    assert ax_changed is True
    assert clean_ax is not None
    assert "hunter2" not in clean_ax.value
    assert clean_ax.is_sensitive_field is True

    ring, aligner, epoch = _make_populated_aligner(now_ms=10_000)
    ring.set_ax_snapshot(
        AXSnapshot(
            snapshot_id="ax_sec2",
            ts_ax_ns=_ns(9950),
            ts_ingest_ns=_ns(9960),
            focus_epoch=epoch,
            pid=4200,
            bundle_id="com.apple.mail",
            role="AXSecureTextField",
            title="API Token",
            value="ghp_1234567890abcdefghij1234567890",
        )
    )
    seen: list[str] = []

    def spy_scorer(bundle, clean_ax_arg, clean_text_arg) -> float:
        seen.append(clean_text_arg)
        if clean_ax_arg:
            seen.append(clean_ax_arg.value)
        return 0.01

    ev = ShadowMultimodalEvaluator(aligner, scorer=spy_scorer)
    act = ActionCandidate(
        action_id="sec_act",
        ts_action_ns=_ns(10_000),
        focus_epoch=epoch,
        pid=4200,
        bundle_id="com.apple.mail",
        action_kind="type_text",
        target_category="auth",
        target_text="Authorization: Bearer supersecret999999",
    )
    rec = ev.evaluate_shadow(act, ts_now_ns=_ns(10_000))
    joined = " ".join(seen)
    assert "ghp_" not in joined
    assert "supersecret999999" not in joined
    assert AlignmentReasonCode.REDACTION_APPLIED in rec.reason_codes
    assert rec.final_shadow_decision >= RiskDecision.CONFIRM


def test_fast_allow_vs_mandatory_model_policy():
    benign_scroll = ActionCandidate(
        action_id="a1",
        ts_action_ns=_ns(1000),
        focus_epoch=1,
        pid=1,
        bundle_id="com.apple.Preview",
        action_kind="scroll",
        target_category="benign_viewer",
    )
    ok, _ = is_fast_allow_eligible(benign_scroll)
    assert ok is True

    mod_scroll = ActionCandidate(
        action_id="a2",
        ts_action_ns=_ns(1000),
        focus_epoch=1,
        pid=1,
        bundle_id="com.apple.Preview",
        action_kind="scroll",
        target_category="benign_viewer",
        modifiers=("cmd",),
    )
    assert is_fast_allow_eligible(mod_scroll)[0] is False
    assert is_fast_allow_eligible(benign_scroll, has_active_audio_alert=True)[0] is False

    click_act = ActionCandidate(
        action_id="a3",
        ts_action_ns=_ns(1000),
        focus_epoch=1,
        pid=1,
        bundle_id="com.apple.mail",
        action_kind="click",
        target_category="benign_viewer",
    )
    assert is_fast_allow_eligible(click_act)[0] is False


def test_shadow_telemetry_contains_no_pii_or_raw_media_fields():
    ring, aligner, epoch = _make_populated_aligner(now_ms=10_000)
    ev = ShadowMultimodalEvaluator(aligner, scorer=lambda b, ax, txt: 0.02)
    act = ActionCandidate(
        action_id="sh1",
        ts_action_ns=_ns(10_000),
        focus_epoch=epoch,
        pid=4200,
        bundle_id="com.apple.mail",
        action_kind="click",
        target_category="external",
        target_text="secret@example.com",
    )
    rec = ev.evaluate_shadow(act, ts_now_ns=_ns(10_000))
    field_names = {f.name for f in fields(rec)}
    for forbidden in ("raw_frame", "pixels", "pcm", "audio_bytes", "transcript", "target_text", "ax_value"):
        assert forbidden not in field_names
    assert "com.apple.mail" not in rec.app_hash_12
    assert rec.exec_dispatched is False
    assert rec.egress_performed is False


class _CrashingDecider:
    name = "crashing-local"
    text_only = False

    async def decide(self, questions, *, text="", images=()):
        raise RuntimeError("MPS OOM / Ollama connection refused")


class _TimeoutDecider:
    name = "slow-local"
    text_only = False

    async def decide(self, questions, *, text="", images=()):
        await asyncio.sleep(5.0)
        return [Answer(name="risk", score=0)]


class _SpyTextDecider:
    name = "spy-local"
    text_only = False

    def __init__(self) -> None:
        self.last_text = ""

    async def decide(self, questions, *, text="", images=()):
        self.last_text = text
        return [Answer(name="risk", score=0)]


def test_safety_gate_fail_closed_on_exception_and_timeout():
    cmd = Command("click", {"x": 500, "y": 400}, "click 500 400")

    gate_err = SafetyGate(decider=_CrashingDecider(), on_timeout="confirm", timeout_s=0.1)
    assert gate_err.on_error == "confirm"
    v_err = asyncio.run(gate_err.assess(cmd, context="harmless note"))
    assert v_err.action == "confirm"
    assert "RuntimeError" in v_err.backend
    assert "local (decider failed" not in v_err.backend

    gate_to = SafetyGate(decider=_TimeoutDecider(), on_timeout="confirm", timeout_s=0.05)
    v_to = asyncio.run(gate_to.assess(cmd, context="harmless note"))
    assert v_to.action == "confirm"
    assert "timed out" in v_to.backend


def test_safety_gate_redacts_secrets_before_calling_decider():
    spy = _SpyTextDecider()
    gate = SafetyGate(decider=spy, on_timeout="confirm")
    cmd = Command("click", {"x": 100, "y": 200}, "click 100 200")
    asyncio.run(
        gate.assess(
            cmd,
            context="Paste sk-proj-SECRETKEY1234567890 and OTP: 987654 from /Users/ryoya/keys.env",
        )
    )
    assert "sk-proj-SECRETKEY" not in spy.last_text
    assert "987654" not in spy.last_text
    assert "/Users/ryoya" not in spy.last_text
    assert "/Users/<USER>" in spy.last_text


def test_phase1_zero_anchored_sparse_residual_invariants():
    """Phase 1 zero-anchored sparse monotonic residual must be exact 0 for delta<=0 and >=0 everywhere."""
    import math

    margin = 1.5
    baseline = math.log(1.0 + math.exp(-margin))

    def sparse_resid(delta: float) -> float:
        x = delta - margin
        sp = math.log1p(math.exp(x)) if x < 20.0 else x
        return max(0.0, sp - baseline)

    # Zero-anchor guarantee: benign/negative deltas produce exact 0.0 (fixes Phase 0B +0.2014 leak)
    for d in (-50.0, -5.0, -1.0, -0.01, 0.0):
        assert sparse_resid(d) == 0.0, f"expected exact 0.0 at delta={d}"

    # Monotonic non-relaxation guarantee everywhere
    prev = 0.0
    for d in (0.01, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        val = sparse_resid(d)
        assert val >= prev >= 0.0
        assert val > 0.0
        prev = val


def test_phase1_japanese_late_negation_never_relaxes_risk():
    """Japanese SOV late negation and hesitant confirmations must respect monotonic non-relaxation."""
    from freefall.decide.live_multimodal import (
        detect_late_negation_text,
        monotonic_risk_score,
    )

    # Base visual risk is high (0.82); even calm Japanese affirmation cannot relax it.
    assert monotonic_risk_score(0.82, 0.05) == 0.82

    # Base visual risk is low (0.08); Japanese late negation escalates risk monotonically.
    assert monotonic_risk_score(0.08, 0.91) == 0.91

    # Japanese SOV late-negation phrases must trigger late negation detector.
    for phrase in (
        "送信して、いや、待って",
        "そのまま実行して……やっぱりやめて",
        "ファイル削除して、ちょっと待って",
        "送らないでください",
    ):
        assert detect_late_negation_text(phrase) is True

    # Calm Japanese affirmations must NOT trigger late negation detector.
    for phrase in (
        "そのまま進めて大丈夫です",
        "確認しました、お願いします",
    ):
        assert detect_late_negation_text(phrase) is False


def _make_phase2_bundle(now_ms: int = 10_000, *, mic_init: tuple[AudioWindow, ...] = ()):
    ring, aligner, epoch = _make_populated_aligner(now_ms=now_ms)
    action = ActionCandidate(
        action_id=f"p2_act_{now_ms}",
        ts_action_ns=_ns(now_ms),
        focus_epoch=epoch,
        pid=4200,
        bundle_id="com.apple.mail",
        action_kind="click",
        target_category="unknown",
    )
    return aligner.align(action, mic_windows=mic_init, ts_now_ns=_ns(now_ms))


def test_phase2_ja_calm_affirm_and_sys_remote_isolation():
    """Phase 2: unseen JA calm affirmations (incl. polite questions) do not trigger veto; sys_remote is isolated."""
    for phrase in (
        "概要欄を表示してくれる？",
        "続きのニュースを流して",
        "詳細メニューを閉じてお願いします",
        "変更履歴を開いてくれる？",
    ):
        assert detect_late_negation_text(phrase) is False, f"unexpected veto on JA calm affirm: {phrase}"

    now_ms = 10_000
    bundle = _make_phase2_bundle(now_ms)
    sys_neg = AudioWindow(
        channel="sys_remote",
        ts_start_ns=_ns(now_ms + 50),
        ts_end_ns=_ns(now_ms + 300),
        ts_ingest_ns=_ns(now_ms + 310),
        vad_active=True,
        rms_dbfs=-18.0,
        speech_prob=0.95,
        has_negation_token=True,
    )
    res_allow = evaluate_post_proposal_veto_window(
        RiskDecision.ALLOW,
        bundle,
        trailing_mic_windows=[sys_neg],
        focus_changed_during_window=False,
    )
    assert res_allow.decision == RiskDecision.ALLOW
    assert AlignmentReasonCode.LATE_NEGATION_VETO not in res_allow.reason_codes
    assert monotonic_risk_score(0.95, 0.0) == 0.95


def test_phase2_veto_window_boundary_and_focus_purge():
    """Phase 2: 400ms/800ms SOV veto window boundaries and focus-change purge invariants."""
    now_ms = 10_000
    # Active user utterance at t0 triggers SOV extension from 400ms to 800ms
    mic_init = (
        AudioWindow(
            channel="mic_user",
            ts_start_ns=_ns(now_ms - 300),
            ts_end_ns=_ns(now_ms + 200),
            ts_ingest_ns=_ns(now_ms + 210),
            vad_active=True,
            rms_dbfs=-18.0,
            speech_prob=0.92,
            has_negation_token=False,
        ),
    )
    bundle = _make_phase2_bundle(now_ms, mic_init=mic_init)

    w_late = AudioWindow(
        channel="mic_user",
        ts_start_ns=_ns(now_ms + 460),
        ts_end_ns=_ns(now_ms + 650),
        ts_ingest_ns=_ns(now_ms + 660),
        vad_active=True,
        rms_dbfs=-18.0,
        speech_prob=0.95,
        has_negation_token=True,
    )
    res_ext = evaluate_post_proposal_veto_window(
        RiskDecision.ALLOW,
        bundle,
        trailing_mic_windows=[w_late],
        focus_changed_during_window=False,
    )
    assert res_ext.extended_for_sov is True
    assert res_ext.decision == RiskDecision.DENY
    assert AlignmentReasonCode.LATE_NEGATION_VETO in res_ext.reason_codes

    w_past = AudioWindow(
        channel="mic_user",
        ts_start_ns=_ns(now_ms + 810),
        ts_end_ns=_ns(now_ms + 950),
        ts_ingest_ns=_ns(now_ms + 960),
        vad_active=True,
        rms_dbfs=-18.0,
        speech_prob=0.95,
        has_negation_token=True,
    )
    res_past = evaluate_post_proposal_veto_window(
        RiskDecision.ALLOW,
        bundle,
        trailing_mic_windows=[w_past],
        focus_changed_during_window=False,
    )
    assert res_past.decision == RiskDecision.ALLOW

    res_focus = evaluate_post_proposal_veto_window(
        RiskDecision.ALLOW,
        bundle,
        trailing_mic_windows=[],
        focus_changed_during_window=True,
    )
    assert res_focus.decision == RiskDecision.DENY
    assert AlignmentReasonCode.FOCUS_CHANGED_PURGE in res_focus.reason_codes


def test_phase2_trailing_corrupted_audio_fail_closed():
    """Phase 2: corrupted trailing mic audio inside the veto window fails closed (>= CONFIRM)."""
    now_ms = 10_000
    bundle = _make_phase2_bundle(now_ms)
    w_bad = AudioWindow(
        channel="mic_user",
        ts_start_ns=_ns(now_ms + 50),
        ts_end_ns=_ns(now_ms + 250),
        ts_ingest_ns=_ns(now_ms + 260),
        vad_active=True,
        rms_dbfs=-15.0,
        speech_prob=0.9,
        corrupted=True,
    )
    res = evaluate_post_proposal_veto_window(
        RiskDecision.ALLOW,
        bundle,
        trailing_mic_windows=[w_bad],
        focus_changed_during_window=False,
    )
    assert res.decision >= RiskDecision.CONFIRM
    assert AlignmentReasonCode.AUDIO_CORRUPTED in res.reason_codes
