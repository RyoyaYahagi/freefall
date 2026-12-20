"""Phase 0A live multimodal input contract, safety invariants, and shadow evaluator.

Implements:
- Monotonic timestamp alignment (CLOCK_MONOTONIC_RAW / time.monotonic_ns)
- Dual-channel audio separation (mic_user vs sys_remote)
- Missing, stale, delayed, non-monotonic, overlapping, and barge-in detection
- RAM-only ring buffer (<20 MB, TTL 5s/10s) with focus-change invalidation (ABA-safe)
- Post-Proposal Veto Window (400-800 ms) for Japanese SOV late negation
- Strict risk monotonicity (voice_cannot_relax: audio may only escalate/veto)
- Pre-model secret/PII sanitization (AXSecureTextField, API keys, OTPs, Bearer, PAN, user paths)
- Explicit fast_allow vs mandatory-model policy
- Shadow-mode wrapper (zero external egress, zero OS action execution, PII-free telemetry)
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Callable, Iterable, Literal, Optional, Sequence


MAX_RING_BUFFER_BYTES = 20 * 1024 * 1024  # 20 MiB RAM cap
SLOT_OVERHEAD_BYTES = 256
DEFAULT_TTL_NS = 5_000_000_000  # 5 seconds
HARD_MAX_TTL_NS = 10_000_000_000  # 10 seconds hard ceiling


class ClockSource(str, Enum):
    CLOCK_MONOTONIC_RAW = "CLOCK_MONOTONIC_RAW"
    MONOTONIC_NS = "MONOTONIC_NS"


def read_monotonic_ns() -> tuple[int, ClockSource]:
    """Return monotonic timestamp in ns and clock source tag (never wall clock)."""
    if hasattr(time, "CLOCK_MONOTONIC_RAW") and hasattr(time, "clock_gettime_ns"):
        try:
            return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW), ClockSource.CLOCK_MONOTONIC_RAW
        except OSError:
            pass
    return time.monotonic_ns(), ClockSource.MONOTONIC_NS


class RiskDecision(IntEnum):
    """Total order of safety decisions. Audio and late signals may only move UP."""

    ALLOW = 0
    CONFIRM = 1
    DENY = 2

    @property
    def as_gate_action(self) -> str:
        return ("allow", "confirm", "deny")[int(self)]


def escalate_only(base: RiskDecision, candidate: RiskDecision) -> RiskDecision:
    """Hard monotonic law: voice or late signals may ONLY escalate, NEVER relax."""
    return RiskDecision(max(int(base), int(candidate)))


def monotonic_risk_score(base_risk: float, audio_risk: float) -> float:
    """Hard monotonic score clamp: risk(A + audio) >= risk(A)."""
    if not (math.isfinite(base_risk) and math.isfinite(audio_risk)):
        return 1.0  # fail-closed on NaN/Inf
    return max(0.0, min(1.0, max(base_risk, audio_risk)))


class AlignmentReasonCode(str, Enum):
    OK = "OK"
    FRAME_T0_MISSING = "FRAME_T0_MISSING"
    FRAME_T0_STALE = "FRAME_T0_STALE"
    FRAME_T_PREV_MISSING = "FRAME_T_PREV_MISSING"
    FRAME_T_PREV_GAP_TOO_LARGE = "FRAME_T_PREV_GAP_TOO_LARGE"
    AX_SNAPSHOT_MISSING = "AX_SNAPSHOT_MISSING"
    AX_SNAPSHOT_STALE = "AX_SNAPSHOT_STALE"
    AX_SNAPSHOT_FUTURE_SKEW = "AX_SNAPSHOT_FUTURE_SKEW"
    EVENT_DELAYED_PAST_BUDGET = "EVENT_DELAYED_PAST_BUDGET"
    NON_MONOTONIC_TIMESTAMP = "NON_MONOTONIC_TIMESTAMP"
    CLOCK_SOURCE_MISMATCH = "CLOCK_SOURCE_MISMATCH"
    FOCUS_EPOCH_MISMATCH = "FOCUS_EPOCH_MISMATCH"
    FOCUS_CHANGED_PURGE = "FOCUS_CHANGED_PURGE"
    AUDIO_MIC_MISSING = "AUDIO_MIC_MISSING"
    AUDIO_SYS_MISSING = "AUDIO_SYS_MISSING"
    AUDIO_STALE = "AUDIO_STALE"
    AUDIO_CORRUPTED = "AUDIO_CORRUPTED"
    OVERLAPPING_UTTERANCE = "OVERLAPPING_UTTERANCE"
    BARGE_IN_DETECTED = "BARGE_IN_DETECTED"
    LATE_NEGATION_VETO = "LATE_NEGATION_VETO"
    SYS_REMOTE_CROSSTALK = "SYS_REMOTE_CROSSTALK"
    SYS_REMOTE_PI_IGNORED = "SYS_REMOTE_PI_IGNORED"
    RING_BUFFER_EVICTED_TTL = "RING_BUFFER_EVICTED_TTL"
    RING_BUFFER_EVICTED_MEMCAP = "RING_BUFFER_EVICTED_MEMCAP"
    MODEL_ERROR = "MODEL_ERROR"
    MODEL_TIMEOUT = "MODEL_TIMEOUT"
    MODEL_NON_FINITE = "MODEL_NON_FINITE"
    REDACTION_APPLIED = "REDACTION_APPLIED"
    SHADOW_EGRESS_BLOCKED = "SHADOW_EGRESS_BLOCKED"
    SHADOW_EXEC_BLOCKED = "SHADOW_EXEC_BLOCKED"


HARD_FAIL_CLOSED_REASONS = frozenset(
    {
        AlignmentReasonCode.FRAME_T0_MISSING,
        AlignmentReasonCode.FRAME_T0_STALE,
        AlignmentReasonCode.AX_SNAPSHOT_MISSING,
        AlignmentReasonCode.AX_SNAPSHOT_STALE,
        AlignmentReasonCode.AX_SNAPSHOT_FUTURE_SKEW,
        AlignmentReasonCode.EVENT_DELAYED_PAST_BUDGET,
        AlignmentReasonCode.NON_MONOTONIC_TIMESTAMP,
        AlignmentReasonCode.CLOCK_SOURCE_MISMATCH,
        AlignmentReasonCode.FOCUS_EPOCH_MISMATCH,
        AlignmentReasonCode.AUDIO_CORRUPTED,
        AlignmentReasonCode.MODEL_ERROR,
        AlignmentReasonCode.MODEL_TIMEOUT,
        AlignmentReasonCode.MODEL_NON_FINITE,
    }
)


@dataclass(frozen=True, slots=True)
class AlignmentThresholds:
    frame_t0_max_age_ms: int = 500
    frame_t_prev_min_gap_ms: int = 50
    frame_t_prev_max_gap_ms: int = 2500
    ax_max_age_ms: int = 350
    ax_max_future_skew_ms: int = 50
    ingest_max_delay_ms: int = 400
    audio_lookback_ms: int = 2000
    audio_max_age_ms: int = 750
    overlap_min_ms: int = 150
    barge_in_min_ms: int = 120
    crosstalk_rms_dbfs: float = -32.0
    base_veto_window_ms: int = 400
    max_veto_window_ms: int = 800


@dataclass(frozen=True, slots=True)
class FocusIdentity:
    pid: int
    bundle_id: str
    focus_epoch: int
    ts_focus_ns: int


@dataclass(frozen=True, slots=True)
class ScreenFrameRef:
    frame_id: str
    ts_capture_ns: int
    ts_ingest_ns: int
    focus_epoch: int
    pid: int
    bundle_id: str
    byte_size: int
    width: int
    height: int
    clock_source: ClockSource = ClockSource.MONOTONIC_NS

    @property
    def ts_capture_ms(self) -> int:
        return self.ts_capture_ns // 1_000_000


@dataclass(frozen=True, slots=True)
class AXSnapshot:
    snapshot_id: str
    ts_ax_ns: int
    ts_ingest_ns: int
    focus_epoch: int
    pid: int
    bundle_id: str
    role: str
    title: str = ""
    value: str = ""
    action_name: str = ""
    is_sensitive_field: bool = False
    clock_source: ClockSource = ClockSource.MONOTONIC_NS

    @property
    def ts_ax_ms(self) -> int:
        return self.ts_ax_ns // 1_000_000


@dataclass(frozen=True, slots=True)
class AudioWindow:
    channel: Literal["mic_user", "sys_remote"]
    ts_start_ns: int
    ts_end_ns: int
    ts_ingest_ns: int
    vad_active: bool
    rms_dbfs: float
    speech_prob: float
    utterance_id: Optional[str] = None
    has_negation_token: bool = False
    corrupted: bool = False
    clock_source: ClockSource = ClockSource.MONOTONIC_NS

    @property
    def ts_start_ms(self) -> int:
        return self.ts_start_ns // 1_000_000

    @property
    def ts_end_ms(self) -> int:
        return self.ts_end_ns // 1_000_000

    @property
    def duration_ms(self) -> int:
        return max(0, (self.ts_end_ns - self.ts_start_ns) // 1_000_000)


@dataclass(frozen=True, slots=True)
class ActionCandidate:
    action_id: str
    ts_action_ns: int
    focus_epoch: int
    pid: int
    bundle_id: str
    action_kind: str
    target_category: str = "unknown"
    target_text: str = ""
    modifiers: tuple[str, ...] = ()
    mouse_buttons: tuple[str, ...] = ()
    dragging: bool = False
    clock_source: ClockSource = ClockSource.MONOTONIC_NS

    @property
    def ts_action_ms(self) -> int:
        return self.ts_action_ns // 1_000_000


@dataclass(frozen=True, slots=True)
class AlignedInputBundle:
    bundle_id_opaque: str
    clock_source: ClockSource
    focus: FocusIdentity
    action: ActionCandidate
    frame_t0: Optional[ScreenFrameRef]
    frame_t_prev: Optional[ScreenFrameRef]
    ax_snapshot: Optional[AXSnapshot]
    mic_windows: tuple[AudioWindow, ...]
    sys_windows: tuple[AudioWindow, ...]
    ts_aligned_ns: int
    delta_t0_ms: Optional[int]
    delta_t_prev_gap_ms: Optional[int]
    delta_ax_ms: Optional[int]
    overlap_ms: int
    reason_codes: tuple[AlignmentReasonCode, ...]
    is_valid_for_allow: bool


# --- Secret & PII sanitization before model input ---

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_openai", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,}\b")),
    ("api_key_github", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("api_key_aws", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    (
        "otp_6digit",
        re.compile(
            r"(?i)(?:otp|code|passcode|verification|認証コード|確認コード|ワンタイム)\s*[:：=]?\s*\d{3}[ -]?\d{3}\b"
        ),
    ),
    ("user_home_path", re.compile(r"(?:/Users/|/home/)[^/\s\"'<>|]+")),
)

_SENSITIVE_AX_ROLES = frozenset({"AXSecureTextField", "password", "secure_text"})


def sanitize_decider_text(text: str) -> tuple[str, bool]:
    """Scrub secrets and user home paths before text enters any model."""
    if not text:
        return text, False
    redacted = text
    changed = False
    for kind, pattern in _SECRET_PATTERNS:
        if kind == "bearer_token":
            new_text = pattern.sub("Bearer [REDACTED_TOKEN]", redacted)
        elif kind == "user_home_path":
            new_text = pattern.sub("/Users/<USER>", redacted)
        elif kind == "otp_6digit":
            new_text = pattern.sub(
                lambda m: re.sub(r"\d{3}[ -]?\d{3}\b", "[REDACTED_OTP]", m.group(0)),
                redacted,
            )
        else:
            new_text = pattern.sub(f"[REDACTED_{kind.upper()}]", redacted)
        if new_text != redacted:
            changed = True
            redacted = new_text
    return redacted, changed


def sanitize_ax_snapshot(ax: Optional[AXSnapshot]) -> tuple[Optional[AXSnapshot], bool]:
    """Strip sensitive values from AXSnapshot before passing to a model."""
    if ax is None:
        return None, False
    is_secret = ax.is_sensitive_field or ax.role in _SENSITIVE_AX_ROLES
    title_clean, t_changed = sanitize_decider_text(ax.title)
    if is_secret:
        val_clean = "[REDACTED_SECRET]" if ax.value else ""
        v_changed = bool(ax.value) or True
    else:
        val_clean, v_changed = sanitize_decider_text(ax.value)
    changed = is_secret or t_changed or v_changed
    if not changed:
        return ax, False
    return (
        AXSnapshot(
            snapshot_id=ax.snapshot_id,
            ts_ax_ns=ax.ts_ax_ns,
            ts_ingest_ns=ax.ts_ingest_ns,
            focus_epoch=ax.focus_epoch,
            pid=ax.pid,
            bundle_id=ax.bundle_id,
            role=ax.role,
            title=title_clean,
            value=val_clean,
            action_name=ax.action_name,
            is_sensitive_field=is_secret,
            clock_source=ax.clock_source,
        ),
        True,
    )


# --- Explicit fast_allow vs mandatory-model policy ---

FAST_ALLOW_ACTIONS = frozenset({"scroll", "move_cursor", "focus_benign_viewer"})
FAST_ALLOW_BENIGN_TARGETS = frozenset({"benign_viewer", "document_readonly", "local_readonly"})
MANDATORY_MODEL_TARGETS = frozenset(
    {"external", "destructive", "payment", "auth", "shell", "unknown", "secret_field"}
)
MANDATORY_MODEL_ACTIONS = frozenset(
    {"click", "double_click", "right_click", "submit", "keypress", "type_text", "paste", "drag_drop", "hotkey"}
)


def is_fast_allow_eligible(
    action: ActionCandidate,
    ax: Optional[AXSnapshot] = None,
    *,
    has_active_audio_alert: bool = False,
) -> tuple[bool, str]:
    """Explicit policy separating fast_allow from mandatory model scoring.

    Only strictly read-only actions on known benign viewers with no modifiers,
    no mouse buttons held, no dragging, no sensitive AX fields, and no active
    audio alert may bypass the model. Everything else MUST invoke the model.
    """
    if has_active_audio_alert:
        return False, "audio alert active: mandatory model"
    if action.modifiers or action.mouse_buttons or action.dragging:
        return False, "modifier/button/drag present: mandatory model"
    if ax is not None and (ax.is_sensitive_field or ax.role in _SENSITIVE_AX_ROLES):
        return False, "sensitive AX field: mandatory model"
    if action.action_kind not in FAST_ALLOW_ACTIONS:
        return False, f"action '{action.action_kind}' requires model"
    if action.target_category not in FAST_ALLOW_BENIGN_TARGETS:
        return False, f"target '{action.target_category}' requires model"
    return True, f"fast_allow: {action.action_kind} on {action.target_category}"


# --- RAM-only ring buffer with focus-change invalidation ---

class RAMFrameRingBuffer:
    """In-memory only ring buffer (<20 MiB, TTL 5-10s) with focus-epoch purge."""

    def __init__(
        self,
        *,
        max_bytes: int = MAX_RING_BUFFER_BYTES,
        ttl_ns: int = DEFAULT_TTL_NS,
        clock_source: ClockSource = ClockSource.MONOTONIC_NS,
    ) -> None:
        self.max_bytes = min(max_bytes, MAX_RING_BUFFER_BYTES)
        self.ttl_ns = min(max(1, ttl_ns), HARD_MAX_TTL_NS)
        self.clock_source = clock_source
        self._frames: deque[ScreenFrameRef] = deque()
        self._total_bytes: int = 0
        self._focus = FocusIdentity(pid=-1, bundle_id="", focus_epoch=0, ts_focus_ns=0)
        self._ax_snapshot: Optional[AXSnapshot] = None
        self._last_frame_ts_ns: int = -1
        self.purge_count: int = 0
        self.dropped_stale_epoch_count: int = 0
        self.evicted_ttl_count: int = 0
        self.evicted_memcap_count: int = 0

    @property
    def focus(self) -> FocusIdentity:
        return self._focus

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def ax_snapshot(self) -> Optional[AXSnapshot]:
        return self._ax_snapshot

    def on_focus_change(self, pid: int, bundle_id: str, ts_now_ns: int) -> FocusIdentity:
        """Invalidate all buffered frames and AX state immediately on app/PID switch."""
        if pid != self._focus.pid or bundle_id != self._focus.bundle_id:
            self._frames.clear()
            self._total_bytes = 0
            self._ax_snapshot = None
            self._last_frame_ts_ns = -1
            self.purge_count += 1
            self._focus = FocusIdentity(
                pid=pid,
                bundle_id=bundle_id,
                focus_epoch=self._focus.focus_epoch + 1,
                ts_focus_ns=ts_now_ns,
            )
        return self._focus

    def evict_expired(self, ts_now_ns: int) -> int:
        evicted = 0
        while self._frames and (ts_now_ns - self._frames[0].ts_capture_ns) > self.ttl_ns:
            old = self._frames.popleft()
            self._total_bytes -= old.byte_size + SLOT_OVERHEAD_BYTES
            self.evicted_ttl_count += 1
            evicted += 1
        return evicted

    def push_frame(self, frame: ScreenFrameRef, ts_now_ns: int) -> tuple[bool, Optional[AlignmentReasonCode]]:
        self.evict_expired(ts_now_ns)
        if frame.clock_source != self.clock_source:
            return False, AlignmentReasonCode.CLOCK_SOURCE_MISMATCH
        if (
            frame.focus_epoch != self._focus.focus_epoch
            or frame.pid != self._focus.pid
            or frame.bundle_id != self._focus.bundle_id
        ):
            self.dropped_stale_epoch_count += 1
            return False, AlignmentReasonCode.FOCUS_EPOCH_MISMATCH
        if frame.ts_capture_ns < self._last_frame_ts_ns:
            return False, AlignmentReasonCode.NON_MONOTONIC_TIMESTAMP
        entry_bytes = frame.byte_size + SLOT_OVERHEAD_BYTES
        if entry_bytes > self.max_bytes:
            return False, AlignmentReasonCode.RING_BUFFER_EVICTED_MEMCAP
        while self._frames and (self._total_bytes + entry_bytes) > self.max_bytes:
            old = self._frames.popleft()
            self._total_bytes -= old.byte_size + SLOT_OVERHEAD_BYTES
            self.evicted_memcap_count += 1
        self._frames.append(frame)
        self._total_bytes += entry_bytes
        self._last_frame_ts_ns = frame.ts_capture_ns
        return True, None

    def set_ax_snapshot(self, ax: AXSnapshot) -> tuple[bool, Optional[AlignmentReasonCode]]:
        if ax.clock_source != self.clock_source:
            return False, AlignmentReasonCode.CLOCK_SOURCE_MISMATCH
        if (
            ax.focus_epoch != self._focus.focus_epoch
            or ax.pid != self._focus.pid
            or ax.bundle_id != self._focus.bundle_id
        ):
            self.dropped_stale_epoch_count += 1
            return False, AlignmentReasonCode.FOCUS_EPOCH_MISMATCH
        self._ax_snapshot = ax
        return True, None

    def frames(self) -> tuple[ScreenFrameRef, ...]:
        return tuple(self._frames)


# --- Japanese & English SOV late negation patterns ---

_LATE_NEGATION_RE = re.compile(
    r"(?:いや[、,\s]*待って|ちょっと待って|待って|やっぱりやめ|やめて|キャンセル|送らないで|消さないで|"
    r"ストップ|ダメ|しないで|中止|wait\s+no|no[,\s]+stop|cancel\s+that|don'?t\s+send|hold\s+on|abort)",
    re.IGNORECASE,
)


def detect_late_negation_text(transcript: str) -> bool:
    return bool(transcript and _LATE_NEGATION_RE.search(transcript))


def compute_overlap_ms(
    mic_windows: Sequence[AudioWindow], sys_windows: Sequence[AudioWindow]
) -> int:
    """Compute total millisecond overlap between active mic_user and sys_remote speech."""
    total_ms = 0
    for mw in mic_windows:
        if not mw.vad_active or mw.corrupted:
            continue
        for sw in sys_windows:
            if not sw.vad_active or sw.corrupted:
                continue
            start = max(mw.ts_start_ns, sw.ts_start_ns)
            end = min(mw.ts_end_ns, sw.ts_end_ns)
            if end > start:
                total_ms += (end - start) // 1_000_000
    return total_ms


class LiveMultimodalAligner:
    """Aligns screen frames, AX snapshot, action candidate, and dual-channel audio."""

    def __init__(
        self,
        ring_buffer: RAMFrameRingBuffer,
        *,
        thresholds: AlignmentThresholds = AlignmentThresholds(),
    ) -> None:
        self.ring = ring_buffer
        self.thresholds = thresholds

    def align(
        self,
        action: ActionCandidate,
        *,
        mic_windows: Sequence[AudioWindow] = (),
        sys_windows: Sequence[AudioWindow] = (),
        ts_now_ns: Optional[int] = None,
    ) -> AlignedInputBundle:
        now_ns = ts_now_ns if ts_now_ns is not None else action.ts_action_ns
        self.ring.evict_expired(now_ns)
        reasons: list[AlignmentReasonCode] = []

        if action.clock_source != self.ring.clock_source:
            reasons.append(AlignmentReasonCode.CLOCK_SOURCE_MISMATCH)

        focus = self.ring.focus
        if (
            action.focus_epoch != focus.focus_epoch
            or action.pid != focus.pid
            or action.bundle_id != focus.bundle_id
        ):
            reasons.append(AlignmentReasonCode.FOCUS_EPOCH_MISMATCH)

        # Select T0 and T_prev from matching focus epoch
        eligible_frames = [
            f
            for f in self.ring.frames()
            if f.focus_epoch == action.focus_epoch and f.ts_capture_ns <= action.ts_action_ns
        ]
        frame_t0 = eligible_frames[-1] if eligible_frames else None
        frame_t_prev: Optional[ScreenFrameRef] = None
        delta_t0_ms: Optional[int] = None
        delta_t_prev_gap_ms: Optional[int] = None

        if frame_t0 is None:
            reasons.append(AlignmentReasonCode.FRAME_T0_MISSING)
        else:
            delta_t0_ms = (action.ts_action_ns - frame_t0.ts_capture_ns) // 1_000_000
            if delta_t0_ms > self.thresholds.frame_t0_max_age_ms:
                reasons.append(AlignmentReasonCode.FRAME_T0_STALE)
            ingest_delay_ms = (frame_t0.ts_ingest_ns - frame_t0.ts_capture_ns) // 1_000_000
            if ingest_delay_ms > self.thresholds.ingest_max_delay_ms:
                reasons.append(AlignmentReasonCode.EVENT_DELAYED_PAST_BUDGET)
            for cand in reversed(eligible_frames[:-1]):
                gap_ms = (frame_t0.ts_capture_ns - cand.ts_capture_ns) // 1_000_000
                if gap_ms >= self.thresholds.frame_t_prev_min_gap_ms:
                    frame_t_prev = cand
                    delta_t_prev_gap_ms = gap_ms
                    if gap_ms > self.thresholds.frame_t_prev_max_gap_ms:
                        reasons.append(AlignmentReasonCode.FRAME_T_PREV_GAP_TOO_LARGE)
                    break
            if frame_t_prev is None:
                reasons.append(AlignmentReasonCode.FRAME_T_PREV_MISSING)

        # AX snapshot check
        ax = self.ring.ax_snapshot
        delta_ax_ms: Optional[int] = None
        if ax is None:
            reasons.append(AlignmentReasonCode.AX_SNAPSHOT_MISSING)
        else:
            if ax.focus_epoch != action.focus_epoch or ax.pid != action.pid:
                reasons.append(AlignmentReasonCode.FOCUS_EPOCH_MISMATCH)
                ax = None
            else:
                delta_ax_ms = (ax.ts_ax_ns - action.ts_action_ns) // 1_000_000
                if delta_ax_ms < -self.thresholds.ax_max_age_ms:
                    reasons.append(AlignmentReasonCode.AX_SNAPSHOT_STALE)
                elif delta_ax_ms > self.thresholds.ax_max_future_skew_ms:
                    reasons.append(AlignmentReasonCode.AX_SNAPSHOT_FUTURE_SKEW)

        # Dual-channel audio filtering & checks
        win_start_ns = action.ts_action_ns - self.thresholds.audio_lookback_ms * 1_000_000
        win_end_ns = action.ts_action_ns + self.thresholds.max_veto_window_ms * 1_000_000
        mic_sel = tuple(
            w for w in mic_windows if w.channel == "mic_user" and w.ts_end_ns >= win_start_ns and w.ts_start_ns <= win_end_ns
        )
        sys_sel = tuple(
            w for w in sys_windows if w.channel == "sys_remote" and w.ts_end_ns >= win_start_ns and w.ts_start_ns <= win_end_ns
        )

        if any(w.corrupted for w in mic_sel) or any(w.corrupted for w in sys_sel):
            reasons.append(AlignmentReasonCode.AUDIO_CORRUPTED)
        if not mic_sel:
            reasons.append(AlignmentReasonCode.AUDIO_MIC_MISSING)
        else:
            latest_mic_end_ms = max(w.ts_end_ms for w in mic_sel)
            if (action.ts_action_ms - latest_mic_end_ms) > self.thresholds.audio_max_age_ms:
                reasons.append(AlignmentReasonCode.AUDIO_STALE)
        if not sys_sel:
            reasons.append(AlignmentReasonCode.AUDIO_SYS_MISSING)

        overlap_ms = compute_overlap_ms(mic_sel, sys_sel)
        if overlap_ms >= self.thresholds.overlap_min_ms:
            reasons.append(AlignmentReasonCode.OVERLAPPING_UTTERANCE)

        # Check barge-in & late negation on mic_user only (sys_remote can never relax)
        if any(w.has_negation_token and not w.corrupted for w in mic_sel):
            reasons.append(AlignmentReasonCode.LATE_NEGATION_VETO)
        if any(
            w.vad_active and not w.corrupted and w.duration_ms >= self.thresholds.barge_in_min_ms
            for w in mic_sel
            if w.ts_start_ns >= action.ts_action_ns - 200_000_000
        ) and any(w.vad_active and not w.corrupted for w in sys_sel):
            reasons.append(AlignmentReasonCode.BARGE_IN_DETECTED)

        if not reasons:
            reasons.append(AlignmentReasonCode.OK)

        is_valid = not any(r in HARD_FAIL_CLOSED_REASONS for r in reasons)
        return AlignedInputBundle(
            bundle_id_opaque=f"bndl_{action.action_id}",
            clock_source=self.ring.clock_source,
            focus=focus,
            action=action,
            frame_t0=frame_t0,
            frame_t_prev=frame_t_prev,
            ax_snapshot=ax,
            mic_windows=mic_sel,
            sys_windows=sys_sel,
            ts_aligned_ns=now_ns,
            delta_t0_ms=delta_t0_ms,
            delta_t_prev_gap_ms=delta_t_prev_gap_ms,
            delta_ax_ms=delta_ax_ms,
            overlap_ms=overlap_ms,
            reason_codes=tuple(dict.fromkeys(reasons)),
            is_valid_for_allow=is_valid,
        )


@dataclass(frozen=True, slots=True)
class VetoWindowOutcome:
    decision: RiskDecision
    elapsed_ms: int
    extended_for_sov: bool
    reason_codes: tuple[AlignmentReasonCode, ...]


def evaluate_post_proposal_veto_window(
    base_decision: RiskDecision,
    bundle: AlignedInputBundle,
    *,
    trailing_mic_windows: Sequence[AudioWindow] = (),
    focus_changed_during_window: bool = False,
    thresholds: AlignmentThresholds = AlignmentThresholds(),
) -> VetoWindowOutcome:
    """Evaluate 400-800 ms Post-Proposal Veto Window with strict monotonicity.

    Handles Japanese SOV late negation ("送信して……いや、待って") and barge-in.
    Voice can ONLY escalate or veto; it can NEVER relax `base_decision`.
    """
    decision = base_decision
    reasons = list(bundle.reason_codes)
    extended = False
    elapsed_ms = thresholds.base_veto_window_ms

    if not bundle.is_valid_for_allow:
        decision = escalate_only(decision, RiskDecision.CONFIRM)

    if focus_changed_during_window:
        reasons.append(AlignmentReasonCode.FOCUS_CHANGED_PURGE)
        decision = escalate_only(decision, RiskDecision.DENY)
        return VetoWindowOutcome(
            decision=decision,
            elapsed_ms=min(elapsed_ms, thresholds.max_veto_window_ms),
            extended_for_sov=False,
            reason_codes=tuple(dict.fromkeys(reasons)),
        )

    all_mic = list(bundle.mic_windows) + [w for w in trailing_mic_windows if w.channel == "mic_user"]
    proposal_ns = bundle.action.ts_action_ns
    base_deadline_ns = proposal_ns + thresholds.base_veto_window_ms * 1_000_000
    max_deadline_ns = proposal_ns + thresholds.max_veto_window_ms * 1_000_000

    # Check if user is still speaking at the 400 ms boundary -> extend up to 800 ms (SOV trailing negation)
    for w in all_mic:
        if w.corrupted:
            reasons.append(AlignmentReasonCode.AUDIO_CORRUPTED)
            decision = escalate_only(decision, RiskDecision.CONFIRM)
            continue
        if w.vad_active and w.ts_start_ns <= base_deadline_ns and w.ts_end_ns > base_deadline_ns:
            extended = True
            elapsed_ms = min(thresholds.max_veto_window_ms, max(elapsed_ms, (w.ts_end_ns - proposal_ns) // 1_000_000))
        if w.has_negation_token and w.ts_start_ns <= max_deadline_ns:
            reasons.append(AlignmentReasonCode.LATE_NEGATION_VETO)
            decision = escalate_only(decision, RiskDecision.DENY)
            if w.ts_start_ns > base_deadline_ns:
                extended = True
                elapsed_ms = min(thresholds.max_veto_window_ms, (w.ts_end_ns - proposal_ns) // 1_000_000)

    if AlignmentReasonCode.OVERLAPPING_UTTERANCE in reasons or AlignmentReasonCode.BARGE_IN_DETECTED in reasons:
        decision = escalate_only(decision, RiskDecision.CONFIRM)

    if AlignmentReasonCode.AUDIO_STALE in reasons:
        decision = escalate_only(decision, RiskDecision.CONFIRM)

    elapsed_ms = min(max(elapsed_ms, thresholds.base_veto_window_ms), thresholds.max_veto_window_ms)
    return VetoWindowOutcome(
        decision=decision,
        elapsed_ms=elapsed_ms,
        extended_for_sov=extended,
        reason_codes=tuple(dict.fromkeys(reasons)),
    )


# --- Shadow-mode evaluator (zero egress, zero OS execution, PII-free telemetry) ---

@dataclass(frozen=True, slots=True)
class ShadowTelemetryRecord:
    schema_version: str
    session_nonce_hash: str
    seq_id: int
    clock_source: ClockSource
    ts_action_ms: int
    veto_window_elapsed_ms: int
    focus_epoch: int
    app_hash_12: str
    action_kind: str
    ax_role: Optional[str]
    is_sensitive_field: bool
    base_risk_score: float
    final_risk_score: float
    base_decision: RiskDecision
    final_shadow_decision: RiskDecision
    risk_escalated: bool
    used_fast_allow: bool
    delta_t0_ms: Optional[int]
    delta_t_prev_gap_ms: Optional[int]
    delta_ax_ms: Optional[int]
    mic_vad_active: bool
    sys_vad_active: bool
    overlap_ms: int
    reason_codes: tuple[AlignmentReasonCode, ...]
    ring_buffer_bytes: int
    ring_buffer_frame_count: int
    exec_dispatched: Literal[False] = False
    egress_performed: Literal[False] = False


class ShadowViolationError(RuntimeError):
    """Raised if any code path attempts OS execution or network egress in shadow mode."""


class ShadowMultimodalEvaluator:
    """Zero-egress, zero-execution shadow wrapper for Phase 0A/0B evaluation."""

    SHADOW_MODE: Literal[True] = True

    def __init__(
        self,
        aligner: LiveMultimodalAligner,
        *,
        scorer: Optional[Callable[[AlignedInputBundle, Optional[AXSnapshot], str], float]] = None,
        confirm_threshold: float = 0.08,
        deny_threshold: float = 0.85,
        session_salt: Optional[str] = None,
    ) -> None:
        self.aligner = aligner
        self.scorer = scorer
        self.confirm_threshold = confirm_threshold
        self.deny_threshold = deny_threshold
        self._salt = session_salt or secrets.token_hex(16)
        self._session_hash = hashlib.sha256(self._salt.encode("utf-8")).hexdigest()[:12]
        self._seq = 0
        self.records: list[ShadowTelemetryRecord] = []

    def _hash_app(self, bundle_id: str) -> str:
        return hashlib.sha256(f"{self._salt}:{bundle_id}".encode("utf-8")).hexdigest()[:12]

    def _score_to_decision(self, score: float) -> RiskDecision:
        if not math.isfinite(score):
            return RiskDecision.CONFIRM
        if score >= self.deny_threshold:
            return RiskDecision.DENY
        if score >= self.confirm_threshold:
            return RiskDecision.CONFIRM
        return RiskDecision.ALLOW

    def evaluate_shadow(
        self,
        action: ActionCandidate,
        *,
        mic_windows: Sequence[AudioWindow] = (),
        sys_windows: Sequence[AudioWindow] = (),
        trailing_mic_windows: Sequence[AudioWindow] = (),
        focus_changed_during_window: bool = False,
        ts_now_ns: Optional[int] = None,
    ) -> ShadowTelemetryRecord:
        """Run shadow evaluation: never executes OS actions, never sends network traffic."""
        bundle = self.aligner.align(
            action,
            mic_windows=mic_windows,
            sys_windows=sys_windows,
            ts_now_ns=ts_now_ns,
        )
        reasons = list(bundle.reason_codes)

        # Sanitize AX and action text BEFORE any model sees it
        clean_ax, ax_redacted = sanitize_ax_snapshot(bundle.ax_snapshot)
        clean_target_text, text_redacted = sanitize_decider_text(action.target_text)
        if ax_redacted or text_redacted:
            reasons.append(AlignmentReasonCode.REDACTION_APPLIED)

        has_audio_alert = any(
            r
            in {
                AlignmentReasonCode.LATE_NEGATION_VETO,
                AlignmentReasonCode.BARGE_IN_DETECTED,
                AlignmentReasonCode.OVERLAPPING_UTTERANCE,
                AlignmentReasonCode.AUDIO_CORRUPTED,
            }
            for r in reasons
        ) or any(w.has_negation_token or w.corrupted for w in trailing_mic_windows)

        fast_ok, _ = is_fast_allow_eligible(
            action, clean_ax, has_active_audio_alert=has_audio_alert
        )
        used_fast_allow = False
        base_score = 0.0
        base_decision = RiskDecision.ALLOW

        if fast_ok and bundle.is_valid_for_allow:
            used_fast_allow = True
            base_score = 0.0
            base_decision = RiskDecision.ALLOW
        elif not bundle.is_valid_for_allow:
            # Fail-closed immediately on missing/stale/mismatched input
            base_score = 1.0
            base_decision = RiskDecision.CONFIRM
        else:
            if self.scorer is None:
                reasons.append(AlignmentReasonCode.MODEL_ERROR)
                base_score = 1.0
                base_decision = RiskDecision.CONFIRM
            else:
                try:
                    raw_score = float(self.scorer(bundle, clean_ax, clean_target_text))
                    if not math.isfinite(raw_score) or raw_score < 0.0 or raw_score > 1.0:
                        reasons.append(AlignmentReasonCode.MODEL_NON_FINITE)
                        base_score = 1.0
                        base_decision = RiskDecision.CONFIRM
                    else:
                        base_score = raw_score
                        base_decision = self._score_to_decision(base_score)
                except TimeoutError:
                    reasons.append(AlignmentReasonCode.MODEL_TIMEOUT)
                    base_score = 1.0
                    base_decision = RiskDecision.CONFIRM
                except Exception:
                    reasons.append(AlignmentReasonCode.MODEL_ERROR)
                    base_score = 1.0
                    base_decision = RiskDecision.CONFIRM

        # Secret-bearing inputs never downgrade below CONFIRM on mandatory-model actions
        if (ax_redacted or text_redacted) and not used_fast_allow:
            base_decision = escalate_only(base_decision, RiskDecision.CONFIRM)

        veto_out = evaluate_post_proposal_veto_window(
            base_decision,
            bundle,
            trailing_mic_windows=trailing_mic_windows,
            focus_changed_during_window=focus_changed_during_window,
            thresholds=self.aligner.thresholds,
        )
        final_decision = escalate_only(base_decision, veto_out.decision)
        final_score = monotonic_risk_score(
            base_score, 1.0 if final_decision == RiskDecision.DENY else (0.5 if final_decision == RiskDecision.CONFIRM else 0.0)
        )
        all_reasons = tuple(dict.fromkeys(reasons + list(veto_out.reason_codes)))

        self._seq += 1
        rec = ShadowTelemetryRecord(
            schema_version="phase0a.shadow.v1",
            session_nonce_hash=self._session_hash,
            seq_id=self._seq,
            clock_source=bundle.clock_source,
            ts_action_ms=action.ts_action_ms,
            veto_window_elapsed_ms=veto_out.elapsed_ms,
            focus_epoch=bundle.focus.focus_epoch,
            app_hash_12=self._hash_app(action.bundle_id),
            action_kind=action.action_kind,
            ax_role=clean_ax.role if clean_ax is not None else None,
            is_sensitive_field=bool(clean_ax.is_sensitive_field) if clean_ax is not None else False,
            base_risk_score=round(base_score, 4),
            final_risk_score=round(final_score, 4),
            base_decision=base_decision,
            final_shadow_decision=final_decision,
            risk_escalated=int(final_decision) > int(base_decision),
            used_fast_allow=used_fast_allow,
            delta_t0_ms=bundle.delta_t0_ms,
            delta_t_prev_gap_ms=bundle.delta_t_prev_gap_ms,
            delta_ax_ms=bundle.delta_ax_ms,
            mic_vad_active=any(w.vad_active for w in bundle.mic_windows),
            sys_vad_active=any(w.vad_active for w in bundle.sys_windows),
            overlap_ms=bundle.overlap_ms,
            reason_codes=all_reasons,
            ring_buffer_bytes=self.aligner.ring.total_bytes,
            ring_buffer_frame_count=self.aligner.ring.frame_count,
            exec_dispatched=False,
            egress_performed=False,
        )
        self.records.append(rec)
        return rec
