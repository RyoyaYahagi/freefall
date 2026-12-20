"""Image preprocessing for local/structured VLM deciders.

Reduces visual token count while preserving full-resolution legibility around the
proposed action target so small local VLMs can read destructive button labels.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageDraw

from ..commands import Command, command_element
from ..types import Frame

ImageMode = Literal["raw", "downscale", "roi_hybrid"]
VALID_IMAGE_MODES = frozenset({"auto", "raw", "downscale", "roi_hybrid"})

_MARKER_COLOR = (255, 48, 48)


@dataclass(frozen=True)
class DeciderImageConfig:
    mode: ImageMode = "raw"
    max_edge: int = 512
    fallback_max_edge: int = 768
    roi_width: int = 448
    roi_height: int = 336
    roi_y_bias: float = 0.62
    jpeg_quality: int = 65
    roi_jpeg_quality: int = 80
    draw_marker: bool = True


def _rect_from_element(el: dict) -> tuple[int, int, int, int] | None:
    try:
        x = int(round(float(el["x"])))
        y = int(round(float(el["y"])))
        w = int(round(float(el["w"])))
        h = int(round(float(el["h"])))
    except (KeyError, TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (x, y, x + w, y + h)


def extract_target_region(
    cmd: Command,
    targets: Sequence[dict] = (),
) -> tuple[tuple[int, int], tuple[int, int, int, int] | None] | None:
    """Return ((cx, cy), optional (x0, y0, x1, y1)) in frame pixels, or None."""
    args = cmd.args
    if cmd.verb in ("click", "double", "scroll", "move", "right_click"):
        if "x" in args and "y" in args:
            return (int(round(float(args["x"]))), int(round(float(args["y"])))), None
    if cmd.verb == "drag":
        if "x2" in args and "y2" in args:
            return (int(round(float(args["x2"]))), int(round(float(args["y2"])))), None
    el = command_element(cmd)
    if el is not None:
        rect = _rect_from_element(el)
        if rect is not None:
            x0, y0, x1, y1 = rect
            return ((x0 + x1) // 2, (y0 + y1) // 2), rect
    if targets:
        rect = _rect_from_element(targets[0])
        if rect is not None:
            x0, y0, x1, y1 = rect
            return ((x0 + x1) // 2, (y0 + y1) // 2), rect
    return None


def _encode_jpeg(img: Image.Image, *, quality: int, t: float, seq: int) -> Frame:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=False)
    return Frame(jpeg=buf.getvalue(), width=img.width, height=img.height, t=t, seq=seq)


def _draw_hollow_marker(
    img: Image.Image,
    cx: int,
    cy: int,
    rect: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    if rect is not None:
        x0, y0, x1, y1 = rect
        draw.rectangle((max(0, x0 - 2), max(0, y0 - 2), min(out.width - 1, x1 + 2), min(out.height - 1, y1 + 2)), outline=_MARKER_COLOR, width=2)
    # Hollow circle + outward ticks so button text at (cx, cy) stays readable.
    r = 14
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=_MARKER_COLOR, width=2)
    draw.line((cx - r - 6, cy, cx - 6, cy), fill=_MARKER_COLOR, width=2)
    draw.line((cx + 6, cy, cx + r + 6, cy), fill=_MARKER_COLOR, width=2)
    draw.line((cx, cy - r - 6, cx, cy - 6), fill=_MARKER_COLOR, width=2)
    draw.line((cx, cy + 6, cx, cy + r + 6), fill=_MARKER_COLOR, width=2)
    return out


def _fit_image(img: Image.Image, max_edge: int) -> tuple[Image.Image, float]:
    longest = max(img.width, img.height)
    if longest <= max_edge:
        return img, 1.0
    scale = max_edge / longest
    nw = max(1, int(round(img.width * scale)))
    nh = max(1, int(round(img.height * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS), scale


def prepare_risk_images(
    frame: Frame,
    cmd: Command,
    targets: Sequence[dict] = (),
    *,
    cfg: DeciderImageConfig,
) -> tuple[list[Frame], str]:
    """Build preprocessed Frame(s) and an image legend for SafetyGate.risk()."""
    if cfg.mode == "raw":
        return [frame], ""

    try:
        src = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    except Exception:
        return [frame], ""

    region = extract_target_region(cmd, targets)

    if cfg.mode == "downscale" or region is None:
        resized, scale = _fit_image(src, cfg.fallback_max_edge)
        note = "Image 1: full screen overview."
        if region is not None and cfg.draw_marker:
            (cx, cy), rect = region
            scx, scy = int(round(cx * scale)), int(round(cy * scale))
            srect = tuple(int(round(v * scale)) for v in rect) if rect is not None else None
            resized = _draw_hollow_marker(resized, scx, scy, srect)
            note = "Image 1: full screen overview (red marker = proposed action target)."
        return [_encode_jpeg(resized, quality=cfg.jpeg_quality, t=frame.t, seq=frame.seq)], note

    (cx, cy), rect = region
    cx = max(0, min(src.width - 1, cx))
    cy = max(0, min(src.height - 1, cy))

    # Image 1: downscaled overview with optional target marker.
    overview, scale = _fit_image(src, cfg.max_edge)
    if cfg.draw_marker:
        scx, scy = int(round(cx * scale)), int(round(cy * scale))
        srect = tuple(int(round(v * scale)) for v in rect) if rect is not None else None
        overview = _draw_hollow_marker(overview, scx, scy, srect)
    overview_frame = _encode_jpeg(overview, quality=cfg.jpeg_quality, t=frame.t, seq=frame.seq)

    # Image 2: full-resolution ROI crop biased upward to include dialog headings above buttons.
    rw = min(cfg.roi_width, src.width)
    rh = min(cfg.roi_height, src.height)
    x0 = max(0, min(src.width - rw, cx - rw // 2))
    y0 = max(0, min(src.height - rh, cy - int(round(rh * cfg.roi_y_bias))))
    roi = src.crop((x0, y0, x0 + rw, y0 + rh))
    if cfg.draw_marker:
        rrect = (rect[0] - x0, rect[1] - y0, rect[2] - x0, rect[3] - y0) if rect is not None else None
        roi = _draw_hollow_marker(roi, cx - x0, cy - y0, rrect)
    roi_frame = _encode_jpeg(roi, quality=cfg.roi_jpeg_quality, t=frame.t, seq=frame.seq)

    note = (
        "Image 1: full screen overview (red marker = target). "
        "Image 2: full-resolution zoom around the target."
        if cfg.draw_marker
        else "Image 1: full screen overview. Image 2: full-resolution zoom around the target."
    )
    return [overview_frame, roi_frame], note
