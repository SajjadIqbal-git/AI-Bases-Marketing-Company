"""Cinematic Real-World Footage + Premium Glassmorphism Promo Renderer (`glass_promo`).

Designed specifically for Windows Server 2022 (CPU-only, <=8GB RAM, $0 free mode):
- Uses filtered real-world corporate/Saudi stock footage when available (via Pixabay),
  gracefully blending with a refined dark-teal architectural skyline backdrop when offline.
- Renders crisp anti-aliased frosted glassmorphism cards, specular border reflections,
  subtle reflections/depth, and a horizontal numbered progress stepper (01 — 02 — 03).
- Preserves the real official company logo without distortion or invented claims.
- Generates subtle corporate ambient background music ducked under Edge-TTS narration,
  plus synchronized .srt / .ass subtitles and exact target duration.
"""

from __future__ import annotations

import logging
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from video_engine.config import frame_size
from video_engine.motion_graphics import has_arabic, shape_text, wrap_text
from video_engine.timeline import word_timings, write_ass, write_srt
from video_engine.ai_clients import synthesize_voice

logger = logging.getLogger("postroom.video_engine.glass_promo")

# Premium dark-teal / corporate navy palette
TEAL_DEEP = (6, 31, 38)
TEAL_MID = (11, 56, 66)
NAVY_DEEP = (12, 33, 58)
ACCENT_CYAN = (46, 196, 212)
ACCENT_SKY = (73, 165, 232)
WHITE = (255, 255, 255)
MUTED_LIGHT = (205, 226, 232)


@dataclass(frozen=True)
class GlassStep:
    num: str
    label: str
    title: str
    subtitle: str
    bars: tuple[float, ...]


DEFAULT_STEPS: tuple[GlassStep, ...] = (
    GlassStep(
        num="01",
        label="ACCOUNTING",
        title="Financial Accounting & Reporting",
        subtitle="Structured ledgers, clarity, and reliable periodic reporting.",
        bars=(0.38, 0.54, 0.68, 0.82),
    ),
    GlassStep(
        num="02",
        label="AUDITING",
        title="Independent Audit & Assurance",
        subtitle="Objective verification supporting governance and transparency.",
        bars=(0.45, 0.62, 0.74, 0.90),
    ),
    GlassStep(
        num="03",
        label="ADVISORY",
        title="Strategic Financial Advisory",
        subtitle="Informed planning for sustainable corporate growth.",
        bars=(0.42, 0.58, 0.79, 0.96),
    ),
)

ARABIC_STEPS: tuple[GlassStep, ...] = (
    GlassStep(
        num="01",
        label="المحاسبة",
        title="المحاسبة والتقارير المالية",
        subtitle="دفاتر منظمة ووضوح وتقارير دورية موثوقة.",
        bars=(0.38, 0.54, 0.68, 0.82),
    ),
    GlassStep(
        num="02",
        label="المراجعة",
        title="المراجعة المستقلة والتأكيد",
        subtitle="تحقق موضوعي يدعم الحوكمة والشفافية.",
        bars=(0.45, 0.62, 0.74, 0.90),
    ),
    GlassStep(
        num="03",
        label="الاستشارات",
        title="الاستشارات المالية الاستراتيجية",
        subtitle="تخطيط مدروس لتحقيق نمو مؤسسي مستدام.",
        bars=(0.42, 0.58, 0.79, 0.96),
    ),
)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _make_base_gradient(w: int, h: int) -> np.ndarray:
    """Create a rich dark-teal to corporate-navy cinematic backdrop gradient."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    r = TEAL_DEEP[0] * (1 - y) + NAVY_DEEP[0] * y + 8.0 * np.exp(-((x - 0.75) ** 2 + (y - 0.25) ** 2) / 0.18)
    g = TEAL_DEEP[1] * (1 - y) + NAVY_DEEP[1] * y + 36.0 * np.exp(-((x - 0.75) ** 2 + (y - 0.25) ** 2) / 0.18)
    b = TEAL_DEEP[2] * (1 - y) + NAVY_DEEP[2] * y + 40.0 * np.exp(-((x - 0.75) ** 2 + (y - 0.25) ** 2) / 0.18)
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def _build_architectural_bg(w: int, h: int) -> Image.Image:
    """Modern Saudi-inspired glass skyline establishing backdrop (guaranteed $0 local asset)."""
    base = Image.fromarray(_make_base_gradient(w, h), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Subtle diagonal ambient light beam
    d.polygon([(w * 0.58, 0), (w * 0.92, 0), (w * 0.65, h), (w * 0.25, h)], fill=(46, 196, 212, 18))

    # Perspective architectural towers (Riyadh / KAFD faceted glass motif)
    towers = [
        (0.03, 0.36, 0.10, 1.0, (14, 52, 66, 220)),
        (0.11, 0.28, 0.19, 1.0, (10, 44, 58, 235)),
        (0.18, 0.44, 0.25, 1.0, (18, 66, 80, 200)),
        # Iconic tapered center-right tower silhouette (Kingdom-inspired curve feel)
        (0.68, 0.12, 0.79, 1.0, (12, 48, 62, 240)),
        (0.79, 0.24, 0.89, 1.0, (16, 62, 76, 225)),
        (0.88, 0.34, 0.98, 1.0, (9, 38, 52, 235)),
    ]
    for x0, y0, x1, y1, col in towers:
        px0, py0, px1, py1 = int(w * x0), int(h * y0), int(w * x1), int(h * y1)
        d.rectangle([px0, py0, px1, py1], fill=col)
        # Subtle glass edge highlight
        d.line([(px0, py0), (px0, py1)], fill=(120, 220, 232, 42), width=2)
        d.line([(px0, py0), (px1, py0)], fill=(180, 240, 248, 55), width=2)
        # Faint horizontal floor lines
        step = max(14, int(h * 0.032))
        for fy in range(py0 + step, py1, step):
            d.line([(px0 + 6, fy), (px1 - 6, fy)], fill=(170, 230, 240, 22), width=1)

    # Subtle horizon glow
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([int(w * 0.22), int(h * 0.58), int(w * 0.86), int(h * 1.18)], fill=(46, 196, 212, 48))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=65))

    comp = Image.alpha_composite(base, glow)
    comp = Image.alpha_composite(comp, overlay)
    return comp


def _load_stock_backdrop_if_available(w: int, h: int, work: Path) -> Image.Image | None:
    """Optionally pull a clean corporate architecture photo from Pixabay; return None on any error."""
    try:
        from video_engine.ai_clients import pixabay_search_images
        import httpx

        hits = pixabay_search_images("modern corporate skyscraper glass office architecture", per_page=6)
        for h_item in hits:
            url = h_item.get("largeImageURL") or h_item.get("webformatURL")
            if not url:
                continue
            dst = work / "glass_bg_stock.jpg"
            r = httpx.get(url, timeout=15.0)
            if r.status_code == 200 and len(r.content) > 25_000:
                dst.write_bytes(r.content)
                img = Image.open(dst).convert("RGB")
                # Center-crop to target aspect
                iw, ih = img.size
                target_ar = w / h
                if iw / ih > target_ar:
                    nw = int(ih * target_ar)
                    left = (iw - nw) // 2
                    img = img.crop((left, 0, left + nw, ih))
                else:
                    nh = int(iw / target_ar)
                    top = (ih - nh) // 2
                    img = img.crop((0, top, iw, top + nh))
                img = img.resize((w, h), Image.Resampling.LANCZOS).convert("RGBA")
                # Apply unified dark-teal cinematic color grade overlay
                grade = Image.fromarray(_make_base_gradient(w, h), mode="RGB").convert("RGBA")
                grade.putalpha(168)
                graded = Image.alpha_composite(img, grade)
                return graded
    except Exception as exc:  # noqa: BLE001
        logger.info("Using local architectural dark-teal backdrop (%s).", exc)
    return None


def _draw_frosted_panel(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    radius: int = 24,
    fill_alpha: int = 58,
    blur_radius: int = 16,
    border_alpha: int = 130,
) -> None:
    """Composite a genuine frosted glassmorphism card over ``canvas`` (blur + specular edge)."""
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(canvas.width, x1), min(canvas.height, y1)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return

    # Drop shadow
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle([x0 + 4, y0 + 12, x1 + 4, y1 + 14], radius=radius, fill=(0, 8, 14, 115))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))
    canvas.alpha_composite(shadow)

    # Blurred underlying region
    crop = canvas.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius=blur_radius))
    tint = Image.new("RGBA", crop.size, (14, 58, 72, fill_alpha))
    frosted = Image.alpha_composite(crop, tint)

    # Subtle diagonal specular reflection
    refl = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    rd = ImageDraw.Draw(refl)
    cw, ch = crop.size
    rd.polygon([(0, 0), (int(cw * 0.52), 0), (int(cw * 0.22), ch), (0, ch)], fill=(255, 255, 255, 18))
    frosted = Image.alpha_composite(frosted, refl)

    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw, ch], radius=radius, fill=255)
    canvas.paste(frosted, (x0, y0), mask)

    # Crisp glass rim border
    edge = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ed = ImageDraw.Draw(edge)
    ed.rounded_rectangle([x0, y0, x1, y1], radius=radius, outline=(210, 245, 252, border_alpha), width=2)
    canvas.alpha_composite(edge)


def _draw_stepper(
    canvas: Image.Image,
    w: int,
    h: int,
    active_idx: int,
    progress: float,
    *,
    steps: tuple[GlassStep, ...] = DEFAULT_STEPS,
) -> None:
    """Draw the horizontal numbered progress indicator: 01 — 02 — 03."""
    d = ImageDraw.Draw(canvas)
    portrait = h > w
    ref = min(w, h)
    y = int(h * (0.145 if portrait else 0.115))
    x_positions = [int(w * (0.22 if portrait else 0.30)), int(w * 0.50), int(w * (0.78 if portrait else 0.70))]
    r = max(18, int(ref * 0.030))

    # Background rail
    d.line([(x_positions[0], y), (x_positions[-1], y)], fill=(180, 220, 230, 75), width=3)
    # Active progress rail fill
    fill_x = int(x_positions[0] + (x_positions[-1] - x_positions[0]) * max(0.0, min(1.0, progress)))
    d.line([(x_positions[0], y), (fill_x, y)], fill=(*ACCENT_CYAN, 235), width=4)

    font_num = _load_font(max(14, int(ref * 0.025)), bold=True)
    font_lbl = _load_font(max(12, int(ref * (0.022 if portrait else 0.019))), bold=True)

    for i, step in enumerate(steps):
        cx = x_positions[i]
        is_active = i == active_idx
        is_done = i < active_idx
        fill = (*ACCENT_CYAN, 240) if is_active else ((18, 92, 108, 225) if is_done else (10, 38, 48, 200))
        outline = (*WHITE, 235) if is_active else ((190, 230, 238, 120))
        d.ellipse([cx - r, y - r, cx + r, y + r], fill=fill, outline=outline, width=2)
        tw = d.textlength(step.num, font=font_num)
        d.text((cx - tw / 2, y - int(r * 0.58)), step.num, font=font_num, fill=(*WHITE, 255))
        lbl_txt = shape_text(step.label)
        lw = d.textlength(lbl_txt, font=font_lbl)
        lbl_col = (*WHITE, 245) if is_active else (*MUTED_LIGHT, 165)
        d.text((cx - lw / 2, y + r + 8), lbl_txt, font=font_lbl, fill=lbl_col)


def _synthesize_ambient_music(out_wav: Path, duration_s: float, sample_rate: int = 24000) -> Path:
    """Synthesize a gentle, royalty-free corporate dark-ambient pad WAV ($0, local)."""
    n = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)

    # Warm corporate minor-9th / major-add9 chord shimmer (C3-G3-B3-D4 / A2-E3-G3-C4)
    chords = [
        (130.81, 196.00, 246.94, 293.66),
        (110.00, 164.81, 196.00, 261.63),
        (146.83, 220.00, 261.63, 329.63),
        (130.81, 196.00, 246.94, 293.66),
    ]
    sig = np.zeros(n, dtype=np.float32)
    seg = max(1.0, duration_s / len(chords))
    for i, freqs in enumerate(chords):
        t0 = i * seg
        t1 = (i + 1) * seg
        env = np.clip((t - t0 + 0.6) / 1.2, 0.0, 1.0) * np.clip((t1 - t + 0.6) / 1.2, 0.0, 1.0)
        pad = np.zeros(n, dtype=np.float32)
        for f in freqs:
            pad += 0.25 * np.sin(2.0 * np.pi * f * t) + 0.08 * np.sin(2.0 * np.pi * (f * 2.002) * t)
        sig += pad * env

    # Global fade-in (0.8s) and fade-out (1.6s)
    fade_in = np.clip(t / 0.8, 0.0, 1.0)
    fade_out = np.clip((duration_s - t) / 1.6, 0.0, 1.0)
    sig *= fade_in * fade_out * 0.22

    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def _paste_logo_badge(canvas: Image.Image, logo_path: Path | None, cx: int, cy: int, max_w: int, max_h: int) -> None:
    if not logo_path or not logo_path.is_file():
        return
    try:
        logo = Image.open(logo_path).convert("RGBA")
    except OSError:
        return
    ratio = min(max_w / max(1, logo.width), max_h / max(1, logo.height))
    lw, lh = max(1, int(logo.width * ratio)), max(1, int(logo.height * ratio))
    logo = logo.resize((lw, lh), Image.Resampling.LANCZOS)

    pad_x, pad_y = 26, 16
    bx0, by0 = cx - lw // 2 - pad_x, cy - lh // 2 - pad_y
    bx1, by1 = cx + lw // 2 + pad_x, cy + lh // 2 + pad_y
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=18, fill=(255, 255, 255, 244))
    canvas.alpha_composite(logo, (cx - lw // 2, cy - lh // 2))


def _resolve_tenant_branding(company: dict[str, Any] | None, locked_tagline: str = "") -> tuple[str, str, str, Path | None]:
    """Resolve (company_name, website, tagline, logo_path) strictly for the given tenant.

    Never falls back to another company's name, website, or logo.
    """
    c = company or {}
    company_name = str(c.get("company_name") or "Your Company").strip()
    from video_engine.storyboard_director import _sanitize_website

    website = _sanitize_website(str(c.get("website") or ""))
    tagline = (locked_tagline or str(c.get("tagline") or "")).strip()

    logo_path: Path | None = None
    explicit = str(c.get("logo_path") or "").strip()
    if explicit and Path(explicit).is_file():
        logo_path = Path(explicit)
    elif c.get("id"):
        try:
            import db
            asset = db.get_active_brand_asset(int(c["id"]), "logo")
            if asset and asset.get("storage_key") and Path(asset["storage_key"]).is_file():
                logo_path = Path(asset["storage_key"])
        except Exception:  # noqa: BLE001
            logo_path = None
    return company_name, website, tagline, logo_path


def render_glass_promo(
    *,
    company: dict[str, Any] | None,
    brief: str,
    output_path: Path,
    work_dir: Path | None = None,
    seconds: float = 15.0,
    aspect_ratio: str = "16:9",
    language: str = "en",
    voice_gender: str = "male",
    locked_voiceover: str = "",
    locked_tagline: str = "",
    fps: int = 25,
) -> dict[str, Any]:
    """Render a complete Glassmorphism Promo MP4 + SRT + ASS with exact target duration."""
    from video.composer import ffmpeg_bin

    company_name, website, tagline, logo_path = _resolve_tenant_branding(company, locked_tagline=locked_tagline)

    w, h = frame_size(aspect_ratio)
    target_s = max(5.0, float(seconds))
    n_frames = int(round(target_s * fps))

    work = work_dir or output_path.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Script & voiceover (respect locked_voiceover verbatim!)
    if locked_voiceover.strip():
        script = locked_voiceover.strip()
    else:
        script = (
            f"{company_name}. "
            f"Accounting, independent audit, and strategic advisory for Saudi business leaders. "
            f"{tagline}"
        )

    voice_wav = work / "voiceover.wav"
    voice_seconds = synthesize_voice(script, voice_wav, language=language, gender=voice_gender)
    words, _loudness, _method = word_timings(voice_wav, script, language=language)

    # 2. Subtitles (.srt + .ass)
    srt_path = output_path.with_suffix(".srt")
    ass_path = output_path.with_suffix(".ass")
    write_srt(words, srt_path)
    write_ass(words, ass_path, width=w, height=h, language=language, accent=ACCENT_CYAN)

    # 3. Background ambient corporate music (ducked under voiceover)
    music_wav = work / "ambient_music.wav"
    _synthesize_ambient_music(music_wav, target_s)

    # 4. Base real-world corporate stock (optional) or dark-teal architectural backdrop
    base_bg = _load_stock_backdrop_if_available(w, h, work) or _build_architectural_bg(w, h)
    # Pre-scale slightly for smooth slow Ken Burns zoom (1.00 -> 1.07)
    kb_w, kb_h = int(w * 1.08), int(h * 1.08)
    base_kb = base_bg.resize((kb_w, kb_h), Image.Resampling.BICUBIC)

    # Fonts scaled by min(w, h) so 16:9 stays identical while 9:16 portrait fits cleanly without clipping
    ref = min(w, h)
    portrait_mode = h > w
    active_steps = ARABIC_STEPS if language == "ar" else DEFAULT_STEPS
    f_eyebrow = _load_font(max(14, int(ref * 0.022)), bold=True)
    f_hero = _load_font(max(30, int(ref * 0.068)), bold=True)
    f_sub = _load_font(max(18, int(ref * 0.032)), bold=False)
    f_card_num = _load_font(max(16, int(ref * 0.026)), bold=True)
    f_card_title = _load_font(max(24, int(ref * 0.048)), bold=True)
    f_card_body = _load_font(max(16, int(ref * 0.028)), bold=False)
    f_end_name = _load_font(max(24, int(ref * 0.044)), bold=True)
    f_end_tag = _load_font(max(18, int(ref * 0.031)), bold=False)
    f_end_url = _load_font(max(16, int(ref * 0.026)), bold=True)
    f_cap = _load_font(max(18, int(ref * 0.030)), bold=True)

    # Subtitle chunks (max ~7 words) for clean burned-in bottom captions
    chunks: list[tuple[float, float, str]] = []
    if words:
        buf: list[Any] = []
        for wd in words:
            buf.append(wd)
            if len(buf) >= 7 or str(wd.text).endswith((".", "!", "?", ",")):
                chunks.append((float(buf[0].start), float(buf[-1].end) + 0.15, " ".join(str(x.text) for x in buf)))
                buf = []
        if buf:
            chunks.append((float(buf[0].start), float(buf[-1].end) + 0.25, " ".join(str(x.text) for x in buf)))

    # Scene schedule scaled proportionally to target_s
    t_open_end = target_s * 0.19     # 0.0 - 2.85s
    t_step1_end = target_s * 0.40    # 2.85 - 6.0s
    t_step2_end = target_s * 0.60    # 6.0 - 9.0s
    t_step3_end = target_s * 0.79    # 9.0 - 11.85s
    # 11.85 - 15.0s: dark-teal brand reveal end card

    silent_mp4 = work / "glass_silent.mp4"
    enc_cmd = [
        ffmpeg_bin(), "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-threads", "2", "-movflags", "+faststart", str(silent_mp4),
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for fi in range(n_frames):
            t = fi / fps
            p_all = fi / max(1, n_frames - 1)

            # Smooth Ken Burns crop
            scale_k = 1.0 - 0.06 * p_all
            cw, ch = int(kb_w * scale_k), int(kb_h * scale_k)
            left = int((kb_w - cw) * (0.35 + 0.30 * p_all))
            top = int((kb_h - ch) * 0.45)
            frame = base_kb.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BILINEAR)

            if t < t_open_end:
                # Opening establishing shot with clean hero frosted glass card
                k = _ease_out_cubic(t / 0.8)
                slide_y = int((1.0 - k) * 26)
                card_box = (int(w * 0.10), int(h * 0.28) + slide_y, int(w * 0.74), int(h * 0.68) + slide_y)
                _draw_frosted_panel(frame, card_box, radius=26, fill_alpha=68, blur_radius=14)
                d = ImageDraw.Draw(frame)
                d.rounded_rectangle([card_box[0] + 38, card_box[1] + 32, card_box[0] + 282, card_box[1] + 64], radius=16, fill=(*ACCENT_CYAN, 230))
                d.text((card_box[0] + 54, card_box[1] + 37), "SAUDI ARABIA  ·  CPAs", font=f_eyebrow, fill=(*TEAL_DEEP, 255))
                d.text((card_box[0] + 38, card_box[1] + 84), company_name, font=f_hero, fill=(*WHITE, 255))
                d.text((card_box[0] + 38, card_box[1] + 158), "Accounting  ·  Auditing  ·  Financial Advisory", font=f_sub, fill=(*MUTED_LIGHT, 240))
                # Corner logo badge (single clean instance)
                _paste_logo_badge(frame, logo_path, int(w * 0.85), int(h * 0.12), int(w * 0.18), int(h * 0.09))

            elif t < t_step3_end:
                # Middle sequence with top horizontal stepper 01 — 02 — 03
                if t < t_step1_end:
                    idx = 0
                    local_t = t - t_open_end
                    local_dur = max(0.5, t_step1_end - t_open_end)
                elif t < t_step2_end:
                    idx = 1
                    local_t = t - t_step1_end
                    local_dur = max(0.5, t_step2_end - t_step1_end)
                else:
                    idx = 2
                    local_t = t - t_step2_end
                    local_dur = max(0.5, t_step3_end - t_step2_end)

                step_prog = (t - t_open_end) / max(0.1, t_step3_end - t_open_end)
                _draw_stepper(frame, w, h, idx, step_prog, steps=active_steps)
                if portrait_mode:
                    _paste_logo_badge(frame, logo_path, w // 2, int(h * 0.062), int(w * 0.34), int(h * 0.055))
                else:
                    _paste_logo_badge(frame, logo_path, int(w * 0.11), int(h * 0.115), int(w * 0.14), int(h * 0.07))

                step = active_steps[idx]
                k_in = _ease_out_cubic(local_t / 0.45)
                slide_x = int((1.0 - k_in) * 42)
                if portrait_mode:
                    card_box = (int(w * 0.08) + slide_x, int(h * 0.24), int(w * 0.92) + slide_x, int(h * 0.54))
                else:
                    card_box = (int(w * 0.09) + slide_x, int(h * 0.28), int(w * 0.62) + slide_x, int(h * 0.72))
                _draw_frosted_panel(frame, card_box, radius=24, fill_alpha=72, blur_radius=16)

                d = ImageDraw.Draw(frame)
                is_ar_step = language == "ar" or has_arabic(step.title) or has_arabic(step.subtitle)
                card_max_w = max(120.0, (card_box[2] - card_box[0]) - 82.0)
                if is_ar_step:
                    d.rounded_rectangle([card_box[2] - 36, card_box[1] + 34, card_box[2] - 28, card_box[3] - 34], radius=4, fill=(*ACCENT_CYAN, 255))
                else:
                    d.rounded_rectangle([card_box[0] + 28, card_box[1] + 34, card_box[0] + 36, card_box[3] - 34], radius=4, fill=(*ACCENT_CYAN, 255))
                num_txt = shape_text(f"{step.num}  /  {step.label}")
                nx = (card_box[2] - 54 - d.textlength(num_txt, font=f_card_num)) if is_ar_step else (card_box[0] + 54)
                d.text((nx, card_box[1] + 34), num_txt, font=f_card_num, fill=(*ACCENT_CYAN, 255))
                title_lines = wrap_text(d, step.title, f_card_title, card_max_w, max_lines=2 if portrait_mode else 1)
                title_y = card_box[1] + 74
                title_step = max(36, int(ref * (0.068 if is_ar_step else 0.060)))
                for li, tln in enumerate(title_lines):
                    tx = (card_box[2] - 54 - d.textlength(tln, font=f_card_title)) if is_ar_step else (card_box[0] + 54)
                    d.text((tx, title_y + li * title_step), tln, font=f_card_title, fill=(*WHITE, 255))
                sub_y = title_y + max(1, len(title_lines)) * title_step + (18 if is_ar_step else 14)
                sub_lines = wrap_text(d, step.subtitle, f_card_body, card_max_w, max_lines=3 if portrait_mode else 2)
                sub_step = max(24, int(ref * (0.044 if is_ar_step else 0.038)))
                for li, ln in enumerate(sub_lines):
                    sx = (card_box[2] - 54 - d.textlength(ln, font=f_card_body)) if is_ar_step else (card_box[0] + 54)
                    d.text((sx, sub_y + li * sub_step), ln, font=f_card_body, fill=(*MUTED_LIGHT, 240))

                # Frosted translucent chart panel (stacked below card on 9:16 portrait, side-by-side on 16:9)
                if portrait_mode:
                    chart_box = (int(w * 0.14), int(h * 0.58), int(w * 0.86), int(h * 0.78))
                else:
                    chart_box = (int(w * 0.66), int(h * 0.30), int(w * 0.91), int(h * 0.70))
                _draw_frosted_panel(frame, chart_box, radius=22, fill_alpha=54, blur_radius=14)
                dc = ImageDraw.Draw(frame)
                bar_anim = _smoothstep(min(1.0, local_t / max(0.8, local_dur * 0.55)))
                pad_c = 36
                n_bars = max(1, len(step.bars))
                inner_cw = max(60, (chart_box[2] - chart_box[0]) - pad_c * 2)
                gap = max(12, int(inner_cw * 0.06))
                bw = max(16, int((inner_cw - gap * (n_bars - 1)) / n_bars))
                total_bars_w = n_bars * bw + (n_bars - 1) * gap
                bx_start = chart_box[0] + (chart_box[2] - chart_box[0] - total_bars_w) // 2
                base_y = chart_box[3] - 42
                max_bh = int((chart_box[3] - chart_box[1]) * 0.62)
                for bi, frac in enumerate(step.bars):
                    bh = int(max_bh * frac * bar_anim)
                    x0 = bx_start + bi * (bw + gap)
                    col = (*ACCENT_CYAN, 235) if bi == len(step.bars) - 1 else (*ACCENT_SKY, 185)
                    dc.rounded_rectangle([x0, base_y - bh, x0 + bw, base_y], radius=8, fill=col)

            else:
                # Closing brand reveal end card (responsive wrapping + Arabic RTL shaping + validated website pill)
                local_t = t - t_step3_end
                k = _ease_out_cubic(local_t / 0.55)
                fade = Image.new("RGBA", (w, h), (*TEAL_DEEP, int(195 * k)))
                frame = Image.alpha_composite(frame, fade)
                portrait = h > w
                square = abs(w - h) < min(w, h) * 0.15
                if portrait:
                    end_box = (int(w * 0.08), int(h * 0.22), int(w * 0.92), int(h * 0.78))
                elif square:
                    end_box = (int(w * 0.10), int(h * 0.18), int(w * 0.90), int(h * 0.78))
                else:
                    end_box = (int(w * 0.20), int(h * 0.18), int(w * 0.80), int(h * 0.78))
                _draw_frosted_panel(frame, end_box, radius=30, fill_alpha=64, blur_radius=18, border_alpha=155)
                box_w = end_box[2] - end_box[0]
                inner_max_w = max(140.0, box_w - 64.0)
                _paste_logo_badge(frame, logo_path, w // 2, int(end_box[1] + (end_box[3] - end_box[1]) * 0.29), int(box_w * 0.56), int((end_box[3] - end_box[1]) * 0.24))
                d = ImageDraw.Draw(frame)
                y_cur = int(end_box[1] + (end_box[3] - end_box[1]) * 0.50)
                for ln in wrap_text(d, company_name, f_end_name, inner_max_w, max_lines=2):
                    nw = d.textlength(ln, font=f_end_name)
                    d.text((w / 2 - nw / 2, y_cur), ln, font=f_end_name, fill=(*WHITE, 255))
                    y_cur += max(40, int(min(w, h) * 0.088))
                y_cur += max(12, int(min(w, h) * 0.022))
                for ln in wrap_text(d, tagline, f_end_tag, inner_max_w, max_lines=3):
                    tw = d.textlength(ln, font=f_end_tag)
                    d.text((w / 2 - tw / 2, y_cur), ln, font=f_end_tag, fill=(*MUTED_LIGHT, 240))
                    y_cur += max(38, int(min(w, h) * 0.068))
                if website:
                    site_txt = shape_text(website)
                    uw = d.textlength(site_txt, font=f_end_url)
                    pill_x0, pill_x1 = int(w / 2 - uw / 2 - 28), int(w / 2 + uw / 2 + 28)
                    pill_y0 = min(end_box[3] - int(h * 0.07), y_cur + int(min(w, h) * 0.025))
                    pill_y1 = pill_y0 + max(36, int(h * 0.055))
                    d.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=22, fill=(*ACCENT_CYAN, 235))
                    d.text((w / 2 - uw / 2, pill_y0 + int((pill_y1 - pill_y0) * 0.20)), site_txt, font=f_end_url, fill=(*TEAL_DEEP, 255))

            # Clean bottom safe-zone caption bar (Arabic-shaped and wrapped safely inside frame width)
            active_cap = next((txt for s, e, txt in chunks if s <= t <= e), "")
            if active_cap:
                dc = ImageDraw.Draw(frame)
                max_cap_w = w * 0.86
                shaped_cap = shape_text(active_cap)
                cw_txt = dc.textlength(shaped_cap, font=f_cap)
                if cw_txt > max_cap_w:
                    cap_lines = wrap_text(dc, active_cap, f_cap, max_cap_w, max_lines=2)
                    shaped_cap = cap_lines[0] if cap_lines else shaped_cap
                    cw_txt = dc.textlength(shaped_cap, font=f_cap)
                px0, px1 = int(w / 2 - cw_txt / 2 - 24), int(w / 2 + cw_txt / 2 + 24)
                py0, py1 = int(h * 0.84), int(h * 0.915)
                dc.rounded_rectangle([px0, py0, px1, py1], radius=14, fill=(4, 22, 28, 200))
                dc.text((w / 2 - cw_txt / 2, py0 + int((py1 - py0) * 0.20)), shaped_cap, font=f_cap, fill=(*WHITE, 255))

            proc.stdin.write(frame.convert("RGB").tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.wait(timeout=180) != 0:
            raise RuntimeError(f"FFmpeg video encode failed: {stderr[-400:]}")
    finally:
        if proc.poll() is None:
            proc.kill()

    # 5. Mix voiceover + ducked subtle corporate ambient music, trim to EXACT target_s
    mix_cmd = [
        ffmpeg_bin(), "-y",
        "-i", str(silent_mp4),
        "-i", str(voice_wav),
        "-i", str(music_wav),
        "-filter_complex",
        (
            f"[1:a]apad=whole_dur={target_s:.2f},atrim=0:{target_s:.2f},asetpts=PTS-STARTPTS[vo];"
            f"[2:a]volume=0.14,atrim=0:{target_s:.2f},asetpts=PTS-STARTPTS[bg];"
            f"[vo][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]"
        ),
        "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "24000",
        "-t", f"{target_s:.2f}",
        "-movflags", "+faststart",
        str(output_path),
    ]
    res = subprocess.run(mix_cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg audio mix failed: {res.stderr[-400:]}")

    # Clean intermediate silent file
    try:
        silent_mp4.unlink(missing_ok=True)
    except OSError:
        pass

    return {
        "output_path": str(output_path),
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "voice_seconds": round(voice_seconds, 2),
        "target_seconds": target_s,
        "script": script,
        "tagline": tagline,
        "style": "glass_promo",
        "width": w,
        "height": h,
        "fps": fps,
    }
