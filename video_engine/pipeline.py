"""The $0 scene-video pipeline, from a written brief to a finished MP4 (no paid API is ever called):

1. **Plan** - script + scenes from the free LLM chain (:func:`video_engine.ai_clients.free_chat`: Gemini models,
   then Cloudflare models). If every writer is down, an offline script is built from the brief and the
   company profile (:func:`offline_script`).
2. **Visuals** - realistic style only: stock footage / AI stills / library photos per scene
   (:func:`video_engine.renderers.realistic.realistic_visuals`); 2D and 3D draw their own sets.
3. **Voice** - free voice chain: Gemini TTS models, Cloudflare Aura (English), offline Piper.
4. **Timing** - local whisper word timestamps (audio-envelope timing if whisper fails).
5. **Render** - the style's background feeder + titles, chips, karaoke captions, invoice and end card.
   If the realistic visuals or the 3D browser fail, the video is rendered in the 2D style (fully local).
6. **Subtitles / mix** - ``.ass`` + ``.srt`` sidecars, then voice + ducked music.

Everything except the final MP4 and its sidecars lives in a work folder (``<out>/`` without the extension)
so a re-run - for example after a quota error - resumes with the saved plan, visuals and voice.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from video_engine import compositor
from video_engine.ai_clients import Footage, free_chat, synthesize_voice
from video_engine.config import STYLES, accent_rgb, frame_size
from video_engine.errors import FreeVideoError
from video_engine.renderers import make_feeder
from video_engine.timeline import build_scene_timeline, word_timings, write_ass, write_srt, write_timeline_json

logger = logging.getLogger("postroom.video_engine.pipeline")


@dataclass
class FreeVideoResult:
    """What :func:`render_scene_video` produced."""

    path: Path
    seconds: float  # voice length
    script: str
    credits: str
    sources: list[str]  # visual source per scene (realistic style)
    style: str = "realistic"  # style actually rendered (may be "2d" after a fallback)
    cost_usd: float = 0.0
    thumbnail_path: Path | None = None
    qc_report: dict[str, Any] | None = None
    production_plan_used: bool = False


_BRIEF_LEAD = re.compile(r"^(please\s+)?(create|make|write|produce|generate|explain|describe|show|tell\s+(people|viewers)\s+about)"
                         r"(\s+(a|an|the))?(\s+(short|quick|marketing|promo(tional)?|social))*(\s+(video|reel|clip|ad))?"
                         r"(\s+(about|on|for|explaining))?\s+", re.IGNORECASE)


def offline_script(brief: str, company: dict[str, Any] | None, language: str = "en") -> str:
    """A plain spoken script built without any AI (used only when every free script writer is unavailable):
    the brief's topic, what the company does and offers, and its call to action."""
    c = company or {}
    name = str(c.get("company_name") or "").strip()
    topic = _BRIEF_LEAD.sub("", " ".join((brief or "").split())).strip().rstrip(".!?")
    topic = re.split(r"(?<=[.!?])\s+", topic)[0][:160] if topic else ""
    if language == "ar":
        parts = [f"هل تحتاج إلى مساعدة في {topic}؟" if topic else "", f"{name} هنا لمساعدتك." if name else "",
                 str(c.get("what_they_do") or "").strip(), str(c.get("offer") or "").strip(),
                 str(c.get("cta") or "").strip() or "تواصل معنا اليوم."]
    else:
        parts = [f"Need help with {topic}?" if topic else "", f"{name} is here to help." if name else "",
                 str(c.get("what_they_do") or "").strip(), str(c.get("offer") or "").strip(),
                 str(c.get("cta") or "").strip() or "Talk to us today."]
    sentences = [x if x[-1:] in ".!?؟" else x + "." for x in (p.strip() for p in parts) if x]
    return " ".join(sentences)


def _plan(work: Path, *, company: dict[str, Any] | None, brief: str, seconds: float, language: str) -> Any:
    """Script + scenes (cached in ``work/plan.json``)."""
    from video.animated.studio3d import StudioPlan, plan_beats

    plan_file = work / "plan.json"
    if plan_file.is_file():
        return StudioPlan.from_json(plan_file.read_text(encoding="utf-8"))
    plan = plan_beats(chat=free_chat(), company=company, prompt=brief, seconds=seconds, language=language,
                      words_per_second=2.4, with_visuals=True,
                      fallback_script=offline_script(brief, company, language))
    plan = replace(plan, beats=tuple(replace(b, set_name=f"scene{i}") for i, b in enumerate(plan.beats)))
    plan_file.write_text(plan.to_json(), encoding="utf-8")
    return plan


def render_scene_video(
    *,
    company: dict[str, Any] | None,
    brief: str,
    output_path: Path,
    aspect_ratio: str = "9:16",
    seconds: float = 30.0,
    language: str = "en",
    voice_gender: str = "male",
    style: str = "realistic",
    character: str | None = None,
    work_dir: Path | None = None,
    music: Path | None = None,
    keep_work: bool = True,
    strict_style: bool = True,
    locked_voiceover: str = "",
    locked_tagline: str = "",
    production_plan: Any = None,
    voiceover_enabled: bool = True,
    subtitle_language: str | None = None,
) -> FreeVideoResult:
    """Make one scene video.

    ``style``: "realistic" (stock footage / stills), "2d" (flat-vector sets + 2D character) or "3d" (low-poly
    Three.js sets + 3D character). ``character``: "male" | "female" (default: the voice's gender).
    Written next to ``output_path``: ``<name>_timeline.json``, ``<name>.ass`` / ``.srt`` and
    ``<name>_credits.txt``. ``keep_work=False`` deletes the work folder afterwards."""
    from video.animated.studio3d import PRINT_SECONDS

    style = (style or "realistic").lower()
    if style not in STYLES:
        raise FreeVideoError(f"Unknown style {style!r}: use {', '.join(STYLES)}.")
    if style == "commercial_3d":
        from video_engine.production_engine import produce_commercial_video
        from video_engine.qc_engine import extract_thumbnail, run_quality_control
        from video_engine.requirements_engine import extract_video_requirements

        w, h = frame_size(aspect_ratio)
        p3 = produce_commercial_video(
            company=company or {},
            brief=brief,
            output_path=output_path,
            work_dir=work_dir,
            duration=float(seconds),
            width=w,
            height=h,
            fps=24,
            language=language,
            voice_gender=voice_gender,
            locked_voiceover=locked_voiceover,
            locked_tagline=locked_tagline,
            music=music,
        )
        thumb = output_path.with_name(f"{output_path.stem}_thumb.png")
        try:
            extract_thumbnail(output_path, thumb, at_seconds=min(4.5, max(0.5, float(seconds) * 0.38)))
        except Exception:  # noqa: BLE001
            thumb = None
        req = extract_video_requirements(
            brief,
            company=company,
            ui_video_mode="commercial_3d",
            ui_animation_style="",
            ui_duration=int(round(seconds)),
            ui_aspect_ratio=aspect_ratio,
        )
        qc = run_quality_control(
            output_path,
            req,
            actual_style="commercial_3d",
            srt_path=p3.get("srt_path"),
            ass_path=p3.get("ass_path"),
            thumbnail_path=thumb if thumb and thumb.is_file() else None,
        )
        return FreeVideoResult(
            output_path,
            float(p3["voice_seconds"]),
            str(p3.get("script") or brief),
            "",
            ["commercial_3d"],
            style="commercial_3d",
            thumbnail_path=thumb if thumb and thumb.is_file() else None,
            qc_report=qc,
            production_plan_used=production_plan is not None,
        )
    if style == "glass_promo":
        from video_engine.qc_engine import extract_thumbnail, run_quality_control
        from video_engine.renderers.glass_promo import render_glass_promo
        from video_engine.requirements_engine import extract_video_requirements

        gp = render_glass_promo(
            company=company,
            brief=brief,
            output_path=output_path,
            work_dir=work_dir,
            seconds=float(seconds),
            aspect_ratio=aspect_ratio,
            language=language,
            voice_gender=voice_gender,
            locked_voiceover=locked_voiceover,
            locked_tagline=locked_tagline,
        )
        thumb = output_path.with_name(f"{output_path.stem}_thumb.png")
        try:
            extract_thumbnail(output_path, thumb, at_seconds=min(4.5, max(0.5, float(seconds) * 0.3)))
        except Exception:  # noqa: BLE001
            thumb = None
        req = extract_video_requirements(
            brief,
            company=company,
            ui_video_mode="glass_promo",
            ui_animation_style="",
            ui_duration=int(round(seconds)),
            ui_aspect_ratio=aspect_ratio,
        )
        qc = run_quality_control(
            output_path,
            req,
            actual_style="glass_promo",
            srt_path=gp.get("srt_path"),
            ass_path=gp.get("ass_path"),
            thumbnail_path=thumb if thumb and thumb.is_file() else None,
        )
        return FreeVideoResult(
            output_path,
            float(gp["voice_seconds"]),
            str(gp["script"]),
            "",
            ["glass_promo"],
            style="glass_promo",
            thumbnail_path=thumb if thumb and thumb.is_file() else None,
            qc_report=qc,
            production_plan_used=production_plan is not None,
        )
    work = work_dir or output_path.with_suffix("")
    voice = work / "voiceover.wav"
    work.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pruned = compositor.prune_cache()
    if pruned:
        logger.info("Removed %d old cached downloads", pruned)

    plan = _plan(work, company=company, brief=brief, seconds=seconds, language=language)

    footage: list[Footage] = []
    backdrops: dict[str, Path] = {}
    if style == "realistic":
        from video_engine.renderers.realistic import realistic_visuals

        try:
            footage, backdrops = realistic_visuals(plan, aspect_ratio, work)
        except FreeVideoError as exc:
            if strict_style:
                raise FreeVideoError(
                    f"Realistic visuals unavailable ({exc}). Not silently falling back to 2D animation."
                ) from exc
            logger.warning("Realistic visuals unavailable (%s); rendering in the 2D style instead.", exc)
            style = "2d"

    effective_sub_lang = (
        subtitle_language.strip().lower()
        if subtitle_language is not None
        else (language if voiceover_enabled else "none")
    )
    if not voiceover_enabled:
        voice_seconds = float(seconds)
        words, loudness, method = [], [], "disabled"
        logger.info("Scene video: voiceover disabled; skipping TTS synthesis (%.1fs)", voice_seconds)
    elif voice.is_file():
        from video.voiceover import validate_wav_bytes

        voice_seconds = float(validate_wav_bytes(voice.read_bytes())[0])
        words, loudness, method = word_timings(voice, plan.script, language=language)
    else:
        voice_seconds = synthesize_voice(plan.script, voice, language=language, gender=voice_gender)
        words, loudness, method = word_timings(voice, plan.script, language=language)
    logger.info("Scene video: %d words timed via %s, %.1fs voice", len(words), method, voice_seconds)
    silent = work / "silent.mp4"

    def render(style: str) -> None:
        tl = build_scene_timeline(plan=plan, words=words, loudness=loudness, audio_seconds=voice_seconds,
                                  company=company, aspect_ratio=aspect_ratio, backdrops=backdrops, style=style,
                                  target_seconds=float(seconds))
        feeder = make_feeder(style, tl, character=character or voice_gender, ffmpeg_exe=compositor.ffmpeg_exe(),
                             print_seconds=PRINT_SECONDS)
        write_timeline_json(tl, output_path.with_name(f"{output_path.stem}_timeline.json"))
        compositor.encode(tl, silent, feeder=feeder)

    try:
        render(style)
    except Exception as exc:  # noqa: BLE001 - 3D needs a working headless browser; 2D is fully local
        if style != "3d":
            raise
        if strict_style:
            compositor.cleanup(silent)
            raise FreeVideoError(
                f"3D render failed ({exc}). Not silently falling back to 2D animation."
            ) from exc
        logger.warning("3D render failed (%s); rendering in the 2D style instead.", exc)
        compositor.cleanup(silent)
        style = "2d"
        render(style)

    width, height = frame_size(aspect_ratio)
    if effective_sub_lang in ("en", "ar") and words:
        write_ass(words, output_path.with_suffix(".ass"), width=width, height=height, language=effective_sub_lang,
                  accent=accent_rgb(company))
        write_srt(words, output_path.with_suffix(".srt"))

    compositor.mix_audio(silent, voice if voiceover_enabled else None, output_path, voice_seconds=voice_seconds, music=music)
    from video_engine.renderers.realistic import credits_line

    credits = credits_line(footage)
    output_path.with_name(f"{output_path.stem}_credits.txt").write_text(credits, encoding="utf-8")
    compositor.cleanup(silent)  # the big intermediate; plan / voice stay cached unless keep_work=False
    if not keep_work and work_dir is None:
        compositor.cleanup(work)
    return FreeVideoResult(
        output_path,
        voice_seconds,
        plan.script,
        credits,
        [f.source for f in footage],
        style=style,
        production_plan_used=production_plan is not None,
    )


__all__ = ["FreeVideoResult", "offline_script", "render_scene_video"]
