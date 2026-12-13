"""Make a marketing video for $0: describe the scenario, get a finished MP4 + captions for every platform.

    python scripts/make_free_video.py scene --brief "Riyadh SME owner worried about ZATCA e-invoicing..." \
        --style 2d --aspect 9:16 --seconds 30 --out blueledger-einvoicing.mp4 --captions --export

    python scripts/make_free_video.py captions --video blueledger-einvoicing.mp4 --brief "ZATCA e-invoicing"

    python scripts/make_free_video.py check [--deep]   # test every free service + FFmpeg (no paid call)

This process blanks OPENAI_API_KEY and FAL_KEY before doing anything, so no paid API can be reached (.env is
not changed). All the work is done by the ``video_engine`` package.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from video_engine import config  # noqa: E402

config.load_env()
config.lock_paid_apis()
config.apply_small_server_defaults()


def _company(company_id: int | None) -> dict | None:
    if not company_id:
        return None
    import db

    return db.get_company(company_id)


def _captions(company: dict | None, script: str, topic: str, lang: str, video: Path, export: bool) -> None:
    from video_engine.captions import generate_platform_captions, write_captions
    from video_engine.compositor import export_platform_versions

    posts = generate_platform_captions(company=company, script=script, topic=topic, language=lang)
    print("captions ->", write_captions(posts, video), "(+ .txt, .json)")
    if export:
        for p, f in export_platform_versions(video, video.parent / f"{video.stem}_platforms").items():
            print(f"  {p:15s} {f}")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scene", help="scene video from a scenario (realistic, 2D or 3D style)")
    s.add_argument("--brief", required=True)
    s.add_argument("--style", default="realistic", choices=list(config.STYLES),
                   help="realistic = stock footage / free AI stills; 2d = flat-vector sets + 2D character; "
                        "3d = low-poly 3D sets + 3D character (headless Edge/Chrome, CPU)")
    s.add_argument("--character", default=None, choices=list(config.CHARACTERS),
                   help="2D / 3D character (default: same as --voice)")
    s.add_argument("--aspect", default="9:16", choices=list(config.ASPECTS))
    s.add_argument("--seconds", type=float, default=30)
    s.add_argument("--lang", default="en", choices=list(config.LANGUAGES))
    s.add_argument("--voice", default="male", choices=list(config.CHARACTERS))
    s.add_argument("--company", type=int, default=None, help="company id in the app database (brand, logo, CTA)")
    s.add_argument("--out", required=True)
    s.add_argument("--captions", action="store_true", help="also write captions for every platform")
    s.add_argument("--export", action="store_true", help="also export platform sizes (1080x1920 / 1920x1080)")
    s.add_argument("--clean", action="store_true",
                   help="delete the work folder (plan, voice) afterwards; default keeps it so a re-run is instant")
    k = sub.add_parser("check", help="test FFmpeg and every free service key in .env")
    k.add_argument("--deep", action="store_true",
                   help="also run one Cloudflare Llama reply, one FLUX image and one 3D browser frame (all free)")
    c = sub.add_parser("captions", help="captions (+ platform exports) for an existing video")
    c.add_argument("--video", required=True)
    c.add_argument("--brief", default="")
    c.add_argument("--script", default="", help="voiceover text (default: the video's plan.json if present)")
    c.add_argument("--lang", default="en", choices=list(config.LANGUAGES))
    c.add_argument("--company", type=int, default=None)
    c.add_argument("--export", action="store_true")
    return ap


def main() -> None:
    a = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs can carry API keys (Pixabay)
    if a.cmd == "check":
        from video_engine.health import check_services

        res = check_services(deep=a.deep)
        for name, status in res.items():
            print(f"  {name:15s} {status}")
        sys.exit(1 if any(v.startswith("FAILED") for v in res.values()) else 0)
    company = _company(a.company)
    if a.cmd == "scene":
        from video_engine.ai_clients import available_sources
        from video_engine.pipeline import render_scene_video

        if a.style == "realistic":
            print("free visual sources:", available_sources() or ["local clips/photos only (add PIXABAY_API_KEY for footage)"])
        else:
            print(f"style {a.style}: sets and character are drawn locally (no stock footage needed)")
        out = Path(a.out).resolve()
        res = render_scene_video(company=company, brief=a.brief, output_path=out, aspect_ratio=a.aspect,
                                 seconds=a.seconds, language=a.lang, voice_gender=a.voice, style=a.style,
                                 character=a.character, keep_work=not a.clean)
        if res.style != a.style:
            print(f"note: {a.style} was unavailable, so the video was rendered in the {res.style} style")
        print(f"video -> {res.path} ({res.style}, {res.seconds:.1f}s voice, visuals: {res.sources or [res.style]}, cost $0.00)")
        print("timeline ->", out.with_name(out.stem + "_timeline.json"))
        print("subtitles ->", out.with_suffix(".ass"), "+", out.with_suffix(".srt"))
        if res.credits:
            print("credits:", res.credits)
        if a.captions or a.export:
            _captions(company, res.script, a.brief, a.lang, out, a.export)
        return
    video = Path(a.video).resolve()
    script = a.script
    plan = video.with_suffix("") / "plan.json"
    if not script and plan.is_file():
        from video.animated.studio3d import StudioPlan

        script = StudioPlan.from_json(plan.read_text(encoding="utf-8")).script
    _captions(company, script or a.brief, a.brief, a.lang, video, a.export)


if __name__ == "__main__":
    main()
