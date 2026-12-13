"""Generate flat-vector 2D backgrounds for ``--style 2d`` with Cloudflare Workers AI (FLUX.1 schnell, free tier).

    python scripts/make_2d_assets.py                      # all four sets, skip ones that exist
    python scripts/make_2d_assets.py --envs street shop --force
    python scripts/make_2d_assets.py --remove             # back to the built-in painted sets

Each image is saved as ``assets/2d/<set>/back.png`` and replaces the painted backdrop of that set (the
character, desk / counter / dashboard foreground, icons and text stay). The built-in painted sets need no
files at all; use this when you want a richer illustrated look. You can also drop in your own CC0 art with
the same names (see video_engine/renderers/render_2d.py for the layer names: back / far / mid / near / fg).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from video_engine import config  # noqa: E402

config.load_env()
config.lock_paid_apis()

PROMPTS = {
    "office": "a bright modern office interior in Riyadh, big window with the city skyline, bookshelf, plants",
    "street": "a sunny modern Riyadh city street seen from inside a car window, palm trees, sand-coloured buildings, "
              "the Kingdom Centre tower in the distance",
    "shop": "a clean modern retail shop interior, shelves with colourful products, warm lighting",
    "airport": "a modern airport terminal with a huge glass wall, planes on the apron outside, departures board",
}
STYLE = ("flat vector illustration, explainer video background, clean geometric shapes, soft pastel palette with "
         "teal and navy accents, gentle gradients, empty foreground, no people, no text, no logos, no watermark")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", nargs="*", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--force", action="store_true", help="regenerate even if back.png exists")
    ap.add_argument("--remove", action="store_true", help="delete generated back.png files")
    a = ap.parse_args()
    from PIL import Image

    from video_engine.ai_clients import cloudflare_image
    from video_engine.config import ASSETS_2D

    for env in a.envs:
        dest = ASSETS_2D / env / "back.png"
        if a.remove:
            dest.unlink(missing_ok=True)
            print("removed", dest)
            continue
        if dest.is_file() and not a.force:
            print("exists ", dest)
            continue
        img = cloudflare_image(f"{STYLE}. {PROMPTS[env]}.", "9:16")
        if img is None:
            sys.exit("Cloudflare Workers AI is not configured (CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN).")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(img.path) as im:
            im.convert("RGB").save(dest)
        print("made   ", dest)


if __name__ == "__main__":
    main()
