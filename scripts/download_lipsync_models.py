"""One-time download of the free neural lip-sync models for the 3D presenter (~3.9 GB, git-ignored).

    python scripts/download_lipsync_models.py

Models (all permit commercial use):
  TMElyralab/MuseTalk  musetalkV15/{musetalk.json,unet.pth}   MIT (code and weights)
  stabilityai/sd-vae-ft-mse                                   MIT
  madebyollin/taesd                                           MIT (fast decoder)
  openai/whisper-tiny                                         MIT
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download  # noqa: E402

from video.animated.neural_lipsync import MODELS_ROOT  # noqa: E402

FILES = [
    ("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "musetalk"),
    ("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "musetalk"),
    ("stabilityai/sd-vae-ft-mse", "config.json", "sd-vae"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.safetensors", "sd-vae"),
    ("madebyollin/taesd", "config.json", "taesd"),
    ("madebyollin/taesd", "diffusion_pytorch_model.safetensors", "taesd"),
    ("openai/whisper-tiny", "config.json", "whisper-tiny"),
    ("openai/whisper-tiny", "preprocessor_config.json", "whisper-tiny"),
    ("openai/whisper-tiny", "model.safetensors", "whisper-tiny"),
]


def main() -> None:
    for repo, name, sub in FILES:
        path = hf_hub_download(repo, name, local_dir=MODELS_ROOT / sub)
        print(f"ok  {repo}/{name} -> {path}")
    print("Neural lip sync ready.")


if __name__ == "__main__":
    main()
