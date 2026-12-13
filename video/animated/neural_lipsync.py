"""Neural lip sync for the 3D presenter (MuseTalk v1.5, MIT licence, runs locally on CPU).

MuseTalk repaints the lower half of a 256x256 face crop, conditioned on whisper-tiny audio features, in a
single UNet pass per video frame (no diffusion loop). Because every pose of a character pack shares the
same locked face (see ``character_pack.process_pack``), the face track is computed ONCE per video on the
base face and then pasted into whichever pose/shot is on screen.

Weights (downloaded once, git-ignored) live in ``.data/models``:
    musetalk/musetalkV15/{musetalk.json,unet.pth}   TMElyralab/MuseTalk
    sd-vae/{config.json,diffusion_pytorch_model.safetensors}   stabilityai/sd-vae-ft-mse
    whisper-tiny/{config.json,preprocessor_config.json,model.safetensors}   openai/whisper-tiny
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

logger = logging.getLogger("postroom.video.neural_lipsync")

MODELS_ROOT = Path(os.getenv("LIPSYNC_MODELS_DIR") or Path(__file__).resolve().parents[2] / ".data" / "models")
CROP = 256
AUDIO_FPS = 50
PAD_LEFT = PAD_RIGHT = 2

_LOCK = threading.Lock()
_MODELS: "_Models | None" = None


def _paths() -> dict[str, Path]:
    return {
        "unet_cfg": MODELS_ROOT / "musetalk" / "musetalkV15" / "musetalk.json",
        "unet": MODELS_ROOT / "musetalk" / "musetalkV15" / "unet.pth",
        "vae": MODELS_ROOT / "sd-vae",
        "whisper": MODELS_ROOT / "whisper-tiny",
        "taesd": MODELS_ROOT / "taesd",
    }


def neural_lipsync_available() -> bool:
    """True when the weights are on disk, the libraries import, and it is not switched off in .env."""
    if os.getenv("NEURAL_LIPSYNC", "auto").strip().lower() in ("0", "false", "off", "no"):
        return False
    p = _paths()
    if not (p["unet_cfg"].is_file() and p["unet"].is_file() and (p["vae"] / "config.json").is_file()
            and (p["whisper"] / "config.json").is_file()):
        return False
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


@dataclass
class _Models:
    unet: object
    vae: object
    whisper: object
    extractor: object
    pe: object
    scaling: float
    tiny: object = None  # TAESD decoder (MIT, ~100x faster than the SD VAE decoder on CPU)


def _positional_encoding(d_model: int = 384, max_len: int = 5000):
    import torch

    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div)
    return pe.unsqueeze(0)


def _load() -> _Models:
    global _MODELS
    with _LOCK:
        if _MODELS is not None:
            return _MODELS
        import torch
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import WhisperFeatureExtractor, WhisperModel

        t0 = time.perf_counter()
        torch.set_num_threads(max(1, int(os.getenv("LIPSYNC_THREADS") or os.cpu_count() or 4)))
        p = _paths()
        cfg = json.loads(p["unet_cfg"].read_text(encoding="utf-8"))
        unet = UNet2DConditionModel(**cfg)
        # weights_only: the checkpoint is a plain state dict (no code executes while loading).
        state = torch.load(p["unet"], map_location="cpu", weights_only=True)
        unet.load_state_dict(state)
        del state
        unet.eval().requires_grad_(False)
        vae = AutoencoderKL.from_pretrained(str(p["vae"])).eval().requires_grad_(False)
        try:
            whisper = WhisperModel.from_pretrained(str(p["whisper"]), use_kernels=False)
        except TypeError:  # older transformers without the kernels switch
            whisper = WhisperModel.from_pretrained(str(p["whisper"]))
        whisper = whisper.eval().requires_grad_(False)
        extractor = WhisperFeatureExtractor.from_pretrained(str(p["whisper"]))
        tiny = None
        if (p["taesd"] / "config.json").is_file() and os.getenv("LIPSYNC_FULL_VAE", "").lower() not in ("1", "true", "yes"):
            from diffusers import AutoencoderTiny

            tiny = AutoencoderTiny.from_pretrained(str(p["taesd"])).eval().requires_grad_(False)
        _MODELS = _Models(unet=unet, vae=vae, whisper=whisper, extractor=extractor, pe=_positional_encoding(),
                          scaling=float(vae.config.scaling_factor), tiny=tiny)
        logger.info("MuseTalk models loaded in %.1fs", time.perf_counter() - t0)
        return _MODELS


# ------------------------------------------------------------------------------------------ audio features


def audio_prompts(samples_16k: np.ndarray, n_frames: int, fps: int = 25):
    """Per-video-frame whisper features, shape [n_frames, 50, 384] (MuseTalk v1.5 layout)."""
    import torch

    m = _load()
    seg_len = 30 * 16000
    feats = []
    with torch.no_grad():
        for i in range(0, max(1, len(samples_16k)), seg_len):
            seg = samples_16k[i : i + seg_len]
            if seg.size == 0:
                break
            inp = m.extractor(seg, sampling_rate=16000, return_tensors="pt").input_features
            hs = m.whisper.encoder(inp, output_hidden_states=True).hidden_states
            feats.append(torch.stack(hs, dim=2))  # [1, 1500, 5, 384]
    wf = torch.cat(feats, dim=1)
    actual = int(math.floor(len(samples_16k) / 16000 * AUDIO_FPS))
    wf = wf[:, :actual]
    mult = AUDIO_FPS / fps
    padn = int(math.ceil(mult))
    wf = torch.cat([torch.zeros_like(wf[:, : padn * PAD_LEFT]), wf,
                    torch.zeros_like(wf[:, : padn * 3 * PAD_RIGHT])], 1)
    if wf.shape[1] < padn * (PAD_LEFT + 3 * PAD_RIGHT) + 1:  # very short audio: make sure slicing works
        wf = torch.cat([wf, torch.zeros(1, 64, wf.shape[2], wf.shape[3])], 1)
    per = 2 * (PAD_LEFT + PAD_RIGHT + 1)
    out = []
    for f in range(n_frames):
        idx = int(math.floor(f * mult))
        clip = wf[:, idx : idx + per]
        if clip.shape[1] < per:
            clip = torch.cat([clip, torch.zeros(1, per - clip.shape[1], clip.shape[2], clip.shape[3])], 1)
        out.append(clip)
    a = torch.cat(out, dim=0)  # [T, 10, 5, 384]
    return a.reshape(a.shape[0], a.shape[1] * a.shape[2], a.shape[3])  # [T, 50, 384]


# ------------------------------------------------------------------------------------------ face track


@dataclass
class FaceTrack:
    """Lip-synced face crops for every voiced video frame, in pack-image pixel coordinates."""

    box: tuple[int, int, int, int]  # crop box on the processed base image (x0, y0, x1, y1)
    frames: list  # per frame: RGBA uint8 patch of the box size (alpha = blend mask), or None = base face
    fps: int

    def at(self, frame_idx: int) -> np.ndarray | None:
        if 0 <= frame_idx < len(self.frames):
            return self.frames[frame_idx]
        return None


@dataclass(frozen=True)
class FaceGeometry:
    cx: float  # face centre line (x of the lips)
    eye_y: float
    nose_y: float
    lips_y: float
    chin_y: float
    width: float  # cheek to cheek


def face_geometry(meta: dict) -> FaceGeometry:
    """Facial landmarks for a character pack.

    ``meta["face"]`` (measured) wins. Otherwise they are derived from the mouth-edit box, whose proportions
    were measured on real packs: the box spans lips-to-chin movement, so the lips sit 23.5% of its height
    above its centre and the eye-to-lips distance is ~0.54x its width.
    """
    f = meta.get("face") or {}
    if all(k in f for k in ("cx", "eye_y", "nose_y", "lips_y", "chin_y", "width")):
        return FaceGeometry(*(float(f[k]) for k in ("cx", "eye_y", "nose_y", "lips_y", "chin_y", "width")))
    x0, y0, x1, y1 = (float(v) for v in meta["mouth_box"])
    mw, mh = x1 - x0, y1 - y0
    mcx, mcy = (meta.get("mouth_center") or [(x0 + x1) / 2, (y0 + y1) / 2])
    lips_y = float(mcy) - 0.235 * mh
    d = 0.54 * mw
    eye_y = lips_y - d
    return FaceGeometry(cx=float(mcx), eye_y=eye_y, nose_y=eye_y + 0.6 * d, lips_y=lips_y,
                        chin_y=lips_y + 0.45 * mw, width=1.16 * mw)


def face_box(g: FaceGeometry, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """MuseTalk's crop: jaw-to-jaw wide, from (nose - nose-to-chin) to the chin plus a small margin.
    The model then sees the nose line exactly at the middle of its 256x256 input."""
    half = g.chin_y - g.nose_y
    top = g.nose_y - half
    bottom = g.chin_y + half * 0.07
    W, H = size
    return (max(0, int(round(g.cx - g.width / 2))), max(0, int(round(top))),
            min(W, int(round(g.cx + g.width / 2))), min(H, int(round(bottom))))


def _blend_mask(box: tuple[int, int, int, int], g: FaceGeometry) -> np.ndarray:
    """Soft mask over the mouth and jaw only (lips, teeth, chin movement), feathered into the original face
    so beard, cheeks, nose and eyes stay the original high-resolution pixels."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    cx = g.cx - x0
    lips = g.lips_y - y0
    d = max(8.0, g.lips_y - g.eye_y)
    rx = g.width * 0.27
    cy = lips + d * 0.12
    ry_up, ry_dn = (g.lips_y - g.nose_y) * 0.80, (g.chin_y - g.lips_y) * 0.62
    ry = np.where(yy < cy, ry_up + d * 0.12, ry_dn - d * 0.12)
    r = ((xx - cx) / rx) ** 2 + ((yy - cy) / np.maximum(ry, 1.0)) ** 2
    m = np.clip((1.0 - r) / 0.45, 0.0, 1.0)
    m = m * m * (3 - 2 * m)
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(1.0, d * 0.05)))
    return np.asarray(img).astype(np.float32) / 255.0


def build_face_track(
    base_rgba: Image.Image,
    meta: dict,
    samples_16k: np.ndarray,
    *,
    n_frames: int,
    fps: int = 25,
    batch_size: int = 8,
    cancel_check: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> FaceTrack:
    """Run MuseTalk over the narration and return blended face patches for each frame."""
    import torch

    m = _load()
    t0 = time.perf_counter()
    geom = face_geometry(meta)
    box = face_box(geom, base_rgba.size)
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    crop = base_rgba.crop(box)
    rgb = np.asarray(crop.convert("RGB").resize((CROP, CROP), Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0  # [1,3,256,256] in -1..1
    # MuseTalk zeroes the lower half BEFORE Normalize(0.5, 0.5), so those pixels are -1 here.
    masked = x.clone()
    masked[:, :, CROP // 2 :, :] = -1.0
    torch.manual_seed(0)
    with torch.no_grad():
        lat_masked = m.vae.encode(masked).latent_dist.sample() * m.scaling
        lat_ref = m.vae.encode(x).latent_dist.sample() * m.scaling
    latent = torch.cat([lat_masked, lat_ref], dim=1)  # [1,8,32,32]
    n_voice = min(n_frames, int(math.floor(len(samples_16k) / 16000 * fps)))
    prompts = audio_prompts(samples_16k, n_voice, fps)
    logger.info("MuseTalk audio features: %d frames in %.1fs", n_voice, time.perf_counter() - t0)

    mask = _blend_mask(box, geom)
    base_patch = np.asarray(crop.convert("RGBA")).astype(np.float32)
    # Texture transfer: the model's 256 px output loses beard stubble and skin pores. Put the ORIGINAL
    # fine detail back everywhere except the lips/mouth opening (where the shape really changes).
    blur_r = max(1.5, bw / 256 * 2.2)
    detail = base_patch[..., :3] - np.asarray(
        crop.convert("RGB").filter(ImageFilter.GaussianBlur(blur_r))).astype(np.float32)
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    lip_rx = geom.width * 0.19
    lip_ry = (geom.chin_y - geom.lips_y) * 0.30
    core = ((xx - (geom.cx - x0)) / lip_rx) ** 2 + ((yy - (geom.lips_y - y0 + lip_ry * 0.25)) / lip_ry) ** 2
    keep_detail = (np.clip((core - 0.7) / 0.6, 0.0, 1.0) * 0.9)[..., None]
    ring = (mask > 0.05) & (mask < 0.6)
    pe = m.pe
    timesteps = torch.tensor([0])

    # Which frames need the network: voiced frames only (silence keeps the closed base mouth), and on
    # "twos" by default (a new mouth every 2 frames = 12.5 per second, standard for character animation).
    from video.animated.visemes import loudness_envelope

    env = loudness_envelope(samples_16k, fps, n_voice)
    voiced = env > 0.05
    near = voiced.copy()
    for s in (-2, -1, 1, 2):  # let the mouth open just before and close just after a sound
        near |= np.roll(voiced, s)
    step = max(1, int(os.getenv("LIPSYNC_STEP") or 1))
    todo = [f for f in range(n_voice) if near[f] and (f % step == 0 or not near[f - 1])]
    # Articulation gain: MuseTalk pulls every frame toward the reference face (often a soft smile), so speech
    # reads as mumbling. Extrapolate each prediction away from the model's own "silence" prediction, the
    # same idea as classifier-free guidance: vowels open wider, closures close harder, timing is unchanged.
    # Measured: 1.7 widens movement ~50% but lowers audio correlation and smears lips/teeth, so it is off
    # by default and only kept as an experiment knob.
    gain = float(os.getenv("LIPSYNC_GAIN") or 1.0)
    logger.info("MuseTalk: %d of %d frames to synthesise (step %d, gain %.2f)", len(todo), n_voice, step, gain)

    def _decode(pred):
        if m.tiny is not None:
            return m.tiny.decode(pred).sample  # TAESD works on the scaled SD latents directly
        return m.vae.decode(pred / m.scaling).sample

    made: dict[int, np.ndarray] = {}
    lats: dict[int, "torch.Tensor"] = {}
    t_unet = time.perf_counter()
    with torch.inference_mode():
        silent = torch.zeros_like(prompts[:1]) + pe[:, : prompts.shape[1], :]
        pred0 = m.unet(latent, timesteps, encoder_hidden_states=silent).sample if gain != 1.0 else None
        for b0 in range(0, len(todo), batch_size):
            if cancel_check and cancel_check():
                raise InterruptedError("lip sync cancelled")
            idx = todo[b0 : b0 + batch_size]
            a = prompts[idx]
            a = a + pe[:, : a.shape[1], :]
            lat = latent.repeat(a.shape[0], 1, 1, 1)
            pred = m.unet(lat, timesteps, encoder_hidden_states=a).sample
            if pred0 is not None:
                pred = pred0 + gain * (pred - pred0)
            for k, f in enumerate(idx):
                lats[f] = pred[k : k + 1]
            if progress:
                progress(min(len(todo), b0 + batch_size), len(todo))
        # Light temporal smoothing between neighbouring synthesised frames removes per-frame jitter
        # (the model sees each frame independently) without blurring the motion.
        smooth: dict[int, "torch.Tensor"] = {}
        for f, z in lats.items():
            prev_z, next_z = lats.get(f - 1), lats.get(f + 1)
            if prev_z is not None and next_z is not None:
                smooth[f] = 0.2 * prev_z + 0.6 * z + 0.2 * next_z
            else:
                smooth[f] = z
        order = sorted(smooth)
        for b0 in range(0, len(order), batch_size):
            if cancel_check and cancel_check():
                raise InterruptedError("lip sync cancelled")
            idx = order[b0 : b0 + batch_size]
            img = _decode(torch.cat([smooth[f] for f in idx], 0))
            img = ((img / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255.0)
            for k, f in enumerate(idx):
                face = Image.fromarray(img[k].round().astype(np.uint8)).resize((bw, bh), Image.Resampling.LANCZOS)
                # The model works at 256 px: restore some crispness on lips and teeth after upscaling.
                face = face.filter(ImageFilter.UnsharpMask(radius=max(1.0, bw / 256 * 1.6), percent=90, threshold=2))
                fa = np.asarray(face).astype(np.float32)
                # Match the decoder's slight colour shift to the original skin around the mouth.
                if ring.any():
                    gain = (base_patch[..., :3][ring].mean(0) + 1.0) / (fa[ring].mean(0) + 1.0)
                    fa = np.clip(fa * np.clip(gain, 0.85, 1.15), 0, 255)
                fa = np.clip(fa + detail * keep_detail, 0, 255)
                out = np.empty((bh, bw, 4), dtype=np.float32)
                out[..., :3] = fa
                out[..., 3] = mask * base_patch[..., 3]
                made[f] = np.clip(out, 0, 255).astype(np.uint8)
    # Fill: frames between synthesised ones hold the previous mouth; silent frames show the base face.
    frames: list[np.ndarray | None] = []
    last: np.ndarray | None = None
    for f in range(n_voice):
        if not near[f]:
            last = None
        elif f in made:
            last = made[f]
        frames.append(last if near[f] else None)
    dt = time.perf_counter() - t_unet
    logger.info("MuseTalk face track: %d synthesised in %.1fs (%.2f fps)", len(made), dt, len(made) / max(dt, 1e-6))
    return FaceTrack(box=box, frames=frames, fps=fps)


__all__ = ["FaceTrack", "build_face_track", "face_box", "neural_lipsync_available", "audio_prompts", "MODELS_ROOT"]
