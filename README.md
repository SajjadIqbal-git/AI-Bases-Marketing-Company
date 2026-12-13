# Postroom

A company-aware social content studio. Register the brand once, then create on-brand posts from one
**Create Content** page:

| Platform | Formats |
|---|---|
| LinkedIn | Image post or video post |
| Facebook, Instagram Reels, TikTok, X | Video post |

OpenAI is the default writer and image model (Gemini is an optional fallback). Videos are rendered with
fal.ai (or locally, for animated videos) and published through each platform's API.

Platforms and the formats they support are defined in one place: `video/platforms.py`.

## Setup

1. Copy `.env.example` to `.env`.
2. Set `OPENAI_API_KEY` (and optionally `GEMINI_API_KEY`).
3. Set `LINKEDIN_CLIENT_ID`, `LINKEDIN_CLIENT_SECRET`, and `SESSION_SECRET`.
4. In the LinkedIn app, the redirect URL is `http://localhost:8000/auth/callback`.
5. Install and run:

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000, register the company, then open **Create Content**.

The `tests/` folder is kept locally and is not committed (it is in `.gitignore`). Run it with
`python -m pytest -q`.

### Video generation needs the background worker

Video jobs are processed by a **worker**. If none is running, every video job stays `QUEUED` forever
(the Create page shows a warning when this happens).

- **Demo / single machine:** set `VIDEO_WORKER_EMBEDDED=true` in `.env`; the worker then starts with the web app.
- **Production:** keep it `false` and run the worker as its own process (same venv, same `.env`):

```powershell
python -m video.worker
```

`GET /health` reports `video_worker_online`.

### Instagram Reels publishing

Instagram downloads the video from a public HTTPS URL. Set `PUBLIC_BASE_URL` to the app's public
`https://` address. The app then hands Instagram a signed link that expires after 3 hours.

Also required for video: FFmpeg + FFprobe (`FFMPEG_BIN` / `FFPROBE_BIN` in `.env`). Paid styles
(realistic AI video, talking presenter) also need `FAL_KEY`.

## Free videos ($0)

The Create page's **Animated Video** card is always made by the free engine (`video_engine.pipeline`), with
a style choice: 2D character animation, 3D character animation, or realistic stock + AI. The old text-slide
renderer is no longer used for new videos. With `VIDEO_FREE_MODE=1` every other card is free too, and paid
providers are never called even when `FAL_KEY` / `OPENAI_API_KEY` are set:

| Card | What it makes |
|---|---|
| Realistic AI Video | `realistic` style: stock footage / free AI images (paid fal.ai video when free mode is off) |
| Talking presenter | `3d` style: a 3D character presents the script (paid fal.ai presenter when free mode is off) |
| Animated Video | `2d`, `3d` or `realistic`, always free |

The 2D sets use the illustrated backgrounds in `assets/2d/<set>/back.png` (made once with
`python scripts/make_2d_assets.py`, Cloudflare FLUX free tier; `--force` remakes them). Both character
styles move the camera: a slow push-in through every scene, a settle-in on the opening shot, a punch-in when
the invoice prints, and a pull-back reveal on the call to action.

No cost approval is shown and every job records $0. `scripts/make_free_video.py` makes the same videos from
the command line and blanks the paid keys before it starts.

Three styles (`--style`), each with a voice-over, word-by-word captions, headline cards, a ZATCA invoice
with a scannable QR code when the script mentions invoices, and a branded end card:

- **realistic**: real stock footage per scene with slow camera moves and crossfades.
- **2d**: flat-vector sets (office, street, shop, airport) and a Saudi character that gestures.
- **3d**: low-poly 3D sets and character, drawn by Three.js in a hidden Edge/Chrome window on the CPU.

### Free services, in the order they are tried

Every job has backups, so when one service runs out of free quota (or is down) the next one takes over and a
video is still produced.

| Job | 1st choice | Backups, in order |
|---|---|---|
| Script and scene plan | Gemini `gemini-3.5-flash-lite` | Gemini `3.1-flash-lite`, `3-flash-preview`; Cloudflare Llama 4 Scout, Mistral Small 3.1, Llama 3.3 70B, GPT-OSS 20B; then an offline script built from the brief and company profile |
| Voice-over | Gemini TTS `3.1-flash-tts-preview` | Gemini `2.5-flash-preview-tts`, `3.8-flash-tts`, `3.8-flash-lite-tts`; Cloudflare Aura-2 (English only); offline Piper (English and Arabic, where Windows allows its DLL) |
| Word timing for captions | Whisper (local) | timing from the voice's loudness |
| Stock footage (realistic) | Pixabay | clips in `assets/footage/`; Cloudflare AI still (FLUX.1 schnell, Lucid Origin, Phoenix); office photos in `assets/scenes/` |
| Stock search words (realistic) | the script chain above | words taken from the scene text |
| Style | the one you chose | 3D (browser fails) or realistic (no visuals at all) renders as 2D instead |
| 2D/3D sets, character, invoice, QR, music mix | Local: Pillow, Three.js, FFmpeg | — |
| Platform captions (`--captions`) | the script chain above | offline captions from the script with standard hashtags |

Each model has its own free quota, so a 429 on one simply moves to the next. The chains can be changed with
`GEMINI_MODELS`, `GEMINI_TTS_MODELS`, `CLOUDFLARE_LLM_MODELS` and `CLOUDFLARE_IMAGE_MODELS`. A run that still
fails can be repeated with the same `--out`: it resumes from the saved plan, footage and voice.

### Render time

Measured December 2026 on a 4-core laptop CPU (i5-8265U, 16 GB, no GPU), 9:16, fresh runs (nothing cached).
Total time = script + voice from Gemini (about 15–35 s) + drawing the frames locally + the final mix.

| Style | 20-second video | 40-second video |
|---|---|---|
| realistic | ~1 min 10 s | ~2 min 30 s (about 40 s of it is downloading 7 stock clips; cached clips are reused) |
| 2d | ~1 min 15 s | ~1 min 50 s |
| 3d | ~2 min 05 s | ~4 min (frames are drawn in software in the browser) |

A re-run with the same `--out` reuses the saved plan and voice, so it skips the Gemini part.

### Setup and use

```powershell
# one-time: packages, FFmpeg, keys into .env (never printed), small-server defaults, service test
powershell -ExecutionPolicy Bypass -File scripts\setup_free_video.ps1 -PixabayKey "<key>" -CloudflareAccountId "<id>" -CloudflareToken "<token>"

venv\Scripts\python.exe scripts\make_free_video.py check            # test every free service (--deep: also one FLUX image and one 3D frame)
venv\Scripts\python.exe scripts\make_free_video.py scene --company 4 --aspect 9:16 --seconds 30 --style 2d `
    --brief "Explain Saudi e-invoicing phase 2 for small businesses" --out einvoicing.mp4 --captions --export
```

Options: `--character male|female`, `--voice male|female`, `--lang ar` (right-to-left text), `--clean`
(delete the work folder). Output: the MP4, `.ass` / `.srt` subtitles, `_timeline.json`, `_credits.txt`, and with
`--captions` / `--export` the per-platform captions and a `_platforms\` folder of resized versions.

Add `-WithPiper` to the setup command to install the offline Piper voice backup (it downloads the voice
models into `assets\voices\`, which is not committed).

Keys: `GEMINI_API_KEY` (script and voice), `PIXABAY_API_KEY` (realistic footage) and the Cloudflare pair
(`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, the backups) are all free. With all three set, every backup above is
available. On an 8 GB server the defaults render one video at a time with 2 frame threads; `THREE3D_SCALE`
(default 0.75) trades 3D sharpness for speed.

Custom art (optional): 2D PNG layers in `assets/2d/<set>/` and sprites in `assets/2d/character/`; 3D
`character.glb` or `<set>.glb` in `assets/3d/models/`. Anything missing falls back to the built-in art.
`scripts\make_2d_assets.py` can draw 2D backgrounds with the free Cloudflare FLUX allowance.
