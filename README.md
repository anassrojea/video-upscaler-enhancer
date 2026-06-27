# Video Upscaler & Enhancer (Real-ESRGAN, NVIDIA CUDA + fp16)

> By **Anas Shikh Al Srojieh** · [LinkedIn](https://www.linkedin.com/in/anas-srojea/)

A single-file Windows desktop GUI (tkinter) that upscales and enhances videos
with **Real-ESRGAN** on your **NVIDIA GPU** (built/tested on an RTX 4060 Ti,
CUDA, fp16). **Special focus: restoring old cartoons to modern quality.**

It:

- **Two models:** *Cartoon / Anime* (`RealESRGAN_x4plus_anime_6B` — best for old
  cartoons, and ~2–3× faster) and *Photo / Live action* (auto-picks
  `x2plus`/`x4plus` by target resolution, never a blind multiplier).
- Detects source FPS / resolution / audio with `ffprobe`.
- Upscales on the GPU in **fp16**, tiled, with **automatic out-of-memory
  recovery** (auto-lowers the tile size and retries).
- Scales to the **exact** target height (1080p / 1440p / 4K / original×2) with
  `lanczos`, applies light color enhancement, re-attaches the **original audio**
  (stream copy), and encodes with your chosen encoder.
- **Old-footage restoration:** optional **denoise** (`hqdn3d`) and **deinterlace**
  (`yadif`), plus optional **FPS smoothing** (motion interpolation to 30/60 fps).
- **Encoders:** `libx264` (CPU, best quality) or **NVENC** H.264 / **HEVC** /
  **AV1** (GPU, fast) — auto-detected.
- **Single-frame BEFORE/AFTER preview** to judge quality in ~1 second.
- **Batch queue:** add many files (or a whole folder) and process them in a row.
- **Quality of life:** Stop/Cancel, progress + ETA, live log + a saved `.log`
  file, drag-and-drop, remembers your last settings, and "Open output folder".
- Processes frames in **chunks** (raw frames extracted one batch at a time and
  deleted after each) and streams upscaled frames straight into the encoder, so
  disk usage stays bounded even on ~30-minute videos.
- Runs all work on a background thread so the window never freezes.

> **Why no face-enhancement (GFPGAN)?** It's trained on real human faces and
> distorts stylized cartoon faces — counterproductive for cartoon restoration —
> so it's intentionally left out.

## Restoring an old cartoon — recommended settings

1. **Content / model:** *Cartoon / Anime*.
2. **Target resolution:** *Full HD 1080p* (or *1440p*).
3. **Denoise:** on (old footage usually has grain/compression noise).
4. **Deinterlace:** on **only** if the source is interlaced (old TV rips).
5. **Frame rate:** *Keep original* first; try *60 fps* if you want extra
   smoothness (slower; CPU motion interpolation).
6. **Encoder:** *NVENC HEVC* (GPU — fast, the preset default). The AI upscaling
   is always on the GPU; only this final encode step differs. Switch to *x264*
   (CPU) only for an absolute-best archival copy.
7. Click **Preview Frame** to check the look, then tick **Preview mode** for a
   30 s test render, then run the full video.

---

## Installing the packaged app (end users)

Run **`installer_output\VideoUpscaler-Setup.exe`** and follow the wizard. It
installs a fully self-contained app — Python, PyTorch + CUDA, ffmpeg, and the
upscaling models are all bundled, so the only requirement on the target PC is an
**NVIDIA GPU with a recent driver** (no Python/CUDA install needed). Launch it
from the Start Menu or desktop shortcut. Settings, logs, and any downloaded
models are stored per-user in `%LOCALAPPDATA%\VideoUpscaler`.

## Rebuilding the installer (developer)

From the project folder, with the venv active:

```powershell
pip install pyinstaller
# 1) Bundle the app (Python + torch/CUDA + ffmpeg + weights)
pyinstaller --noconfirm --clean --windowed --noupx --name VideoUpscaler `
  --collect-all torch --collect-all torchvision --collect-all basicsr `
  --collect-all realesrgan --collect-all cv2 --collect-all tkinterdnd2 `
  --collect-all skimage --collect-all scipy `
  --copy-metadata torch --copy-metadata torchvision --copy-metadata basicsr `
  --copy-metadata realesrgan --copy-metadata tqdm --copy-metadata numpy `
  --add-data "weights;weights" --add-data "bin;bin" app.py
# 2) Build Setup.exe (needs Inno Setup 6 -> ISCC.exe)
ISCC installer.iss
```

`bin\` must contain `ffmpeg.exe` and `ffprobe.exe`; `weights\` the three `.pth`
models (the app downloads any missing model on first use otherwise).

---

## 1. Requirements (running from source)

- Windows 10/11 with an **NVIDIA GPU** + recent driver.
- **Python 3.10 – 3.12** (this project was set up on **3.12**).
  > Do **not** use Python 3.13/3.14: there are no CUDA PyTorch wheels for them
  > yet, and `basicsr` does not run on them.
- **ffmpeg** and **ffprobe** on your `PATH`.

### Install ffmpeg (one-time)

```powershell
winget install --id Gyan.FFmpeg -e
```

Open a **new** terminal afterward so `ffmpeg`/`ffprobe` are on `PATH`.
(The app also auto-detects the winget install location if needed.)

---

## 2. Setup (Python venv)

From the project folder (`E:\Work\_VideoEnh`), in PowerShell:

```powershell
# 1) Create + activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 2) Install the CUDA build of PyTorch for the RTX 4060 Ti (cu124).
#    THIS IS THE STEP PEOPLE GET WRONG — never install plain CPU torch.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) Core deps (numpy MUST be < 2 for basicsr)
pip install "numpy<2" opencv-python Pillow tqdm

# 4) Real-ESRGAN stack
pip install basicsr==1.4.2
pip install realesrgan==0.3.0 --no-deps   # --no-deps avoids the unused gfpgan/facexlib chain
```

> **Slow/flaky network or a VPN (e.g. Cloudflare WARP)?** The torch wheel is
> ~2.5 GB and a VPN can corrupt the stream (`SSL: BAD_RECORD_MAC`). Either pause
> the VPN, or download the wheel with resume and install locally:
> ```powershell
> curl --retry 20 --retry-all-errors -C - -L -o torch.whl `
>   "https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl"
> pip install .\torch.whl
> ```

### Verify the GPU is actually used

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

You should see `True` and `NVIDIA GeForce RTX 4060 Ti`.

### The `basicsr` / torchvision gotcha (already handled)

Newer torchvision removed `torchvision.transforms.functional_tensor`, which
`basicsr` imports — the classic
`ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'`.
**`app.py` patches this automatically at runtime** (it aliases the old module to
`torchvision.transforms.functional` before importing basicsr), so you don't need
to edit any installed files.

---

## 3. Run

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Then in the window:

1. **Select Video** – choose the source file.
2. **Select Destination** – choose the output `.mp4` (auto-suggested next to the
   source).
3. Pick **Target resolution** (default *Full HD 1080p*) and **Quality/speed**
   (default *High quality / preset=slow*).
4. Optionally tick **Preview mode (first 30 seconds only)**.
5. **Start**. Watch the progress bar, status (extracting / upscaling X% / ETA),
   and log.

Model weights (`RealESRGAN_x2plus.pth` / `RealESRGAN_x4plus.pth`) are downloaded
automatically on first use into the `weights/` folder.

---

## 4. Tuning (top of `app.py`)

| Constant         | Meaning                                                        |
|------------------|---------------------------------------------------------------|
| `CHUNK_SIZE`     | Frames extracted to disk per batch (bounded disk use).        |
| `TILE_SIZE`      | Real-ESRGAN tile size. **Lower it (e.g. 256) if you hit a GPU out-of-memory error.** |
| `CRF`            | x264 quality (lower = better/larger; 17 is visually lossless).|
| `PREVIEW_SECONDS`| Preview-mode duration.                                        |

---

## 5. Troubleshooting

- **"CUDA is not available"** → you installed CPU torch. Reinstall from the
  cu124 index (step 2).
- **GPU out of memory** → lower `TILE_SIZE` in `app.py` (512 → 256 → 192).
- **"ffmpeg/ffprobe NOT FOUND"** → install ffmpeg (section 1) and reopen the
  terminal.
- **Output has no audio** → the source had no audio track (handled gracefully).
- It's normal for x4 upscaling of HD footage to be slow; use **Preview mode**
  first, and *Fast* preset for quick tests.

---

## License

Released under the **MIT License** — see [LICENSE](LICENSE). Copyright (c) 2026 Anas Shikh Al Srojieh.

This app builds on third-party projects under their own licenses, including
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause),
[BasicSR](https://github.com/XPixelGroup/BasicSR) (Apache-2.0),
[PyTorch](https://pytorch.org/), and [FFmpeg](https://ffmpeg.org/). Pre-built
installers bundle FFmpeg; see the FFmpeg site for its licensing terms.

## Credits

Created by **Anas Shikh Al Srojieh** — [LinkedIn](https://www.linkedin.com/in/anas-srojea/).
