"""
Video Upscaler & Enhancer — Real-ESRGAN GUI (Windows / NVIDIA CUDA + fp16)

Author:  Anas Shikh Al Srojieh  (https://www.linkedin.com/in/anas-srojea/)
Copyright (c) 2026 Anas Shikh Al Srojieh. Licensed under the MIT License (see LICENSE).

Built for restoring/enhancing video on an NVIDIA GPU (RTX 4060 Ti class).
Special focus: restoring OLD CARTOONS to modern high quality (dedicated anime/
cartoon model + denoise + deinterlace + optional FPS smoothing).

Features
  - Single-file and BATCH (queue) processing.
  - Models: Photo/Live-action (auto x2/x4) and Cartoon/Anime (x4plus_anime_6B).
  - Target resolution by final height (not a blind multiplier); exact lanczos
    scale to the chosen height.
  - GPU fp16, tiled, with automatic OUT-OF-MEMORY recovery (auto-lowers tile).
  - Old-footage restoration: denoise (hqdn3d) and deinterlace (yadif).
  - Optional FPS smoothing (motion interpolation) to 30/60 fps.
  - Encoders: x264 (CPU, best quality) or NVENC H.264 / HEVC / AV1 (fast, GPU).
  - Light color enhancement; original audio copied through when present.
  - Single-frame BEFORE/AFTER preview to judge quality instantly.
  - Stop/Cancel, progress + ETA, live log + log-to-file, drag-and-drop,
    remembers your last settings, and "Open output folder".
  - Chunked extraction (bounded disk); upscaled frames are streamed straight
    into the encoder and never accumulate on disk.
"""

# ---------------------------------------------------------------------------
# basicsr / torchvision compatibility shim (must run before importing basicsr).
# Newer torchvision removed `torchvision.transforms.functional_tensor`; basicsr
# imports it. We alias the old name to the current `functional` module.
# ---------------------------------------------------------------------------
import sys
import types


def _install_torchvision_shim():
    try:
        import torchvision.transforms.functional as F
        mod = types.ModuleType("torchvision.transforms.functional_tensor")
        mod.rgb_to_grayscale = F.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = mod
    except Exception:
        pass


_install_torchvision_shim()

import os
import re
import json
import time
import queue
import shutil
import threading
import tempfile
import traceback
import subprocess
import urllib.request

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

# Optional drag-and-drop support.
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    _DND_OK = True
    _BASE_TK = TkinterDnD.Tk
except Exception:
    _DND_OK = False
    _BASE_TK = tk.Tk

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------
APP_NAME = "VideoUpscaler"
APP_AUTHOR = "Anas Shikh Al Srojieh"
APP_AUTHOR_URL = "https://www.linkedin.com/in/anas-srojea/"
_FROZEN = getattr(sys, "frozen", False)


def resource_path(rel):
    """Path to a bundled resource (works both from source and a PyInstaller build)."""
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, rel)


APP_DIR = os.path.dirname(os.path.abspath(__file__))

# When installed (frozen), keep writable data (config, logs, downloaded weights)
# in %LOCALAPPDATA% so it works even if the app lives in Program Files.
if _FROZEN:
    USER_DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", APP_DIR), APP_NAME)
else:
    USER_DATA_DIR = APP_DIR
os.makedirs(USER_DATA_DIR, exist_ok=True)

WEIGHTS_DIR = os.path.join(USER_DATA_DIR, "weights")
BUNDLED_WEIGHTS_DIR = resource_path("weights")  # read-only weights shipped in the build
CONFIG_PATH = os.path.join(USER_DATA_DIR, "config.json")

DEFAULT_CHUNK_SIZE = 240   # frames extracted to disk per batch (bounded disk use)
DEFAULT_TILE_SIZE = 512    # Real-ESRGAN tile; auto-lowered on GPU OOM
TILE_PAD = 10
TILE_FLOOR = 64            # lowest tile we'll drop to before giving up
PREVIEW_SECONDS = 30
DEFAULT_CRF = 17
DEFAULT_SAT = 1.10
DEFAULT_CON = 1.03
HALF_PRECISION = True      # fp16 on CUDA

# Model registry: file name, native scale, RRDB blocks, download URL.
MODELS = {
    "x2plus": {
        "file": "RealESRGAN_x2plus.pth", "scale": 2, "num_block": 23,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    },
    "x4plus": {
        "file": "RealESRGAN_x4plus.pth", "scale": 4, "num_block": 23,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    },
    "anime6b": {
        "file": "RealESRGAN_x4plus_anime_6B.pth", "scale": 4, "num_block": 6,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    },
}

RES_OPTIONS = ["Full HD 1080p (recommended)", "1440p", "4K 2160p", "Original height x2"]
RES_DEFAULT = RES_OPTIONS[0]

MODEL_OPTIONS = ["Cartoon / Anime (best for old cartoons)", "Photo / Live action (auto)"]
MODEL_DEFAULT = MODEL_OPTIONS[0]

QUALITY_OPTIONS = ["Fast", "Balanced", "High quality"]
QUALITY_DEFAULT = "High quality"

FPS_OPTIONS = ["Keep original", "30 fps (smooth)", "60 fps (very smooth)"]
FPS_DEFAULT = "Keep original"

# x264 preset + NVENC preset per quality choice.
_QUALITY_MAP = {
    "Fast": ("veryfast", "p2"),
    "Balanced": ("medium", "p4"),
    "High quality": ("slow", "p6"),
}

# Hide child-process console windows on Windows.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class Cancelled(Exception):
    pass


class ProcessingError(Exception):
    pass


# ---------------------------------------------------------------------------
# Executable discovery (ffmpeg / ffprobe)
# ---------------------------------------------------------------------------
def find_executable(name):
    exe = name + (".exe" if os.name == "nt" else "")
    # Prefer a copy bundled with the app (so the installer is self-contained).
    bundled = resource_path(os.path.join("bin", exe))
    if os.path.isfile(bundled):
        return bundled
    found = shutil.which(name) or shutil.which(exe)
    if found:
        return found
    candidates = []
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        candidates.append(os.path.join(local, "Microsoft", "WinGet", "Links", exe))
        candidates.append(os.path.join(local, "Microsoft", "WinGet", "Packages"))
    for base in [r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"]:
        candidates.append(os.path.join(base, exe))
    for c in candidates:
        if os.path.isfile(c):
            return c
        if os.path.isdir(c):
            for root, _dirs, files in os.walk(c):
                if exe in files:
                    return os.path.join(root, exe)
    return None


FFMPEG = find_executable("ffmpeg")
FFPROBE = find_executable("ffprobe")


def detect_nvenc():
    """Return list of available NVENC codec names (e.g. ['h264_nvenc', ...])."""
    if not FFMPEG:
        return []
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-encoders"],
                             capture_output=True, text=True, creationflags=_NO_WINDOW)
        found = []
        for codec in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
            if codec in out.stdout:
                found.append(codec)
        return found
    except Exception:
        return []


NVENC = detect_nvenc()


def encoder_options():
    opts = ["x264 (CPU, best quality)"]
    if "hevc_nvenc" in NVENC:
        opts.append("NVENC H.265 / HEVC (GPU, fast)")
    if "h264_nvenc" in NVENC:
        opts.append("NVENC H.264 (GPU, fast)")
    if "av1_nvenc" in NVENC:
        opts.append("NVENC AV1 (GPU, smallest)")
    return opts


# ---------------------------------------------------------------------------
# Config persistence
# ---------------------------------------------------------------------------
def load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Media probing + model choice
# ---------------------------------------------------------------------------
def probe_video(path):
    cmd = [FFPROBE, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    out = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
    if out.returncode != 0:
        raise ProcessingError("ffprobe failed:\n" + out.stderr.strip())
    info = json.loads(out.stdout)

    vstream = None
    has_audio = False
    for s in info.get("streams", []):
        if s.get("codec_type") == "video" and vstream is None:
            vstream = s
        elif s.get("codec_type") == "audio":
            has_audio = True
    if vstream is None:
        raise ProcessingError("No video stream found in the selected file.")

    width = int(vstream["width"])
    height = int(vstream["height"])

    fps = 30.0
    rate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/0"
    try:
        num, den = rate.split("/")
        num, den = float(num), float(den)
        if den > 0 and num > 0:
            fps = num / den
    except Exception:
        pass

    duration = 0.0
    try:
        duration = float(info.get("format", {}).get("duration", 0.0))
    except Exception:
        pass
    if duration <= 0:
        try:
            duration = float(vstream.get("duration", 0.0))
        except Exception:
            duration = 0.0

    return {"width": width, "height": height, "fps": fps,
            "duration": duration, "has_audio": has_audio}


def choose_target_height(res_option, src_height):
    if res_option.startswith("Full HD"):
        return 1080
    if res_option.startswith("1440"):
        return 1440
    if res_option.startswith("4K"):
        return 2160
    return src_height * 2  # Original height x2


def resolve_model(model_choice, src_height, target_height):
    if model_choice.startswith("Cartoon"):
        return "anime6b"
    # Photo / auto: smallest model whose output reaches/exceeds target height.
    if src_height * 2 >= target_height:
        return "x2plus"
    return "x4plus"


def fps_target_value(fps_option, src_fps):
    if fps_option.startswith("30"):
        return 30.0
    if fps_option.startswith("60"):
        return 60.0
    return src_fps


# ---------------------------------------------------------------------------
# Weights download (resilient: chunked range requests, per-chunk retry).
# A flaky connection or VPN can corrupt a long-lived TLS download
# ("SSL: BAD_RECORD_MAC"). Small ranges retried independently avoid that.
# ---------------------------------------------------------------------------
def _download_file(url, dest, log, label=""):
    chunk = 8 * 1024 * 1024
    max_retry = 30
    tmp = dest + ".part"

    def _total_size():
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")
            if cr and "/" in cr:
                return int(cr.split("/")[1]), True
            cl = r.headers.get("Content-Length")
            return (int(cl) if cl else 0), False

    total, ranged = _total_size()
    if not ranged or total <= 0:
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
        return

    pos = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    with open(tmp, "ab") as f:
        last_pct = -1
        while pos < total:
            end = min(pos + chunk, total) - 1
            for attempt in range(max_retry):
                try:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = r.read()
                    if len(data) != (end - pos + 1):
                        raise IOError("short read")
                    f.write(data)
                    f.flush()
                    pos = end + 1
                    break
                except Exception:
                    if attempt == max_retry - 1:
                        raise
                    time.sleep(2)
            pct = pos * 100 // total
            if pct != last_pct and pct % 5 == 0:
                last_pct = pct
                log(f"  {label}: {pct}%  ({pos // (1024*1024)}/{total // (1024*1024)} MB)")
    os.replace(tmp, dest)


def ensure_weights(model_key, log):
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    spec = MODELS[model_key]
    dest = os.path.join(WEIGHTS_DIR, spec["file"])
    if os.path.isfile(dest) and os.path.getsize(dest) > 1024 * 1024:
        return dest
    # Use a copy shipped with the app (offline-ready) if present.
    bundled = os.path.join(BUNDLED_WEIGHTS_DIR, spec["file"])
    if os.path.isfile(bundled) and os.path.getsize(bundled) > 1024 * 1024:
        return bundled
    log(f"Downloading model weights: {spec['file']} ...")
    _download_file(spec["url"], dest, log, label=spec["file"])
    log(f"Saved weights to {dest}")
    return dest


# ---------------------------------------------------------------------------
# Subprocess helpers (interruptible)
# ---------------------------------------------------------------------------
def _run_interruptible(cmd, stop_event, procs):
    """Run a command, polling stop_event; terminate + raise Cancelled if set."""
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         creationflags=_NO_WINDOW)
    procs["current"] = p
    while True:
        try:
            err = p.communicate(timeout=0.3)[1]
            break
        except subprocess.TimeoutExpired:
            if stop_event is not None and stop_event.is_set():
                p.kill()
                p.wait()
                raise Cancelled()
    procs["current"] = None
    return p.returncode, (err.decode("utf-8", "ignore") if err else "")


# ---------------------------------------------------------------------------
# Real-ESRGAN upsampler factory + OOM-aware enhance
# ---------------------------------------------------------------------------
def _make_upsampler(model_key, weight_path, tile):
    from realesrgan import RealESRGANer
    from basicsr.archs.rrdbnet_arch import RRDBNet
    spec = MODELS[model_key]
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                  num_block=spec["num_block"], num_grow_ch=32, scale=spec["scale"])
    return RealESRGANer(scale=spec["scale"], model_path=weight_path, model=net,
                        tile=tile, tile_pad=TILE_PAD, pre_pad=0,
                        half=HALF_PRECISION, gpu_id=0)


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def build_extract_vf(params):
    parts = []
    if params.get("deinterlace"):
        parts.append("yadif")
    if params.get("denoise"):
        parts.append("hqdn3d=3:3:6:6")
    return ",".join(parts)


def build_encoder_cmd(params, src, dst, fps, up_w, up_h, has_audio, target_h, out_fps):
    sat = params.get("saturation", DEFAULT_SAT)
    con = params.get("contrast", DEFAULT_CON)
    crf = int(params.get("crf", DEFAULT_CRF))
    preview = params.get("preview")
    x264_preset, nv_preset = _QUALITY_MAP.get(params.get("quality_option"), ("slow", "p6"))

    vf = [f"scale=-2:{target_h}:flags=lanczos", f"eq=saturation={sat}:contrast={con}"]
    if abs(out_fps - fps) > 0.01:
        vf.append(f"minterpolate=fps={out_fps:.4f}:mi_mode=mci:mc_mode=aobmc:vsbmc=1")
    vf_str = ",".join(vf)

    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{up_w}x{up_h}", "-r", f"{fps}", "-i", "pipe:0"]
    if has_audio:
        cmd += ["-i", src]
        if preview:
            cmd += ["-t", f"{PREVIEW_SECONDS}"]
    cmd += ["-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0", "-c:a", "copy", "-shortest"]
    cmd += ["-vf", vf_str]

    enc = params.get("encoder_choice", "")
    if enc.startswith("NVENC H.265") or enc.startswith("NVENC HEVC"):
        cmd += ["-c:v", "hevc_nvenc", "-preset", nv_preset, "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0", "-tag:v", "hvc1"]
    elif enc.startswith("NVENC H.264"):
        cmd += ["-c:v", "h264_nvenc", "-preset", nv_preset, "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0"]
    elif enc.startswith("NVENC AV1"):
        cmd += ["-c:v", "av1_nvenc", "-preset", nv_preset, "-rc", "vbr",
                "-cq", str(crf), "-b:v", "0"]
    else:
        cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", x264_preset]

    cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
    return cmd


# ---------------------------------------------------------------------------
# Single-frame BEFORE/AFTER preview (no encoding)
# ---------------------------------------------------------------------------
def apply_color_eq(img, sat, con):
    """Approximate ffmpeg eq=saturation:contrast on a BGR uint8 image (for preview)."""
    import numpy as np
    import cv2
    out = img.astype(np.float32)
    if abs(con - 1.0) > 1e-3:
        out = (out - 128.0) * con + 128.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    if abs(sat - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def preview_frame(params, log):
    import cv2
    import torch  # noqa: F401

    src = params["src"]
    info = probe_video(src)
    sh = info["height"]
    target_h = choose_target_height(params["res_option"], sh)
    model_key = resolve_model(params["model_choice"], sh, target_h)
    weight_path = ensure_weights(model_key, log)
    upsampler = _make_upsampler(model_key, weight_path, int(params.get("tile", DEFAULT_TILE_SIZE)))

    mid = max(0.0, (info["duration"] or 2.0) / 2.0)
    tmpd = tempfile.mkdtemp(prefix="vprev_")
    try:
        frame_path = os.path.join(tmpd, "frame.png")
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
               "-ss", f"{mid:.3f}", "-i", src]
        vf = build_extract_vf(params)
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-frames:v", "1", frame_path]
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WINDOW)
        if r.returncode != 0 or not os.path.isfile(frame_path):
            raise ProcessingError("Could not extract a preview frame:\n" + r.stderr.strip())
        img = cv2.imread(frame_path, cv2.IMREAD_COLOR)
        spec = MODELS[model_key]
        output, _ = upsampler.enhance(img, outscale=spec["scale"])
        # Reflect the color enhancement (and exact target height) the final
        # video would have, so saturation/contrast tweaks are visible here.
        output = apply_color_eq(output, float(params.get("saturation", DEFAULT_SAT)),
                                float(params.get("contrast", DEFAULT_CON)))
        out_h = choose_target_height(params["res_option"], sh)
        if output.shape[0] != out_h:
            ow = int(round(output.shape[1] * out_h / output.shape[0]))
            ow -= ow % 2
            output = cv2.resize(output, (max(2, ow), out_h), interpolation=cv2.INTER_LANCZOS4)
        return img, output, model_key
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


# ---------------------------------------------------------------------------
# Full pipeline for ONE file
# ---------------------------------------------------------------------------
def run_pipeline(params, msg, stop_event=None):
    def log(t): msg("log", t)
    def status(t): msg("status", t)
    def progress(p): msg("progress", p)

    src, dst = params["src"], params["dst"]

    log("Loading Real-ESRGAN / Torch ...")
    import cv2
    import torch
    OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)

    if not torch.cuda.is_available():
        raise ProcessingError("CUDA is not available to PyTorch. GPU upscaling cannot run.")
    log(f"GPU: {torch.cuda.get_device_name(0)}")

    status("Probing source video ...")
    info = probe_video(src)
    fps, sw, sh = info["fps"], info["width"], info["height"]
    has_audio, duration = info["has_audio"], info["duration"]
    log(f"Source: {sw}x{sh} @ {fps:.3f} fps | audio: {'yes' if has_audio else 'no'} | "
        f"duration: {duration:.1f}s")

    target_h = choose_target_height(params["res_option"], sh)
    model_key = resolve_model(params["model_choice"], sh, target_h)
    spec = MODELS[model_key]
    netscale = spec["scale"]
    out_fps = fps_target_value(params.get("fps_option", FPS_DEFAULT), fps)
    log(f"Target height: {target_h}px | model: {spec['file']} (x{netscale}) | "
        f"encoder: {params.get('encoder_choice')} | out fps: {out_fps:.3f}")
    extras = []
    if params.get("denoise"): extras.append("denoise")
    if params.get("deinterlace"): extras.append("deinterlace")
    if extras: log("Restoration filters: " + ", ".join(extras))

    preview = params.get("preview")
    if preview:
        duration = min(duration, PREVIEW_SECONDS) if duration > 0 else PREVIEW_SECONDS
        log(f"Preview mode ON: first {PREVIEW_SECONDS}s only.")

    total_frames = int(round(duration * fps)) if duration > 0 else 0
    log(f"Estimated frames: {total_frames if total_frames else 'unknown'}")

    weight_path = ensure_weights(model_key, log)
    status("Initializing Real-ESRGAN ...")
    tile = int(params.get("tile", DEFAULT_TILE_SIZE))
    chunk_size = int(params.get("chunk", DEFAULT_CHUNK_SIZE))
    upsampler = _make_upsampler(model_key, weight_path, tile)

    up_w, up_h = sw * netscale, sh * netscale
    extract_vf = build_extract_vf(params)

    workdir = tempfile.mkdtemp(prefix="vupscale_")
    raw_dir = os.path.join(workdir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    procs = {"current": None}
    encoder = None
    try:
        enc_cmd = build_encoder_cmd(params, src, dst, fps, up_w, up_h,
                                    has_audio, target_h, out_fps)
        log("Starting encoder ...")
        encoder = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                   creationflags=_NO_WINDOW)

        processed = 0
        start_time = time.time()
        chunk_index = 0

        while True:
            if stop_event is not None and stop_event.is_set():
                raise Cancelled()

            chunk_start = chunk_index * chunk_size
            if total_frames:
                remaining = total_frames - chunk_start
                if remaining <= 0:
                    break
                n = min(chunk_size, remaining)
            else:
                n = chunk_size

            start_seconds = chunk_start / fps
            status(f"Extracting frames {chunk_start + 1}..{chunk_start + n} ...")
            ext_cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                       "-ss", f"{start_seconds:.6f}", "-i", src, "-an"]
            if extract_vf:
                ext_cmd += ["-vf", extract_vf]
            ext_cmd += ["-fps_mode", "passthrough", "-frames:v", str(n),
                        "-start_number", "0", os.path.join(raw_dir, "f_%08d.png")]
            rc, err = _run_interruptible(ext_cmd, stop_event, procs)
            if rc != 0:
                raise ProcessingError("ffmpeg frame extraction failed:\n" + err.strip())

            frames = sorted(f for f in os.listdir(raw_dir) if f.endswith(".png"))
            if not frames:
                break

            for fname in frames:
                if stop_event is not None and stop_event.is_set():
                    raise Cancelled()
                img = cv2.imread(os.path.join(raw_dir, fname), cv2.IMREAD_COLOR)
                if img is None:
                    continue

                # OOM-aware enhance: lower tile and retry on CUDA OOM.
                while True:
                    try:
                        output, _ = upsampler.enhance(img, outscale=netscale)
                        break
                    except OOM:
                        torch.cuda.empty_cache()
                        new_tile = max(TILE_FLOOR, (tile // 2) if tile else 256)
                        if tile and new_tile >= tile:
                            raise ProcessingError(
                                "GPU out of memory even at the smallest tile. "
                                "Try a lower target resolution.")
                        log(f"  GPU OOM -> lowering tile {tile} -> {new_tile} and retrying ...")
                        tile = new_tile
                        upsampler = _make_upsampler(model_key, weight_path, tile)

                if output.shape[1] != up_w or output.shape[0] != up_h:
                    output = cv2.resize(output, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
                encoder.stdin.write(output.tobytes())
                processed += 1

                if processed % 5 == 0 or processed == total_frames:
                    elapsed = time.time() - start_time
                    rate = processed / elapsed if elapsed > 0 else 0
                    if total_frames:
                        pct = min(100, processed * 100 / total_frames)
                        eta = (total_frames - processed) / rate if rate > 0 else 0
                        progress(pct)
                        status(f"Upscaling {pct:0.1f}%  (frame {processed}/{total_frames})  "
                               f"{rate:0.1f} fps  ETA {format_eta(eta)}")
                    else:
                        status(f"Upscaling  (frame {processed})  {rate:0.1f} fps")

            for fname in frames:
                try:
                    os.remove(os.path.join(raw_dir, fname))
                except OSError:
                    pass
            if len(frames) < n:
                break
            chunk_index += 1

        status("Finalizing / encoding ...")
        log(f"Upscaled {processed} frames. Closing encoder ...")
        encoder.stdin.close()
        enc_err = encoder.stderr.read().decode("utf-8", "ignore")
        ret = encoder.wait()
        encoder = None
        if ret != 0:
            raise ProcessingError("ffmpeg encoding failed:\n" + enc_err.strip())

        progress(100)
        log(f"SUCCESS -> {dst}")
        msg("file_done", dst)

    finally:
        if encoder is not None:
            try:
                encoder.stdin.close()
            except Exception:
                pass
            try:
                encoder.kill()
            except Exception:
                pass
        p = procs.get("current")
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass
        shutil.rmtree(workdir, ignore_errors=True)
        # Remove a partial output if the job was cancelled/failed before success.
        if msg and stop_event is not None and stop_event.is_set():
            try:
                if os.path.isfile(dst):
                    os.remove(dst)
            except OSError:
                pass


def format_eta(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class App(_BASE_TK):
    def __init__(self):
        super().__init__()
        self.title("Video Upscaler & Enhancer — Real-ESRGAN (CUDA)")
        self.geometry("860x760")
        self.minsize(820, 720)

        cfg = load_config()
        self.src_path = tk.StringVar(value="")
        self.dst_path = tk.StringVar(value="")
        self.out_dir = tk.StringVar(value=cfg.get("out_dir", ""))
        self.res_var = tk.StringVar(value=cfg.get("res", RES_DEFAULT))
        self.model_var = tk.StringVar(value=cfg.get("model", MODEL_DEFAULT))
        self.quality_var = tk.StringVar(value=cfg.get("quality", QUALITY_DEFAULT))
        encs = encoder_options()
        self.encoder_var = tk.StringVar(value=cfg.get("encoder", encs[0]) if cfg.get("encoder") in encs else encs[0])
        self.fps_var = tk.StringVar(value=cfg.get("fps", FPS_DEFAULT))
        self.preview_var = tk.BooleanVar(value=False)
        self.denoise_var = tk.BooleanVar(value=cfg.get("denoise", True))
        self.deint_var = tk.BooleanVar(value=cfg.get("deinterlace", False))
        self.crf_var = tk.IntVar(value=cfg.get("crf", DEFAULT_CRF))
        self.sat_var = tk.DoubleVar(value=cfg.get("sat", DEFAULT_SAT))
        self.con_var = tk.DoubleVar(value=cfg.get("con", DEFAULT_CON))
        self.tile_var = tk.IntVar(value=cfg.get("tile", DEFAULT_TILE_SIZE))
        self.chunk_var = tk.IntVar(value=cfg.get("chunk", DEFAULT_CHUNK_SIZE))

        self.queue = queue.Queue()
        self.worker = None
        self.stop_event = threading.Event()
        self.batch_files = []
        self.last_output = None
        self._preview_imgs = []  # keep refs

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll_queue)
        self.after(200, self._startup_checks)

    # --- UI --------------------------------------------------------------
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        nb = ttk.Notebook(self)
        nb.pack(fill="x", **pad)
        self.nb = nb

        # Single tab
        single = ttk.Frame(nb)
        nb.add(single, text="Single Video")
        ttk.Button(single, text="Select Video", command=self.select_video).grid(
            row=0, column=0, padx=6, pady=6, sticky="w")
        e_src = ttk.Entry(single, textvariable=self.src_path)
        e_src.grid(row=0, column=1, padx=6, pady=6, sticky="ew")
        ttk.Button(single, text="Select Destination", command=self.select_destination).grid(
            row=1, column=0, padx=6, pady=6, sticky="w")
        ttk.Entry(single, textvariable=self.dst_path).grid(
            row=1, column=1, padx=6, pady=6, sticky="ew")
        single.columnconfigure(1, weight=1)
        ttk.Label(single, text="Tip: you can drag & drop a video onto this box." if _DND_OK
                  else "").grid(row=2, column=1, sticky="w", padx=6)

        # Batch tab
        batch = ttk.Frame(nb)
        nb.add(batch, text="Batch Queue")
        self.listbox = tk.Listbox(batch, height=7, selectmode="extended")
        self.listbox.grid(row=0, column=0, columnspan=4, padx=6, pady=6, sticky="ew")
        batch.columnconfigure(0, weight=1)
        ttk.Button(batch, text="Add Files", command=self.batch_add_files).grid(row=1, column=0, padx=4, pady=4)
        ttk.Button(batch, text="Add Folder", command=self.batch_add_folder).grid(row=1, column=1, padx=4, pady=4)
        ttk.Button(batch, text="Remove Selected", command=self.batch_remove).grid(row=1, column=2, padx=4, pady=4)
        ttk.Button(batch, text="Clear", command=self.batch_clear).grid(row=1, column=3, padx=4, pady=4)
        ttk.Label(batch, text="Output folder:").grid(row=2, column=0, padx=6, sticky="w")
        ttk.Entry(batch, textvariable=self.out_dir).grid(row=2, column=1, columnspan=2, padx=6, pady=4, sticky="ew")
        ttk.Button(batch, text="Browse", command=self.select_out_dir).grid(row=2, column=3, padx=4, pady=4)

        # Settings
        s = ttk.LabelFrame(self, text="Settings")
        s.pack(fill="x", **pad)
        ttk.Label(s, text="Content / model:").grid(row=0, column=0, padx=6, pady=5, sticky="w")
        ttk.Combobox(s, textvariable=self.model_var, values=MODEL_OPTIONS, state="readonly",
                     width=34).grid(row=0, column=1, padx=6, pady=5, sticky="w")
        ttk.Label(s, text="Target resolution:").grid(row=0, column=2, padx=6, pady=5, sticky="w")
        ttk.Combobox(s, textvariable=self.res_var, values=RES_OPTIONS, state="readonly",
                     width=24).grid(row=0, column=3, padx=6, pady=5, sticky="w")

        ttk.Label(s, text="Encoder:").grid(row=1, column=0, padx=6, pady=5, sticky="w")
        ttk.Combobox(s, textvariable=self.encoder_var, values=encoder_options(), state="readonly",
                     width=34).grid(row=1, column=1, padx=6, pady=5, sticky="w")
        ttk.Label(s, text="Quality / speed:").grid(row=1, column=2, padx=6, pady=5, sticky="w")
        ttk.Combobox(s, textvariable=self.quality_var, values=QUALITY_OPTIONS, state="readonly",
                     width=24).grid(row=1, column=3, padx=6, pady=5, sticky="w")

        ttk.Label(s, text="Frame rate:").grid(row=2, column=0, padx=6, pady=5, sticky="w")
        ttk.Combobox(s, textvariable=self.fps_var, values=FPS_OPTIONS, state="readonly",
                     width=34).grid(row=2, column=1, padx=6, pady=5, sticky="w")
        ttk.Checkbutton(s, text="Denoise (old footage)", variable=self.denoise_var).grid(
            row=2, column=2, padx=6, pady=5, sticky="w")
        ttk.Checkbutton(s, text="Deinterlace", variable=self.deint_var).grid(
            row=2, column=3, padx=6, pady=5, sticky="w")
        ttk.Checkbutton(s, text="Preview mode (first 30 seconds only)", variable=self.preview_var).grid(
            row=3, column=0, columnspan=2, padx=6, pady=5, sticky="w")
        ttk.Button(s, text="\U0001F3AC  Old Cartoon preset", command=self.apply_cartoon_preset).grid(
            row=3, column=2, columnspan=2, padx=6, pady=5, sticky="w")

        # Advanced
        a = ttk.LabelFrame(self, text="Advanced")
        a.pack(fill="x", **pad)
        ttk.Label(a, text="CRF/CQ (quality):").grid(row=0, column=0, padx=6, pady=4, sticky="w")
        ttk.Spinbox(a, from_=0, to=51, textvariable=self.crf_var, width=6).grid(row=0, column=1, sticky="w")
        ttk.Label(a, text="Saturation:").grid(row=0, column=2, padx=6, sticky="w")
        ttk.Spinbox(a, from_=0.0, to=3.0, increment=0.05, textvariable=self.sat_var, width=6).grid(row=0, column=3, sticky="w")
        ttk.Label(a, text="Contrast:").grid(row=0, column=4, padx=6, sticky="w")
        ttk.Spinbox(a, from_=0.0, to=3.0, increment=0.01, textvariable=self.con_var, width=6).grid(row=0, column=5, sticky="w")
        ttk.Label(a, text="Tile (VRAM):").grid(row=1, column=0, padx=6, pady=4, sticky="w")
        ttk.Spinbox(a, from_=64, to=2048, increment=64, textvariable=self.tile_var, width=6).grid(row=1, column=1, sticky="w")
        ttk.Label(a, text="Chunk (frames):").grid(row=1, column=2, padx=6, sticky="w")
        ttk.Spinbox(a, from_=30, to=2000, increment=30, textvariable=self.chunk_var, width=6).grid(row=1, column=3, sticky="w")

        # Buttons
        b = ttk.Frame(self)
        b.pack(fill="x", **pad)
        self.start_btn = ttk.Button(b, text="Start", command=self.start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(b, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.preview_btn = ttk.Button(b, text="Preview Frame (before/after)", command=self.preview)
        self.preview_btn.pack(side="left", padx=4)
        self.open_btn = ttk.Button(b, text="Open Output Folder", command=self.open_output, state="disabled")
        self.open_btn.pack(side="left", padx=4)

        # Progress + status
        pf = ttk.Frame(self)
        pf.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(pf, maximum=100)
        self.progress.pack(fill="x", padx=6, pady=(6, 2))
        self.status_lbl = ttk.Label(pf, text="Idle.")
        self.status_lbl.pack(anchor="w", padx=6)

        # Log
        lf = ttk.LabelFrame(self, text="Log")
        lf.pack(fill="both", expand=True, **pad)
        self.log_box = scrolledtext.ScrolledText(lf, height=12, wrap="word", state="disabled")
        self.log_box.pack(fill="both", expand=True, padx=6, pady=6)

        # Author credit (click opens LinkedIn)
        credit = ttk.Label(self, text=f"Created by {APP_AUTHOR}  —  {APP_AUTHOR_URL}",
                           foreground="#1a4f8b", cursor="hand2")
        credit.pack(anchor="e", padx=10, pady=(0, 6))
        credit.bind("<Button-1>", lambda _e: self._open_url(APP_AUTHOR_URL))

        # Drag & drop
        if _DND_OK:
            e_src.drop_target_register(DND_FILES)
            e_src.dnd_bind("<<Drop>>", self._on_drop_single)
            self.listbox.drop_target_register(DND_FILES)
            self.listbox.dnd_bind("<<Drop>>", self._on_drop_batch)

    # --- startup checks --------------------------------------------------
    def _startup_checks(self):
        self.log("Checking dependencies ...")
        ok = True
        self.log(f"  ffmpeg : {FFMPEG or 'NOT FOUND'}")
        self.log(f"  ffprobe: {FFPROBE or 'NOT FOUND'}")
        ok = ok and bool(FFMPEG) and bool(FFPROBE)
        try:
            import torch
            if torch.cuda.is_available():
                self.log(f"  CUDA   : available -> {torch.cuda.get_device_name(0)}")
            else:
                self.log("  CUDA   : torch present but CUDA NOT available"); ok = False
        except Exception as e:
            self.log(f"  torch  : import failed -> {e}"); ok = False
        self.log(f"  NVENC  : {', '.join(NVENC) if NVENC else 'none detected (x264 only)'}")
        self.log(f"  DnD    : {'enabled' if _DND_OK else 'tkinterdnd2 not installed'}")
        if not ok:
            self.status_lbl.config(text="Missing dependencies — see log.")
            messagebox.showerror("Missing dependencies",
                                 "ffmpeg/ffprobe/CUDA torch missing. See log and README.")
            self.start_btn.config(state="disabled")
            self.preview_btn.config(state="disabled")
        else:
            self.log("All dependencies OK.")
            self.status_lbl.config(text="Ready.")

    # --- file pickers / dnd ---------------------------------------------
    _VID_FT = [("Video files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.flv *.mpg *.mpeg"),
               ("All files", "*.*")]

    def select_video(self):
        p = filedialog.askopenfilename(title="Select source video", filetypes=self._VID_FT)
        if p:
            self.src_path.set(p)
            if not self.dst_path.get():
                base, _ = os.path.splitext(p)
                self.dst_path.set(base + "_upscaled.mp4")

    def select_destination(self):
        p = filedialog.asksaveasfilename(title="Output file", defaultextension=".mp4",
                                         filetypes=[("MP4", "*.mp4"), ("Matroska", "*.mkv"), ("All", "*.*")])
        if p:
            self.dst_path.set(p)

    def select_out_dir(self):
        p = filedialog.askdirectory(title="Output folder")
        if p:
            self.out_dir.set(p)

    @staticmethod
    def _parse_drop(data):
        # tkinterdnd2 returns space-separated paths, braces around spaced paths.
        return re.findall(r"\{[^}]*\}|\S+", data)

    def _on_drop_single(self, event):
        paths = [p.strip("{}") for p in self._parse_drop(event.data)]
        if paths:
            self.src_path.set(paths[0])
            if not self.dst_path.get():
                base, _ = os.path.splitext(paths[0])
                self.dst_path.set(base + "_upscaled.mp4")

    def _on_drop_batch(self, event):
        for p in self._parse_drop(event.data):
            p = p.strip("{}")
            if os.path.isfile(p):
                self._batch_add(p)
        self.nb.select(1)

    # --- batch -----------------------------------------------------------
    def _batch_add(self, path):
        if path not in self.batch_files:
            self.batch_files.append(path)
            self.listbox.insert("end", path)

    def batch_add_files(self):
        for p in filedialog.askopenfilenames(title="Add videos", filetypes=self._VID_FT):
            self._batch_add(p)

    def batch_add_folder(self):
        d = filedialog.askdirectory(title="Add all videos in folder")
        if not d:
            return
        exts = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg")
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(exts):
                self._batch_add(os.path.join(d, name))

    def batch_remove(self):
        for i in reversed(self.listbox.curselection()):
            self.listbox.delete(i)
            del self.batch_files[i]

    def batch_clear(self):
        self.listbox.delete(0, "end")
        self.batch_files = []

    # --- presets ---------------------------------------------------------
    def apply_cartoon_preset(self):
        """One-click recommended settings for restoring old cartoons."""
        self.model_var.set(MODEL_OPTIONS[0])               # Cartoon / Anime
        self.res_var.set("Full HD 1080p (recommended)")
        # Prefer the GPU encoder (NVENC HEVC); fall back to x264 if unavailable.
        encs = encoder_options()
        hevc = next((e for e in encs if e.startswith("NVENC H.265")), None)
        self.encoder_var.set(hevc or "x264 (CPU, best quality)")
        self.quality_var.set("High quality")
        self.fps_var.set("Keep original")
        self.denoise_var.set(True)
        self.deint_var.set(False)
        self.crf_var.set(17)
        self.sat_var.set(1.15)
        self.con_var.set(1.04)
        self.tile_var.set(512)
        self.chunk_var.set(DEFAULT_CHUNK_SIZE)
        self.status_lbl.config(text="Old Cartoon preset applied.")
        self.log(f"Applied 'Old Cartoon' preset: Cartoon model, 1080p, "
                 f"{self.encoder_var.get()} / High, denoise ON, saturation 1.15, "
                 f"contrast 1.04, CQ/CRF 17, fps kept.")
        self.log("Tip: turn ON 'Deinterlace' only if the source is interlaced "
                 "(comb/line tearing on motion, e.g. DVD/TV rips).")

    # --- common params ---------------------------------------------------
    def _num(self, var, default, cast=float, lo=None, hi=None):
        """Read a Spinbox-backed var safely. A partially-typed/blank field makes
        var.get() raise TclError; fall back to default and repair the field so
        Preview/Start never silently die."""
        try:
            val = cast(var.get())
        except Exception:
            val = default
        if lo is not None:
            val = max(lo, val)
        if hi is not None:
            val = min(hi, val)
        try:
            var.set(val)
        except Exception:
            pass
        return val

    def _collect_params(self):
        return {
            "res_option": self.res_var.get(),
            "model_choice": self.model_var.get(),
            "quality_option": self.quality_var.get(),
            "encoder_choice": self.encoder_var.get(),
            "fps_option": self.fps_var.get(),
            "preview": self.preview_var.get(),
            "denoise": self.denoise_var.get(),
            "deinterlace": self.deint_var.get(),
            "crf": self._num(self.crf_var, DEFAULT_CRF, int, 0, 51),
            "saturation": self._num(self.sat_var, DEFAULT_SAT, float, 0.0, 3.0),
            "contrast": self._num(self.con_var, DEFAULT_CON, float, 0.0, 3.0),
            "tile": self._num(self.tile_var, DEFAULT_TILE_SIZE, int, 0, 4096),
            "chunk": self._num(self.chunk_var, DEFAULT_CHUNK_SIZE, int, 1, 100000),
        }

    def _persist(self):
        p = self._collect_params()
        save_config({
            "out_dir": self.out_dir.get(), "res": p["res_option"],
            "model": p["model_choice"], "quality": p["quality_option"],
            "encoder": p["encoder_choice"], "fps": p["fps_option"],
            "denoise": p["denoise"], "deinterlace": p["deinterlace"],
            "crf": p["crf"], "sat": p["saturation"], "con": p["contrast"],
            "tile": p["tile"], "chunk": p["chunk"],
        })

    # --- start / stop ----------------------------------------------------
    def start(self):
        if self.worker and self.worker.is_alive():
            return
        self._persist()
        base = self._collect_params()
        jobs = []
        if self.nb.index(self.nb.select()) == 0:
            src = self.src_path.get().strip()
            dst = self.dst_path.get().strip()
            if not src or not os.path.isfile(src):
                messagebox.showwarning("No video", "Select a valid source video."); return
            if not dst:
                messagebox.showwarning("No destination", "Select an output path."); return
            if os.path.abspath(src) == os.path.abspath(dst):
                messagebox.showwarning("Invalid output", "Output must differ from source."); return
            jobs.append((src, dst))
        else:
            if not self.batch_files:
                messagebox.showwarning("Empty queue", "Add videos to the batch queue."); return
            outd = self.out_dir.get().strip()
            if not outd or not os.path.isdir(outd):
                messagebox.showwarning("No output folder", "Choose a valid output folder."); return
            for src in self.batch_files:
                name, _ = os.path.splitext(os.path.basename(src))
                jobs.append((src, os.path.join(outd, name + "_upscaled.mp4")))

        self.stop_event.clear()
        self.start_btn.config(state="disabled")
        self.preview_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.progress["value"] = 0
        self.log("=" * 64)
        self.log(f"Starting {len(jobs)} job(s).")
        self.worker = threading.Thread(target=self._worker_main, args=(jobs, base), daemon=True)
        self.worker.start()

    def stop(self):
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            self.status_lbl.config(text="Stopping ...")
            self.log("Stop requested — finishing current frame and cleaning up ...")

    def _worker_main(self, jobs, base):
        total = len(jobs)
        logfile = None
        try:
            first_out_dir = os.path.dirname(jobs[0][1]) or APP_DIR
            logfile = open(os.path.join(first_out_dir,
                           "upscaler_" + time.strftime("%Y%m%d_%H%M%S") + ".log"),
                           "w", encoding="utf-8")
        except Exception:
            logfile = None

        def msg(kind, payload):
            if kind == "log" and logfile:
                try:
                    logfile.write(str(payload) + "\n"); logfile.flush()
                except Exception:
                    pass
            self.queue.put((kind, payload))

        try:
            for idx, (src, dst) in enumerate(jobs):
                if self.stop_event.is_set():
                    break
                params = dict(base)
                params["src"], params["dst"] = src, dst
                prefix = f"[{idx + 1}/{total}] {os.path.basename(src)} — "

                def wrapped(kind, payload, _p=prefix, _i=idx):
                    if kind == "progress":
                        overall = (_i + payload / 100.0) / total * 100.0
                        self.queue.put(("progress", overall))
                    elif kind == "status":
                        self.queue.put(("status", _p + str(payload)))
                    elif kind == "file_done":
                        if logfile:
                            try:
                                logfile.write("DONE " + str(payload) + "\n")
                            except Exception:
                                pass
                        self.queue.put(("last_output", payload))
                    else:
                        msg(kind, payload)

                msg("log", "=" * 50)
                msg("log", prefix + "starting")
                run_pipeline(params, wrapped, self.stop_event)

            if self.stop_event.is_set():
                self.queue.put(("cancelled", None))
            else:
                self.queue.put(("all_done", total))
        except Cancelled:
            self.queue.put(("cancelled", None))
        except Exception as e:
            self.queue.put(("log", "ERROR: " + str(e)))
            self.queue.put(("log", traceback.format_exc()))
            self.queue.put(("error", str(e)))
        finally:
            if logfile:
                try:
                    logfile.close()
                except Exception:
                    pass

    # --- preview frame ---------------------------------------------------
    def preview(self):
        try:
            if self.worker and self.worker.is_alive():
                messagebox.showinfo("Busy", "A job is running. Stop it first to preview.")
                return
            src = self.src_path.get().strip()
            if self.nb.index(self.nb.select()) == 1 and self.batch_files:
                src = self.batch_files[0]
            if not src or not os.path.isfile(src):
                messagebox.showwarning("No video", "Select a video first (Single tab).")
                return
            params = self._collect_params()
            self._persist()
            params["src"] = src
            self.preview_btn.config(state="disabled")
            self.status_lbl.config(text="Rendering preview frame ...")
            self.log("Preview: rendering one frame with current settings "
                     "(model/resolution/denoise/deinterlace/tile + saturation/contrast). "
                     "Note: encoder, CRF and FPS only affect the encoded video, not this still.")
            threading.Thread(target=self._preview_worker, args=(params,), daemon=True).start()
        except Exception as e:
            messagebox.showerror("Preview failed", str(e))
            self.preview_btn.config(state="normal")

    def _preview_worker(self, params):
        try:
            src_img, out_img, model_key = preview_frame(params, lambda t: self.queue.put(("log", t)))
            self.queue.put(("preview_ready", (src_img, out_img, model_key)))
        except Exception as e:
            self.queue.put(("log", "Preview error: " + str(e)))
            self.queue.put(("preview_error", str(e)))

    def _show_preview(self, src_img, out_img, model_key):
        import cv2
        from PIL import Image, ImageTk
        win = tk.Toplevel(self)
        win.title(f"Before / After preview — {MODELS[model_key]['file']}")
        max_w = 620

        def to_photo(img_bgr, target_w):
            h, w = img_bgr.shape[:2]
            scale = target_w / w
            disp = cv2.resize(img_bgr, (target_w, max(1, int(h * scale))),
                              interpolation=cv2.INTER_NEAREST)
            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            return ImageTk.PhotoImage(Image.fromarray(rgb))

        left = to_photo(src_img, max_w)
        right = to_photo(out_img, max_w)
        self._preview_imgs = [left, right]  # keep refs
        ttk.Label(win, text=f"BEFORE  ({src_img.shape[1]}x{src_img.shape[0]})").grid(row=0, column=0, padx=6, pady=4)
        ttk.Label(win, text=f"AFTER  ({out_img.shape[1]}x{out_img.shape[0]})").grid(row=0, column=1, padx=6, pady=4)
        ttk.Label(win, image=left).grid(row=1, column=0, padx=6, pady=6)
        ttk.Label(win, image=right).grid(row=1, column=1, padx=6, pady=6)

    def open_output(self):
        target = self.last_output or (self.dst_path.get().strip() or self.out_dir.get().strip())
        if not target:
            return
        folder = target if os.path.isdir(target) else os.path.dirname(target)
        if folder and os.path.isdir(folder):
            try:
                os.startfile(folder)  # type: ignore[attr-defined]
            except Exception:
                pass

    def _open_url(self, url):
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass

    # --- queue poll ------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "log":
                    self.log(payload)
                elif kind == "status":
                    self.status_lbl.config(text=payload)
                elif kind == "progress":
                    self.progress["value"] = payload
                elif kind == "last_output":
                    self.last_output = payload
                    self.open_btn.config(state="normal")
                elif kind == "all_done":
                    self._job_finished()
                    self.status_lbl.config(text="All done.")
                    messagebox.showinfo("Finished", f"Completed {payload} file(s).")
                elif kind == "cancelled":
                    self._job_finished()
                    self.status_lbl.config(text="Cancelled.")
                elif kind == "error":
                    self._job_finished()
                    self.status_lbl.config(text="Error — see log.")
                    messagebox.showerror("Processing failed", payload)
                elif kind == "preview_ready":
                    self.preview_btn.config(state="normal")
                    self.status_lbl.config(text="Preview ready.")
                    self._show_preview(*payload)
                elif kind == "preview_error":
                    self.preview_btn.config(state="normal")
                    self.status_lbl.config(text="Preview failed — see log.")
                    messagebox.showerror("Preview failed", payload)
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _job_finished(self):
        self.start_btn.config(state="normal")
        self.preview_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def log(self, text):
        self.log_box.config(state="normal")
        self.log_box.insert("end", str(text) + "\n")
        self.log_box.see("end")
        self.log_box.config(state="disabled")

    def _on_close(self):
        self._persist()
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
        self.destroy()


def run_selftest(argv):
    """Headless self-test of the packaged build:
       VideoUpscaler.exe --selftest <input> <output> [result_file]
    Runs a 30s-preview render (cartoon preset) and writes a result file. Used to
    verify the frozen GPU pipeline; writes to a file because a windowed build has
    no console."""
    args = [a for a in argv[1:] if a != "--selftest"]
    inp = args[0] if len(args) > 0 else os.path.join(USER_DATA_DIR, "sample.mp4")
    outp = args[1] if len(args) > 1 else os.path.join(USER_DATA_DIR, "selftest_out.mp4")
    res = args[2] if len(args) > 2 else os.path.join(USER_DATA_DIR, "selftest_result.txt")
    lines = []

    def msg(kind, payload):
        if kind in ("log", "status"):
            lines.append(f"[{kind}] {payload}")

    try:
        enc = next((e for e in encoder_options() if e.startswith("NVENC H.265")),
                   "x264 (CPU, best quality)")
        params = dict(
            src=inp, dst=outp,
            res_option="Full HD 1080p (recommended)",
            model_choice=MODEL_OPTIONS[0], quality_option="Fast",
            encoder_choice=enc, fps_option="Keep original",
            preview=True, denoise=True, deinterlace=False,
            crf=20, saturation=1.15, contrast=1.04, tile=512, chunk=DEFAULT_CHUNK_SIZE)
        run_pipeline(params, msg, None)
        info = probe_video(outp)
        ok = os.path.isfile(outp) and os.path.getsize(outp) > 0
        with open(res, "w", encoding="utf-8") as f:
            f.write(("SELFTEST_OK" if ok else "SELFTEST_FAIL") + "\n")
            f.write(f"ffmpeg={FFMPEG}\n")
            f.write(f"output={outp}\nsize={os.path.getsize(outp) if ok else 0}\n")
            f.write(f"probe={info}\n\n")
            f.write("\n".join(lines[-40:]))
    except Exception as e:
        with open(res, "w", encoding="utf-8") as f:
            f.write("SELFTEST_FAIL\n")
            f.write(str(e) + "\n" + traceback.format_exc() + "\n")
            f.write("\n".join(lines[-40:]))


def main():
    App().mainloop()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        run_selftest(sys.argv)
    else:
        main()
