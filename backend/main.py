from __future__ import annotations

import io
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, ImageEnhance

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Pixora - Image Quality Enhancer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_PIXELS = 40_000_000  # 40MP safety guard for processing
MAX_UPLOAD = 25 * 1024 * 1024  # 25MB


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Unsupported or corrupted file.")
    return img


def _save_image(img_bgr: np.ndarray, path: Path, fmt: str, quality: int) -> None:
    fmt = fmt.lower()
    params: list[int] = []
    if fmt in ("jpg", "jpeg"):
        ext = ".jpg"
        params = [cv2.IMWRITE_JPEG_QUALITY, int(_clamp(quality, 40, 100)), cv2.IMWRITE_JPEG_OPTIMIZE, 1]
    elif fmt == "webp":
        ext = ".webp"
        params = [cv2.IMWRITE_WEBP_QUALITY, int(_clamp(quality, 40, 100))]
    else:
        ext = ".png"
        params = [cv2.IMWRITE_PNG_COMPRESSION, 4]

    out_path = path.with_suffix(ext)
    ok, buf = cv2.imencode(ext, img_bgr, params)
    if not ok:
        raise RuntimeError("Failed to encode output image.")
    buf.tofile(str(out_path))
    return out_path


def _unsharp_mask(img: np.ndarray, amount: float, radius: float, threshold: int = 0) -> np.ndarray:
    if amount <= 0:
        return img
    # radius controls blur sigma/kernel
    sigma = max(0.3, radius)
    k = int(max(3, round(sigma * 3) * 2 + 1))
    blurred = cv2.GaussianBlur(img, (k, k), sigma)
    if threshold <= 0:
        return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    # thresholded unsharp to avoid amplifying noise
    diff = cv2.subtract(img, blurred)
    low = np.abs(diff) < threshold
    diff[low] = 0
    return cv2.add(img, (diff * amount).astype(np.int16).clip(-255, 255).astype(np.uint8))


def _apply_clahe_color(img_bgr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return img_bgr
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clip = 0.8 + (strength * 2.2)  # 0.8..3.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    # blend with original based on strength for subtlety
    alpha = min(1.0, 0.35 + strength * 0.65)
    return cv2.addWeighted(out, alpha, img_bgr, 1 - alpha, 0)


def _denoise(img_bgr: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return img_bgr
    # strength 0-10
    s = _clamp(strength, 0, 10)
    # light: bilateral preserves edges; heavier: nlmeans
    if s <= 3:
        d = int(5 + s * 2)
        sigma = 10 + s * 8
        return cv2.bilateralFilter(img_bgr, d=d, sigmaColor=sigma, sigmaSpace=sigma)
    h = 3 + (s - 3) * 1.4  # ~3..12.8
    h = float(_clamp(h, 3, 13))
    template = 7
    search = 21
    return cv2.fastNlMeansDenoisingColored(img_bgr, None, h, h, template, search)


def _adjust_tone_color(img_bgr: np.ndarray, brightness: float, contrast: float, saturation: float, warmth: float) -> np.ndarray:
    # brightness -50..50, contrast 0.5..1.8, saturation 0..2, warmth -30..30
    img = img_bgr.astype(np.float32)

    # contrast & brightness in linear-ish space
    if contrast != 1.0 or brightness != 0:
        img = (img - 128.0) * contrast + 128.0 + brightness

    # warmth: adjust R/B channels slightly
    if warmth != 0:
        b, g, r = cv2.split(img)
        r = r + warmth * 0.6
        b = b - warmth * 0.6
        img = cv2.merge((b, g, r))

    img = np.clip(img, 0, 255).astype(np.uint8)

    if saturation != 1.0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        s = np.clip(s * saturation, 0, 255)
        hsv = cv2.merge((h, s, v)).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return img


def _texture_detail(img_bgr: np.ndarray, amount: float) -> np.ndarray:
    """Enhance local detail/texture without over-sharpening edges."""
    if amount <= 0:
        return img_bgr
    amount = _clamp(amount, 0, 2)
    # Detail enhancement (edge-preserving)
    # detailEnhance can overshoot; blend it
    try:
        detailed = cv2.detailEnhance(img_bgr, sigma_s=10, sigma_r=0.15)
    except Exception:
        # fallback: mild local contrast via blur difference
        blur = cv2.GaussianBlur(img_bgr, (0, 0), 3)
        detailed = cv2.addWeighted(img_bgr, 1.2, blur, -0.2, 0)
    alpha = 0.15 + amount * 0.35
    return cv2.addWeighted(detailed, alpha, img_bgr, 1 - alpha, 0)


def _auto_enhance_levels(img_bgr: np.ndarray, strength: float) -> np.ndarray:
    """Subtle auto-levels / white balance stretch."""
    if strength <= 0:
        return img_bgr
    strength = _clamp(strength, 0, 1)
    out = img_bgr.copy().astype(np.float32)
    # per-channel percentile stretch
    for c in range(3):
        ch = out[:, :, c]
        lo = np.percentile(ch, 1.0)
        hi = np.percentile(ch, 99.0)
        if hi - lo < 10:
            continue
        stretched = (ch - lo) * (255.0 / (hi - lo))
        out[:, :, c] = ch * (1 - strength) + stretched * strength
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance_image(
    img_bgr: np.ndarray,
    *,
    scale: float,
    upscale_method: str,
    denoise_strength: float,
    sharpen: float,
    clarity: float,
    texture: float,
    brightness: float,
    contrast: float,
    saturation: float,
    warmth: float,
    auto_levels: float,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = _clamp(scale, 1.0, 4.0)
    out_w = max(1, int(round(w * scale)))
    out_h = max(1, int(round(h * scale)))

    # Cap output size
    if out_w * out_h > MAX_PIXELS:
        # scale down to fit
        ratio = (MAX_PIXELS / (out_w * out_h)) ** 0.5
        out_w = max(1, int(out_w * ratio))
        out_h = max(1, int(out_h * ratio))

    work = img_bgr

    # Denoise before upscaling to avoid amplifying noise
    if denoise_strength > 0:
        work = _denoise(work, denoise_strength)

    # Upscale
    if (out_w, out_h) != (w, h):
        if upscale_method == "bicubic":
            interp = cv2.INTER_CUBIC
        else:
            interp = cv2.INTER_LANCZOS4
        work = cv2.resize(work, (out_w, out_h), interpolation=interp)

    # Auto levels (gentle)
    work = _auto_enhance_levels(work, auto_levels)

    # Clarity via CLAHE
    work = _apply_clahe_color(work, clarity)

    # Texture/detail
    work = _texture_detail(work, texture)

    # Sharpen (unsharp mask) after upscale
    if sharpen > 0:
        # adaptive radius/threshold based on scale
        radius = 1.0 + (scale - 1.0) * 0.25
        thr = 2 if denoise_strength > 0 else 0
        work = _unsharp_mask(work, amount=sharpen, radius=radius, threshold=thr)

    # Tone/color adjustments
    work = _adjust_tone_color(work, brightness, contrast, saturation, warmth)

    return work


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=500)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "name": "Pixora"}


@app.post("/api/enhance")
async def enhance(
    image: UploadFile = File(...),
    scale: float = Form(2.0),
    upscale_method: str = Form("lanczos"),
    denoise_strength: float = Form(1.5),
    sharpen: float = Form(0.8),
    clarity: float = Form(0.35),
    texture: float = Form(0.25),
    brightness: float = Form(0.0),
    contrast: float = Form(1.03),
    saturation: float = Form(1.05),
    warmth: float = Form(0.0),
    auto_levels: float = Form(0.25),
    output_format: str = Form("png"),
    quality: int = Form(92),
) -> JSONResponse:
    if not image.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    suffix = Path(image.filename).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    content = await image.read()
    if len(content) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail="File too large (max 25MB).")

    job_id = uuid.uuid4().hex[:12]
    in_path = UPLOAD_DIR / f"{job_id}{suffix}"
    in_path.write_bytes(content)

    try:
        img = _read_image(in_path)
    except Exception as e:
        in_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))

    h, w = img.shape[:2]
    if w * h > MAX_PIXELS:
        # downscale input to safe size while preserving aspect
        ratio = (MAX_PIXELS / (w * h)) ** 0.5
        new_w = max(1, int(w * ratio))
        new_h = max(1, int(h * ratio))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    # sanitize inputs
    upscale_method = upscale_method.lower().strip()
    if upscale_method not in ("lanczos", "bicubic"):
        upscale_method = "lanczos"
    output_format = output_format.lower().strip()
    if output_format not in ("png", "jpg", "jpeg", "webp"):
        output_format = "png"

    scale = float(_clamp(scale, 1.0, 4.0))
    denoise_strength = float(_clamp(denoise_strength, 0.0, 10.0))
    sharpen = float(_clamp(sharpen, 0.0, 2.0))
    clarity = float(_clamp(clarity, 0.0, 1.0))
    texture = float(_clamp(texture, 0.0, 2.0))
    brightness = float(_clamp(brightness, -50.0, 50.0))
    contrast = float(_clamp(contrast, 0.5, 1.8))
    saturation = float(_clamp(saturation, 0.0, 2.0))
    warmth = float(_clamp(warmth, -30.0, 30.0))
    auto_levels = float(_clamp(auto_levels, 0.0, 1.0))
    quality = int(_clamp(quality, 40, 100))

    t0 = time.time()
    try:
        out = enhance_image(
            img,
            scale=scale,
            upscale_method=upscale_method,
            denoise_strength=denoise_strength,
            sharpen=sharpen,
            clarity=clarity,
            texture=texture,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            warmth=warmth,
            auto_levels=auto_levels,
        )
    except Exception as e:
        in_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Enhancement failed: {e}")

    elapsed_ms = int((time.time() - t0) * 1000)

    out_base = OUTPUT_DIR / f"{job_id}_enhanced"
    try:
        out_path = _save_image(out, out_base, output_format, quality)
    except Exception as e:
        in_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to save output: {e}")

    # also create a small preview jpg for fast UI loading
    preview_path = OUTPUT_DIR / f"{job_id}_preview.jpg"
    preview = out.copy()
    ph, pw = preview.shape[:2]
    max_preview = 1600
    if max(pw, ph) > max_preview:
        r = max_preview / max(pw, ph)
        preview = cv2.resize(preview, (int(pw * r), int(ph * r)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if ok:
        buf.tofile(str(preview_path))

    # clean up original upload to save space
    try:
        in_path.unlink(missing_ok=True)
    except Exception:
        pass

    oh, ow = out.shape[:2]
    return JSONResponse(
        {
            "ok": True,
            "job_id": job_id,
            "original": {"width": w, "height": h, "filename": image.filename},
            "output": {
                "width": ow,
                "height": oh,
                "format": out_path.suffix.lstrip('.'),
                "filename": out_path.name,
                "url": f"/api/file/{out_path.name}",
                "preview_url": f"/api/file/{preview_path.name}" if preview_path.exists() else f"/api/file/{out_path.name}",
                "size_bytes": out_path.stat().st_size,
            },
            "settings": {
                "scale": scale,
                "upscale_method": upscale_method,
                "denoise_strength": denoise_strength,
                "sharpen": sharpen,
                "clarity": clarity,
                "texture": texture,
                "brightness": brightness,
                "contrast": contrast,
                "saturation": saturation,
                "warmth": warmth,
                "auto_levels": auto_levels,
                "output_format": output_format,
                "quality": quality,
            },
            "elapsed_ms": elapsed_ms,
        }
    )


@app.get("/api/file/{name}")
def get_file(name: str) -> FileResponse:
    # prevent path traversal
    safe = Path(name).name
    path = OUTPUT_DIR / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    ext = path.suffix.lower()
    media = "image/png"
    if ext in (".jpg", ".jpeg"):
        media = "image/jpeg"
    elif ext == ".webp":
        media = "image/webp"
    return FileResponse(str(path), media_type=media, filename=safe)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8010, reload=False)
