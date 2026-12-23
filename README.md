# Pixora - Image Quality Enhancer

A local web app for enhancing image quality with a clean, calm UI. It upscales and refines photos using OpenCV-based processing (Lanczos/bicubic upscale, denoise, unsharp mask, local clarity/texture, tone controls) and exports the result as PNG/JPEG/WebP.

![Pixora UI](screenshots/ui.png)

## Features
- Drag-and-drop upload (JPG/PNG/WebP/BMP/TIFF)
- Enhancement controls: scale (1x-4x), sharpness, denoise, clarity, texture, brightness, contrast, saturation
- Presets: Soft, Natural, Crisp
- Side-by-side Before/After compare slider + zoom
- FastAPI backend + vanilla HTML/CSS/JS frontend

## Setup (Windows)

1. Create/activate a virtual environment (optional but recommended)
2. Install dependencies
3. Run the server

```powershell
cd "image-enhancer"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```

Then open: http://127.0.0.1:8000

## Notes
- "Enhance quality" here means classic super-resolution/upscaling + detail/denoise/tone adjustments (not a generative AI model). It works fully offline.
- For very large images, processing may take longer; the app includes a 40MP safety guard.

## Project structure
```
image-enhancer/
  backend/
    main.py
  frontend/
    index.html
  screenshots/
    ui.png
  uploads/
  outputs/
  requirements.txt
  run.bat
  README.md
```
