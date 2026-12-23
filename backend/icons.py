"""Generate PWA / home-screen icons for HealthVision AI from the eye logo.

Source: frontend/static/images/logo-eye.png (graphite eye on a transparent
background). Exports the PNG sizes required by the web app manifest, plus an
opaque apple-touch-icon and a maskable variant that respects the safe zone
used by Android launchers.
"""

import os

from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS_DIR = os.path.join(BASE_DIR, "frontend", "static", "icons")
LOGO_PATH = os.path.join(BASE_DIR, "frontend", "static", "images", "logo-eye.png")
DOCS_ASSETS_DIR = os.path.join(BASE_DIR, "docs", "assets")

BACKGROUND = (248, 249, 250)  # app background, opaque for iOS and maskable icons


def _load_mark() -> Image.Image:
    """Load the eye logo and crop it to its visible pixels."""
    mark = Image.open(LOGO_PATH).convert("RGBA")
    bbox = mark.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox()
    return mark.crop(bbox)


def _compose(mark: Image.Image, pixels: int, width_ratio: float, opaque: bool) -> Image.Image:
    """Center the mark on a square canvas, fitting it to width_ratio of the side."""
    fill = BACKGROUND + (255,) if opaque else (0, 0, 0, 0)
    canvas = Image.new("RGBA", (pixels, pixels), fill)
    target_w = max(1, int(round(pixels * width_ratio)))
    target_h = max(1, int(round(mark.height * target_w / mark.width)))
    resized = mark.resize((target_w, target_h), Image.Resampling.LANCZOS)
    canvas.alpha_composite(resized, ((pixels - target_w) // 2, (pixels - target_h) // 2))
    return canvas.convert("RGB") if opaque else canvas


def _save(img: Image.Image, folder: str, name: str, pixels: int) -> None:
    os.makedirs(folder, exist_ok=True)
    resized = img.resize((pixels, pixels), Image.Resampling.LANCZOS)
    resized.save(os.path.join(folder, name), format="PNG", optimize=True)
    print(f"wrote {os.path.relpath(os.path.join(folder, name), BASE_DIR)} ({pixels}x{pixels})")


def generate_icons() -> None:
    mark = _load_mark()

    # Standard icons: transparent background, eye fills most of the square.
    standard = _compose(mark, 1024, 0.92, opaque=False)
    _save(standard, ICONS_DIR, "icon-192.png", 192)
    _save(standard, ICONS_DIR, "icon-512.png", 512)

    # Maskable icon: opaque background, mark inside the 80% safe zone.
    maskable = _compose(mark, 1024, 0.64, opaque=True)
    _save(maskable, ICONS_DIR, "icon-512-maskable.png", 512)

    # iOS apple-touch-icon: opaque background, iOS applies its own rounded mask.
    touch = _compose(mark, 1024, 0.76, opaque=True)
    _save(touch, ICONS_DIR, "icon-180.png", 180)
    _save(touch, DOCS_ASSETS_DIR, "favicon-180.png", 180)


if __name__ == "__main__":
    generate_icons()
