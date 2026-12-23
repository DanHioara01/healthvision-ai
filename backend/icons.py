"""Generate favicons and PWA icons for HealthVision AI from the eye image.

Source: frontend/static/images/logo-eye-full.png (black eye on white). The
white margins around the drawing are trimmed so the whole eye is large enough
to read in a 16-32 px browser tab, then the mark is centered on a white square.
Browser tab favicons, manifest icons, maskable icon and apple-touch-icon all
use the same image.
"""

import os

from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS_DIR = os.path.join(BASE_DIR, "frontend", "static", "icons")
LOGO_PATH = os.path.join(BASE_DIR, "frontend", "static", "images", "logo-eye-full.png")
DOCS_ASSETS_DIR = os.path.join(BASE_DIR, "docs", "assets")

WHITE = (255, 255, 255)
PADDING_RATIO = 0.04  # white border kept around the eye, relative to its width


def _load_mark() -> Image.Image:
    """Load the full eye image and trim the empty white margins."""
    img = Image.open(LOGO_PATH).convert("RGB")
    mask = img.convert("L").point(lambda v: 255 if v < 235 else 0)
    bbox = mask.getbbox()
    return img.crop(bbox)


def _square(mark: Image.Image) -> Image.Image:
    """Center the trimmed mark on a white square canvas with a small padding."""
    side = int(round(max(mark.size) * (1 + 2 * PADDING_RATIO)))
    canvas = Image.new("RGB", (side, side), WHITE)
    canvas.paste(mark, ((side - mark.width) // 2, (side - mark.height) // 2))
    return canvas


def _save(img: Image.Image, folder: str, name: str, pixels: int) -> None:
    os.makedirs(folder, exist_ok=True)
    resized = img.resize((pixels, pixels), Image.Resampling.LANCZOS).convert("RGB")
    path = os.path.join(folder, name)
    resized.save(path, format="PNG", optimize=True)
    print(f"wrote {os.path.relpath(path, BASE_DIR)} ({pixels}x{pixels})")


def generate_icons() -> None:
    img = _square(_load_mark())

    # Browser tab favicons (GitHub Pages and the Flask app).
    _save(img, BASE_DIR, "favicon.png", 512)
    _save(img, DOCS_ASSETS_DIR, "favicon-32.png", 32)
    _save(img, DOCS_ASSETS_DIR, "favicon-180.png", 180)
    _save(img, ICONS_DIR, "favicon-32.png", 32)
    _save(img, ICONS_DIR, "favicon-512.png", 512)
    img.resize((256, 256), Image.Resampling.LANCZOS).convert("RGB").save(
        os.path.join(BASE_DIR, "favicon.ico"),
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48)],
    )
    print("wrote favicon.ico (16, 32, 48)")

    # Web app manifest icons and iOS apple-touch-icon.
    _save(img, ICONS_DIR, "icon-192.png", 192)
    _save(img, ICONS_DIR, "icon-512.png", 512)
    _save(img, ICONS_DIR, "icon-512-maskable.png", 512)
    _save(img, ICONS_DIR, "icon-180.png", 180)


if __name__ == "__main__":
    generate_icons()
