"""Generate favicons and PWA icons for HealthVision AI from the full eye image.

Source: frontend/static/images/logo-eye-full.png (the whole square image: black
eye on a white background). Every size is the full image, scaled to the square
without cropping, so the browser tab, the manifest icons, the maskable icon and
the apple-touch-icon all look the same.
"""

import os

from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS_DIR = os.path.join(BASE_DIR, "frontend", "static", "icons")
LOGO_PATH = os.path.join(BASE_DIR, "frontend", "static", "images", "logo-eye-full.png")
DOCS_ASSETS_DIR = os.path.join(BASE_DIR, "docs", "assets")


def _save(img: Image.Image, folder: str, name: str, pixels: int) -> None:
    os.makedirs(folder, exist_ok=True)
    resized = img.resize((pixels, pixels), Image.Resampling.LANCZOS).convert("RGB")
    path = os.path.join(folder, name)
    resized.save(path, format="PNG", optimize=True)
    print(f"wrote {os.path.relpath(path, BASE_DIR)} ({pixels}x{pixels})")


def generate_icons() -> None:
    img = Image.open(LOGO_PATH).convert("RGB")

    # Browser tab favicons (GitHub Pages and the Flask app).
    _save(img, BASE_DIR, "favicon.png", 512)
    _save(img, DOCS_ASSETS_DIR, "favicon-32.png", 32)
    _save(img, DOCS_ASSETS_DIR, "favicon-180.png", 180)
    _save(img, ICONS_DIR, "favicon-32.png", 32)
    _save(img, ICONS_DIR, "favicon-512.png", 512)

    # Web app manifest icons and iOS apple-touch-icon.
    _save(img, ICONS_DIR, "icon-192.png", 192)
    _save(img, ICONS_DIR, "icon-512.png", 512)
    _save(img, ICONS_DIR, "icon-512-maskable.png", 512)
    _save(img, ICONS_DIR, "icon-180.png", 180)


if __name__ == "__main__":
    generate_icons()
