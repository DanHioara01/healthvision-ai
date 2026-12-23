"""Generate PWA / home-screen icons for HealthVision AI from the eye logo.

Source: frontend/static/images/logo-eye.png (transparent eye mark). The mark is
recolored white and placed on a graphite badge so it stays visible in browser
tabs and on phone home screens. Exports the PNG sizes required by the web app
manifest, an apple-touch-icon and a maskable variant that respects the safe
zone used by Android launchers.
"""

import os

from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS_DIR = os.path.join(BASE_DIR, "frontend", "static", "icons")
LOGO_PATH = os.path.join(BASE_DIR, "frontend", "static", "images", "logo-eye.png")
DOCS_ASSETS_DIR = os.path.join(BASE_DIR, "docs", "assets")

RENDER_SIZE = 1024
MARK_COLOR = (255, 255, 255)  # white eye
BACKGROUND = (51, 50, 50)  # graphite badge
CORNER_RATIO = 0.22


def _load_mark() -> Image.Image:
    """Load the eye logo, crop it to its visible pixels and recolor it white."""
    mark = Image.open(LOGO_PATH).convert("RGBA")
    bbox = mark.getchannel("A").point(lambda v: 255 if v > 16 else 0).getbbox()
    alpha = mark.crop(bbox).getchannel("A")
    white = Image.new("RGBA", alpha.size, MARK_COLOR + (0,))
    white.putalpha(alpha)
    return white


def _compose(mark: Image.Image, width_ratio: float, full_bleed: bool) -> Image.Image:
    """Center the white mark on a graphite badge at RENDER_SIZE x RENDER_SIZE."""
    size = RENDER_SIZE
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    if full_bleed:
        draw.rectangle([0, 0, size, size], fill=BACKGROUND + (255,))
    else:
        draw.rounded_rectangle(
            [0, 0, size - 1, size - 1],
            radius=int(size * CORNER_RATIO),
            fill=BACKGROUND + (255,),
        )

    target_w = max(1, int(round(size * width_ratio)))
    target_h = max(1, int(round(mark.height * target_w / mark.width)))
    resized = mark.resize((target_w, target_h), Image.Resampling.LANCZOS)
    canvas.alpha_composite(resized, ((size - target_w) // 2, (size - target_h) // 2))
    return canvas


def _save(img: Image.Image, folder: str, name: str, pixels: int, opaque: bool) -> None:
    os.makedirs(folder, exist_ok=True)
    resized = img.resize((pixels, pixels), Image.Resampling.LANCZOS)
    if opaque:
        resized = resized.convert("RGB")
    resized.save(os.path.join(folder, name), format="PNG", optimize=True)
    print(f"wrote {os.path.relpath(os.path.join(folder, name), BASE_DIR)} ({pixels}x{pixels})")


def generate_icons() -> None:
    mark = _load_mark()

    # Rounded badge: transparent corners, white eye fills most of the badge.
    badge = _compose(mark, 0.70, full_bleed=False)
    _save(badge, BASE_DIR, "favicon.png", 512, opaque=False)
    _save(badge, ICONS_DIR, "favicon-512.png", 512, opaque=False)
    _save(badge, ICONS_DIR, "favicon-32.png", 32, opaque=False)
    _save(badge, DOCS_ASSETS_DIR, "favicon-32.png", 32, opaque=False)
    _save(badge, ICONS_DIR, "icon-192.png", 192, opaque=False)
    _save(badge, ICONS_DIR, "icon-512.png", 512, opaque=False)

    # Maskable icon: full-bleed graphite, mark inside the 80% safe zone.
    maskable = _compose(mark, 0.62, full_bleed=True)
    _save(maskable, ICONS_DIR, "icon-512-maskable.png", 512, opaque=True)

    # iOS apple-touch-icon: full-bleed square; iOS applies its own rounded mask.
    touch = _compose(mark, 0.74, full_bleed=True)
    _save(touch, ICONS_DIR, "icon-180.png", 180, opaque=True)
    _save(touch, DOCS_ASSETS_DIR, "favicon-180.png", 180, opaque=True)


if __name__ == "__main__":
    generate_icons()
