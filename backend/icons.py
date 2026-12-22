"""
Generate PWA / home-screen icons for HealthVision AI.

Draws the brand mark (teal badge with graphite apple glyph) and exports the
PNG sizes required by the web app manifest, including a maskable variant that
respects the 80% safe zone used by Android launchers.
"""

import os

from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONS_DIR = os.path.join(BASE_DIR, "frontend", "static", "icons")

PALETTE = {
    "graphite": (51, 50, 50),
    "teal": (154, 188, 167),
    "white": (255, 255, 255),
}

RENDER_SIZE = 1024


def _draw_icon(scale: float) -> Image.Image:
    """Draw the app mark on a full-bleed teal canvas at RENDER_SIZE x RENDER_SIZE."""
    size = RENDER_SIZE
    img = Image.new("RGB", (size, size), PALETTE["teal"])
    draw = ImageDraw.Draw(img)

    half = 0.32 * size * scale
    x0 = size / 2 - half
    y0 = size / 2 - half
    length = 2 * half

    # Graphite rounded-square badge
    draw.rounded_rectangle(
        [x0, y0, x0 + length, y0 + length],
        radius=int(length * 0.30),
        fill=PALETTE["graphite"],
    )

    # Apple body: rounded base plus two upper lobes so it reads as an apple
    draw.ellipse(
        [x0 + 0.27 * length, y0 + 0.40 * length, x0 + 0.73 * length, y0 + 0.74 * length],
        fill=PALETTE["teal"],
    )
    draw.ellipse(
        [x0 + 0.26 * length, y0 + 0.33 * length, x0 + 0.52 * length, y0 + 0.60 * length],
        fill=PALETTE["teal"],
    )
    draw.ellipse(
        [x0 + 0.48 * length, y0 + 0.33 * length, x0 + 0.74 * length, y0 + 0.60 * length],
        fill=PALETTE["teal"],
    )

    # Top dimple
    draw.ellipse(
        [x0 + 0.455 * length, y0 + 0.325 * length, x0 + 0.545 * length, y0 + 0.395 * length],
        fill=PALETTE["graphite"],
    )

    # Stem
    draw.line(
        [(x0 + 0.50 * length, y0 + 0.355 * length), (x0 + 0.535 * length, y0 + 0.235 * length)],
        fill=PALETTE["teal"],
        width=max(2, int(0.035 * length)),
    )

    # White highlight dot
    r = 0.075 * length
    cx = x0 + 0.50 * length
    cy = y0 + 0.55 * length
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=PALETTE["white"])

    return img


def _save(img: Image.Image, name: str, pixels: int) -> None:
    os.makedirs(ICONS_DIR, exist_ok=True)
    resized = img.resize((pixels, pixels), Image.Resampling.LANCZOS)
    resized.save(os.path.join(ICONS_DIR, name), format="PNG")
    print(f"wrote static/icons/{name} ({pixels}x{pixels})")


def generate_icons() -> None:
    standard = _draw_icon(1.0)
    maskable = _draw_icon(0.78)  # keeps the mark inside the maskable safe zone

    _save(standard, "icon-192.png", 192)
    _save(standard, "icon-512.png", 512)
    _save(maskable, "icon-512-maskable.png", 512)
    _save(standard, "icon-180.png", 180)  # iOS apple-touch-icon


if __name__ == "__main__":
    generate_icons()
