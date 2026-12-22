"""
Generate clean, palette-aligned local PNG images for Planned Meals and Scanner demo samples.
All assets live under static/images/ and static/samples/ so the app renders crisply offline.
"""

import os
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(BASE_DIR, "frontend", "static", "images")
SAMPLES_DIR = os.path.join(BASE_DIR, "frontend", "static", "samples")

PALETTE = {
    "graphite": (51, 50, 50),
    "teal": (154, 188, 167),
    "teal_dark": (118, 155, 132),
    "blush": (247, 178, 173),
    "blush_deep": (222, 118, 112),
    "almond": (206, 183, 179),
    "silver": (183, 183, 183),
    "bg_soft": (248, 249, 250),
    "white": (255, 255, 255),
}


def _save_canvas(img: Image.Image, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.lower().endswith((".jpg", ".jpeg")):
        img.save(path, format="JPEG", quality=88)
    else:
        img.save(path, format="PNG")


def create_apple_sample(path: str) -> None:
    """Create a rich, studio-lit Apple image for MobileNetV2 / visual scanner demo."""
    size = 512
    img = Image.new("RGB", (size, size), PALETTE["bg_soft"])
    draw = ImageDraw.Draw(img)

    # Soft studio shadow under the apple
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow)
    s_draw.ellipse([146, 368, 366, 412], fill=(51, 50, 50, 48))
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    img = Image.alpha_composite(img.convert("RGBA"), shadow).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Apple body (crisp crimson red so HSV classifier + MobileNetV2 recognize Apple cleanly)
    draw.ellipse([130, 145, 310, 385], fill=(214, 54, 52))
    draw.ellipse([202, 145, 382, 385], fill=(202, 46, 46))
    draw.ellipse([155, 162, 357, 378], fill=(218, 56, 54))

    # Specular highlight
    highlight = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    h_draw = ImageDraw.Draw(highlight)
    h_draw.ellipse([180, 186, 232, 265], fill=(255, 225, 220, 110))
    highlight = highlight.filter(ImageFilter.GaussianBlur(10))
    img = Image.alpha_composite(img.convert("RGBA"), highlight).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Stem & leaf
    draw.line([(256, 165), (266, 108)], fill=(102, 72, 54), width=10)
    draw.polygon([(264, 128), (324, 98), (336, 134), (274, 148)], fill=(120, 174, 132))
    _save_canvas(img, path)


def create_banana_sample(path: str) -> None:
    """Create a studio-lit Banana sample image."""
    size = 512
    img = Image.new("RGB", (size, size), PALETTE["bg_soft"])
    draw = ImageDraw.Draw(img)
    draw.pieslice([105, 120, 410, 395], start=20, end=165, fill=(242, 206, 74))
    draw.pieslice([135, 105, 385, 330], start=25, end=160, fill=PALETTE["bg_soft"])
    draw.line([(125, 225), (140, 212)], fill=(112, 92, 60), width=12)
    _save_canvas(img, path)


def create_salad_sample(path: str) -> None:
    """Create a studio-lit Quinoa & Greens Salad Bowl sample image."""
    size = 512
    img = Image.new("RGB", (size, size), PALETTE["bg_soft"])
    draw = ImageDraw.Draw(img)
    # Bowl rim
    draw.ellipse([86, 86, 426, 426], fill=PALETTE["white"], outline=PALETTE["almond"], width=8)
    draw.ellipse([112, 112, 400, 400], fill=(112, 166, 122))
    # Greens, avocado & cherry tomatoes
    for box in ([140, 145, 250, 255], [240, 150, 360, 260], [160, 240, 285, 355], [250, 245, 355, 350]):
        draw.ellipse(box, fill=(134, 184, 142))
    draw.ellipse([195, 195, 315, 315], fill=PALETTE["almond"])
    for cx, cy in [(185, 195), (315, 205), (245, 320), (305, 295)]:
        draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(224, 92, 86))
    _save_canvas(img, path)


def create_meal_icon(path: str, kind: str) -> None:
    """Create minimalist circular meal plate artwork strictly within the HealthVision AI palette."""
    size = 256
    img = Image.new("RGB", (size, size), PALETTE["bg_soft"])
    draw = ImageDraw.Draw(img)

    # Outer plate
    draw.ellipse([20, 20, 236, 236], fill=PALETTE["white"], outline=PALETTE["almond"], width=5)
    draw.ellipse([36, 36, 220, 220], fill=PALETTE["bg_soft"])

    if kind == "breakfast":
        # Oatmeal bowl + berries + sliced banana
        draw.ellipse([54, 54, 202, 202], fill=PALETTE["almond"])
        draw.ellipse([66, 66, 190, 190], fill=(235, 222, 218))
        draw.ellipse([96, 86, 130, 120], fill=PALETTE["blush"])
        draw.ellipse([134, 102, 164, 132], fill=PALETTE["blush_deep"])
        draw.ellipse([86, 128, 122, 164], fill=PALETTE["teal"])
        draw.ellipse([132, 136, 166, 170], fill=PALETTE["graphite"])
    elif kind == "lunch":
        # Protein + grains + greens balanced plate
        draw.pieslice([52, 52, 204, 204], start=0, end=120, fill=PALETTE["teal"])
        draw.pieslice([52, 52, 204, 204], start=125, end=240, fill=PALETTE["blush"])
        draw.pieslice([52, 52, 204, 204], start=245, end=355, fill=PALETTE["almond"])
        draw.ellipse([116, 116, 140, 140], fill=PALETTE["white"])
    elif kind == "dinner":
        # Salmon + roasted veggies on dark slate accent
        draw.ellipse([54, 54, 202, 202], fill=PALETTE["white"], outline=PALETTE["silver"], width=2)
        draw.rounded_rectangle([74, 86, 182, 138], radius=16, fill=PALETTE["blush"])
        draw.ellipse([80, 146, 122, 188], fill=PALETTE["teal"])
        draw.ellipse([130, 146, 172, 188], fill=PALETTE["teal_dark"])
    else:  # snacks
        # Apple + almonds + yogurt cup
        draw.ellipse([68, 76, 146, 154], fill=PALETTE["blush_deep"])
        draw.line([(107, 78), (114, 56)], fill=PALETTE["graphite"], width=4)
        draw.ellipse([132, 108, 194, 170], fill=PALETTE["teal"])
        draw.ellipse([86, 146, 134, 184], fill=PALETTE["almond"])

    _save_canvas(img, path)


def generate_all() -> None:
    create_meal_icon(os.path.join(IMAGES_DIR, "meal_breakfast.png"), "breakfast")
    create_meal_icon(os.path.join(IMAGES_DIR, "meal_lunch.png"), "lunch")
    create_meal_icon(os.path.join(IMAGES_DIR, "meal_dinner.png"), "dinner")
    create_meal_icon(os.path.join(IMAGES_DIR, "meal_snacks.png"), "snacks")
    create_apple_sample(os.path.join(SAMPLES_DIR, "apple_sample.jpg"))
    create_banana_sample(os.path.join(SAMPLES_DIR, "banana_sample.jpg"))
    create_salad_sample(os.path.join(SAMPLES_DIR, "salad_sample.jpg"))


if __name__ == "__main__":
    generate_all()
    print("Generated meal icons and sample food images.")
