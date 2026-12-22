"""
Grad-CAM explainability for the MobileNetV2 Food-101 model (Sarcina 7).

Grad-CAM shows which part of the image pushed the model toward the predicted
class: the gradient of the predicted class score is taken with respect to the
last convolutional feature map, global-average-pooled into channel weights,
and combined with the activations.

Usage:
    python -m ml.gradcam --model model/food101_mobilenetv2.keras --image path/to/photo.jpg --out gradcam.png
"""

from __future__ import annotations

import argparse
from typing import Optional

from ml import config as C


def load_and_prepare(image_path: str, img_size: int = C.IMG_SIZE):
    """Load a JPEG/PNG as RGB, resize to 224x224 and apply MobileNetV2 preprocessing."""
    import numpy as np
    from PIL import Image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img = Image.open(image_path).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return img, np.expand_dims(preprocess_input(arr.copy()), axis=0)


def build_grad_model(model, layer_name: str):
    """
    Rebuild the model as `inputs -> [feature map of layer_name, predictions]`.

    The graph is recreated by calling the existing layers on a fresh Input.
    This works in Keras 3 also after `load_model`: the outputs of layers of a
    deserialized functional model cannot be wired into a new Model directly.

    For Grad-CAM on MobileNetV2, `layer_name` (`out_relu`) is the last layer of
    the nested MobileNetV2 base, so the base output is the feature map.
    """
    import tensorflow as tf

    top_names = [l.name for l in model.layers]
    inputs = tf.keras.Input(shape=model.input_shape[1:], name="gradcam_input")
    x = inputs
    feature = None
    for layer in model.layers[1:]:  # skip the InputLayer
        x = layer(x, training=False)
        if layer.name == layer_name:
            feature = x
        else:
            sub = getattr(layer, "layers", None)
            if sub and layer_name in [s.name for s in sub]:
                if sub[-1].name != layer_name:
                    raise ValueError(
                        f"Layer '{layer_name}' is inside '{layer.name}' but is not its last layer; "
                        f"use '{sub[-1].name}' as Grad-CAM target."
                    )
                feature = x
    if feature is None:
        raise ValueError(f"Layer '{layer_name}' not found in the model. Top-level layers: {top_names}")
    return tf.keras.Model(inputs, [feature, x], name="gradcam_model")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name: str = C.LAST_CONV_LAYER, pred_index: Optional[int] = None):
    """Return a normalized Grad-CAM heatmap (H, W) in [0, 1] for one image batch."""
    import numpy as np
    import tensorflow as tf

    grad_model = build_grad_model(model, last_conv_layer_name)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_score = predictions[:, pred_index]
    grads = tape.gradient(class_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # channel weights
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy(), int(pred_index)


def overlay_heatmap(pil_image, heatmap, alpha: float = 0.45):
    """Blend the heatmap (jet colormap) over the original image, resized to 224x224."""
    import matplotlib

    cm = matplotlib.colormaps["jet"]
    import numpy as np
    from PIL import Image

    heatmap = np.asarray(Image.fromarray(np.uint8(heatmap * 255)).resize((C.IMG_SIZE, C.IMG_SIZE), Image.Resampling.BILINEAR)) / 255.0
    colored = (cm(heatmap)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(pil_image.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE)), dtype=np.uint8)
    overlay = (colored * alpha + base * (1 - alpha)).astype(np.uint8)
    return Image.fromarray(overlay)


def explain_image(image_path: str, model, class_names: list[str], out_path: Optional[str] = None) -> dict:
    """Compute Grad-CAM for one image and optionally save a side-by-side PNG."""
    import numpy as np

    pil_img, img_array = load_and_prepare(image_path)
    probs = model.predict(img_array, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]
    pred_index = int(top[0])
    heatmap, _ = make_gradcam_heatmap(img_array, model, C.LAST_CONV_LAYER, pred_index)
    overlay = overlay_heatmap(pil_img, heatmap)

    result = {
        "image": image_path,
        "predicted_class": class_names[pred_index],
        "confidence": round(float(probs[pred_index]) * 100, 2),
        "top3": [{"class": class_names[int(i)], "confidence": round(float(probs[int(i)]) * 100, 2)} for i in top],
    }

    if out_path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(11, 4))
        axes[0].imshow(pil_img)
        axes[0].set_title("Original")
        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title("Grad-CAM")
        axes[2].imshow(overlay)
        axes[2].set_title(f"{class_names[pred_index]} ({result['confidence']}%)")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM for one image")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="gradcam.png")
    args = parser.parse_args()

    import json

    import tensorflow as tf

    model = tf.keras.models.load_model(args.model)
    class_names = json.load(open(C.CLASS_NAMES_PATH, encoding="utf-8"))
    info = explain_image(args.image, model, class_names, out_path=args.out)
    print(info)


if __name__ == "__main__":
    main()
