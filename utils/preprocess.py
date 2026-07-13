"""
Preprocessing utilities (torch)

Provides:
    preprocess_image(image_path)

Returns:
    - torch tensor (C,H,W)
    - original PIL image
"""

from PIL import Image, ImageEnhance
import torch
from torchvision import transforms
from .constants import MEAN, STD


# ================= PREPROCESS =================
def preprocess_image(image_path):
    """
    Load image and preprocess for model inference.

    Returns:
        tensor: torch.FloatTensor (C,H,W) normalized
        original: PIL.Image (for visualization)
    """

    img = Image.open(image_path).convert("RGB")
    original = img.copy()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),   # ✅ MUST MATCH TRAINING
        transforms.ToTensor(),
        transforms.Normalize(
            mean=MEAN,
            std=STD
        )
    ])

    tensor = transform(img)

    return tensor, original


# ================= VALIDATION =================
def validate_image(image_path):
    """Check if image is valid and usable."""
    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            if img.format not in ["JPEG", "JPG", "PNG"]:
                return False

            w, h = img.size
            if w < 50 or h < 50:
                return False

        return True

    except Exception:
        return False


# ================= IMAGE INFO =================
def get_image_info(image_path):
    """Return basic image metadata."""
    try:
        with Image.open(image_path) as img:
            return {
                "format": img.format,
                "mode": img.mode,
                "width": img.width,
                "height": img.height,
                "size": img.size
            }

    except Exception as e:
        raise RuntimeError(f"Image info error: {e}")


# ================= ENHANCEMENT =================
def enhance_image(image_path, output_path=None):
    """Enhance image for better visualization."""

    try:
        img = Image.open(image_path).convert("RGB")

        img = ImageEnhance.Contrast(img).enhance(1.2)
        img = ImageEnhance.Sharpness(img).enhance(1.1)

        if output_path:
            img.save(output_path, quality=95)

        return img

    except Exception as e:
        raise RuntimeError(f"Enhancement failed: {e}")
