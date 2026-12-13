"""Versioned, aspect-preserving preprocessing for visual baselines."""
from PIL import Image, ImageOps

PREPROCESSING_VERSION = "gray-letterbox-256x192-v1"
HEIGHT, WIDTH = 256, 192


def prepare_page(image: Image.Image) -> Image.Image:
    """Convert to grayscale and fit inside a white canvas without distortion."""
    gray = ImageOps.exif_transpose(image).convert("L")
    return ImageOps.pad(
        gray, (WIDTH, HEIGHT), method=Image.Resampling.LANCZOS, color=255
    )
