"""Image validation without importing the trained model or OCR runtime."""
import warnings
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from backend.app.services.classification import InvalidUpload

FORMAT_MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png", "TIFF": "image/tiff"}


def validate_image(data, media):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if FORMAT_MEDIA.get(image.format) != media:
                    raise InvalidUpload("Image format does not match Content-Type")
                if image.width * image.height > 25_000_000:
                    raise InvalidUpload("Image exceeds 25 million pixels")
                if getattr(image, "n_frames", 1) != 1:
                    raise InvalidUpload("Only single-page images are supported")
                image.load()
    except (UnidentifiedImageError, OSError, SyntaxError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidUpload("Invalid or unsafe image") from exc
