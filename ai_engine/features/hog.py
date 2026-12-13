"""HOG feature extractor shared by research and future inference."""
import numpy as np
from PIL import Image
from skimage.feature import hog

from ai_engine.preprocessing.document import prepare_page

FEATURE_VERSION = "hog-9-16x16-2x2-l2hys-v1"


def extract_hog(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(prepare_page(image), dtype=np.float32) / 255.0
    features = hog(
        pixels, orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), block_norm="L2-Hys",
        feature_vector=True, channel_axis=None,
    )
    return np.asarray(features, dtype=np.float32)
