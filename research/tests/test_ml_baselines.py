import numpy as np
from PIL import Image, ImageDraw
import pytest

from ai_engine.preprocessing.document import prepare_page
from ai_engine.features.hog import extract_hog
from research.training.ml_baselines import evaluate, extract_partition, train_models


def test_preprocessing_preserves_aspect_and_white_padding():
    image = Image.new("RGB", (400, 100), "black")
    result = prepare_page(image)
    assert result.mode == "L" and result.size == (192, 256)
    assert result.getpixel((0, 0)) == 255
    assert result.getpixel((96, 128)) == 0


def test_hog_shape_and_determinism():
    image = Image.new("L", (120, 160), 255)
    ImageDraw.Draw(image).rectangle((10, 20, 90, 30), fill=0)
    a, b = extract_hog(image), extract_hog(image)
    assert a.shape == (5940,)
    assert a.dtype == np.float32 and np.isfinite(a).all()
    assert np.array_equal(a, b)
    assert np.any(a > 0)


def test_test_images_are_not_read(tmp_path):
    with pytest.raises(ValueError, match="Test image access"):
        extract_partition(tmp_path, [{"split": "test"}])


def test_metrics_include_all_labels():
    result = evaluate(["A", "B"], ["A", "A"], ["A", "B"])
    assert result["accuracy"] == 0.5
    assert result["macro_f1"] == pytest.approx(1 / 3)
    assert result["confusion_matrix"] == [[1, 0], [1, 0]]


def test_train_models_synthetic():
    rng = np.random.default_rng(42)
    x = np.concatenate([rng.normal(-2, .1, (12, 4)), rng.normal(2, .1, (12, 4))])
    y = np.array(["A"] * 12 + ["B"] * 12)
    trials, best = train_models(x, y, x, y, ["A", "B"])
    assert len(trials) == 6
    assert set(best) == {"majority", "linear_svm", "rbf_svm"}
    assert best["linear_svm"][0]["macro_f1"] == 1.0
