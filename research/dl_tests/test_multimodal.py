import numpy as np
import pytest

from ai_engine.features.text import clean_text, make_text_model
from ai_engine.models.fusion import fuse_scores, softmax
from research.training.multimodal import ocr_row, quality, usable


def test_clean_text_masks_long_numbers():
    assert clean_text("  REPORT  12345678\n  2020 ") == "report longnumber 2020"


def test_fusion_falls_back_to_visual_for_empty_ocr():
    visual = np.array([[3., 0.], [3., 0.]])
    text = np.array([[0., 9.], [0., 9.]])
    result = fuse_scores(visual, text, [True, False], 0.25)
    assert result.argmax(1).tolist() == [1, 0]
    assert np.allclose(result[1], softmax(visual)[1])


def test_visual_only_endpoint():
    visual = np.array([[1000., -1000.]])
    text = np.array([[0., 1.]])
    assert np.allclose(fuse_scores(visual, text, [True], 1.0), softmax(visual))


def test_reject_invalid_weight():
    with pytest.raises(ValueError):
        fuse_scores([[1, 2]], [[3, 4]], [True], 2)


def test_ocr_test_guard(tmp_path):
    with pytest.raises(ValueError, match="Test image access"):
        ocr_row(tmp_path, {"split": "test"}, tmp_path, "test")


def test_ocr_quality_counts():
    result = quality(["", "one two three", ""], ["ok", "ok", "failed"],
                     [{"label": "A"}, {"label": "B"}, {"label": "B"}], 1)
    assert result["counts"] == {"short_or_empty": 1, "usable": 1, "failed": 1}
    assert not usable("two words")


def test_text_pipeline_synthetic():
    texts = ["annual business report financial"] * 4 + ["email message inbox sender"] * 4
    y = ["Report"] * 4 + ["Email"] * 4
    model = make_text_model()
    model.fit(texts, y)
    assert model.predict(["business report", "email sender"]).tolist() == ["Report", "Email"]
