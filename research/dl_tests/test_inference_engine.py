from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from ai_engine.inference.engine import (
    InferenceEngine, InvalidDocument, decode_image, decide,
)
from ai_engine.inference.policy import LABELS, load_release


def image_bytes():
    buf = BytesIO()
    Image.new("RGB",(160,200),"white").save(buf,format="PNG")
    return buf.getvalue()


def release():
    return SimpleNamespace(visual_weight=.25,temperature=.32478013885673773,threshold=.7)


class Visual:
    def __call__(self,x):
        return torch.tensor([[12.]+[-5.]*9],device=x.device)


class Text:
    def decision_function(self,texts):
        return np.array([[12.]+[-5.]*9])


def test_valid_image():
    assert decode_image(image_bytes()).size == (160,200)


def test_invalid_image():
    with pytest.raises(InvalidDocument):
        decode_image(b"not an image")


def test_multiframe_rejected():
    buf = BytesIO()
    page = Image.new("L",(10,10))
    page.save(buf,format="TIFF",save_all=True,append_images=[page])
    with pytest.raises(InvalidDocument,match="Multi-page"):
        decode_image(buf.getvalue())


def test_release_rejects_tampered_policy(tmp_path):
    folder = tmp_path/"trustworthy-v1"
    folder.mkdir()
    (folder/"policy.json").write_text("{}")
    with pytest.raises(ValueError,match="checksum mismatch"):
        load_release(tmp_path)


def test_fusion_and_policy_match():
    z = np.array([[12.]+[-5.]*9])
    p,order,accepted = decide(z,z,True,release())
    assert accepted and order[0] == 0
    assert p.sum() == pytest.approx(1)
    _,_,accepted = decide(z,z,False,release())
    assert not accepted


def test_prediction_contract():
    engine = InferenceEngine(release(),Visual(),Text(),torch.device("cpu"),
                             ocr=lambda _: "advertisement product offer")
    result = engine.predict(image_bytes()).to_dict()
    assert result["label"] == LABELS[0]
    assert result["routing"] == "auto_archive_candidate"
    assert len(result["scores"]) == 10
    assert result["explanation"] is None


def test_missing_ocr_review():
    engine = InferenceEngine(release(),Visual(),Text(),torch.device("cpu"),ocr=lambda _: "")
    result = engine.predict(image_bytes())
    assert result.routing == "review"
    assert result.text_label is None
    assert "ocr_insufficient" in result.review_reasons


def test_ocr_failure_review():
    def fail(_):
        raise RuntimeError("OCR failed")
    engine = InferenceEngine(release(),Visual(),Text(),torch.device("cpu"),ocr=fail)
    result = engine.predict(image_bytes())
    assert result.ocr_status == "failed" and result.routing == "review"
    assert "ocr_failed" in result.review_reasons
