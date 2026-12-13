import numpy as np
import torch
import pytest

from ai_engine.features.text import make_text_model
from ai_engine.models.calibration import (
    calibration_metrics, choose_threshold, fit_temperature, route_predictions, temperature_scale,
)
from ai_engine.models.explain import gradcam, text_contributions
from ai_engine.models.visual import make_resnet, normalize


def test_temperature_preserves_decisions():
    p = np.array([[.8,.2],[.2,.8],[.7,.3],[.9,.1]])
    y = np.array([0,1,1,0])
    t = fit_temperature(p,y)
    q = temperature_scale(p,t)
    assert np.allclose(q.sum(1),1)
    assert np.array_equal(q.argmax(1),p.argmax(1))
    assert calibration_metrics(q,y)["nll"] <= calibration_metrics(p,y)["nll"] + 1e-7


def test_review_fallback():
    p = np.array([[.99,.01],[.99,.01],[.6,.4]])
    assert route_predictions(p,[True,False,True],.9).tolist() == [True,False,False]
    assert not route_predictions(p,[True]*3,None).any()


def test_threshold_conservative():
    p = np.tile([.98,.02],(100,1))
    chosen,_ = choose_threshold(p,np.zeros(100,dtype=int),[True]*100)
    assert chosen["accepted"] == 100
    chosen,_ = choose_threshold(p,np.ones(100,dtype=int),[True]*100)
    assert chosen["threshold"] is None and chosen["review"] == 100


def test_gradcam_shape():
    model = make_resnet(pretrained=False).eval()
    x = normalize(torch.zeros((1,1,256,192),dtype=torch.uint8),"resnet18")
    cam = gradcam(model,x,0)
    assert cam.shape == (256,192) and np.isfinite(cam).all()
    assert cam.min() >= 0 and cam.max() <= 1.000001


def test_text_margin_contrast():
    model = make_text_model()
    model.fit(["annual report finance"]*4+["email sender inbox"]*4+["scientific study method"]*4,
              ["Report"]*4+["Email"]*4+["Scientific"]*4)
    text = "annual report finance"
    result = text_contributions(model,text,"Report","Email")
    margins = model.decision_function([text])[0]
    a,b = list(model.classes_).index("Report"),list(model.classes_).index("Email")
    assert result["margin_difference"] == pytest.approx(margins[a]-margins[b])
