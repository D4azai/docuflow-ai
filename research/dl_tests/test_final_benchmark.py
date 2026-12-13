import numpy as np
import pytest

from research.evaluation.final_benchmark import (
    evaluate_policy, group_bootstrap, macro_f1_indices, test_image_path as image_path,
    text_predictions, verified,
)
from research.training.ml_baselines import LABELS, evaluate


def test_only_test_rows(tmp_path):
    with pytest.raises(ValueError,match="test rows only"):
        image_path(tmp_path,{"split":"validation"})


def test_artifact_hash_rejects_change(tmp_path):
    p = tmp_path/"model"
    p.write_bytes(b"changed")
    with pytest.raises(ValueError,match="hash mismatch"):
        verified(p,"0"*64)


def test_text_majority_fallback():
    margins = np.zeros((2,len(LABELS)))
    margins[:,0] = 2
    assert text_predictions(margins,[True,False],"Memo").tolist() == ["ADVE","Memo"]


def test_macro_f1_matches_sklearn():
    y = np.arange(10)
    p = y.copy()
    p[0] = 1
    assert macro_f1_indices(y,p) == pytest.approx(evaluate(
        np.array(LABELS)[y],np.array(LABELS)[p],LABELS)["macro_f1"])


def test_paired_group_bootstrap_identical_predictions():
    y = np.arange(10)
    result = group_bootstrap(y,y,y,[str(i//2) for i in y],replicates=20)
    assert result["fusion_minus_resnet_macro_f1"] == [0.0,0.0]
    assert result["groups"] == 5


def test_frozen_policy_routes_unavailable_text_to_review():
    p = np.full((3,10),0.01)
    p[:,0] = 0.91
    result = evaluate_policy(p,np.array([0,0,1]),np.array([True,False,True]),
                             {"temperature":0.32478013885673773,"threshold":0.7})
    assert result["selective"]["accepted"] == 2
    assert result["selective"]["accepted_errors"] == 1
    assert result["selective"]["review"] == 1
