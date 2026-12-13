import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from ai_engine.models.visual import make_cnn, make_resnet, normalize, training_mode
from research.training.dl_baselines import load_pixels, run_epoch, select_device, weights_for


def test_cnn_shape():
    model = make_cnn().eval()
    with torch.inference_mode():
        out = model(normalize(torch.zeros((2, 1, 256, 192), dtype=torch.uint8), "cnn"))
    assert out.shape == (2, 10) and torch.isfinite(out).all()


def test_resnet_no_download_and_frozen_layers():
    model = make_resnet(pretrained=False)
    training_mode(model, "resnet18")
    assert not model.layer1.training and model.layer4.training
    assert not any(p.requires_grad for p in model.layer1.parameters())
    assert all(p.requires_grad for p in model.fc.parameters())
    model.eval()
    with torch.inference_mode():
        out = model(normalize(torch.zeros((2, 1, 256, 192), dtype=torch.uint8), "resnet18"))
    assert out.shape == (2, 10) and torch.isfinite(out).all()


def test_test_rows_rejected(tmp_path):
    with pytest.raises(ValueError, match="Test image access"):
        load_pixels(tmp_path, [{"split": "test"}])


def test_class_weights():
    targets = torch.arange(10).repeat_interleave(2)
    assert torch.allclose(weights_for(targets), torch.ones(10))
    with pytest.raises(ValueError, match="Missing"):
        weights_for(torch.tensor([0, 1]))


def test_cpu_training_step():
    model = make_cnn()
    x = torch.zeros((2, 1, 256, 192), dtype=torch.uint8)
    y = torch.tensor([0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.ones(10))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss, metrics = run_epoch(model, loader, "cnn", select_device("cpu"), loss_fn, opt)
    assert loss > 0 and 0 <= metrics["macro_f1"] <= 1
