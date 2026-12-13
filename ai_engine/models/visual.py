"""Visual document classification architectures and shared input normalization."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

CNN_VERSION = "cnn-layout-v1"
RESNET_VERSION = "resnet18-imagenet1k-v1-layer4"


def make_cnn(num_classes=10):
    layers = []
    previous = 1
    for channels in (32, 64, 128, 192):
        layers.extend([nn.Conv2d(previous, channels, 3, padding=1, bias=False),
                       nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)])
        previous = channels
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 3)), nn.Flatten(),
                         nn.Linear(192 * 4 * 3, 256), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(256, num_classes))


def make_resnet(num_classes=10, pretrained=False):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad_(False)
    for param in model.layer4.parameters():
        param.requires_grad_(True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def training_mode(model, family):
    if family == "resnet18":
        # Keep frozen batch-normalization running statistics unchanged.
        model.eval()
        model.layer4.train()
        model.fc.train()
    else:
        model.train()


def normalize(pixels, family):
    """Input: N x 1 x 256 x 192 uint8; preserve entire page (no center crop)."""
    x = pixels.float().div(255.0)
    if family == "cnn":
        return (x - 0.5) / 0.5
    if family == "resnet18":
        x = x.expand(-1, 3, -1, -1)
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (x - mean) / std
    raise ValueError("Unknown model family")
