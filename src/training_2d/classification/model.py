import torch
import torch.nn as nn
import torchvision.models as models


def get_model(num_classes=4, pretrained=True):
    """
    Returns an EfficientNet-B0 PyTorch model with a modified classification head.
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


if __name__ == "__main__":
    model = get_model(num_classes=4)
    x = torch.randn(2, 3, 224, 224)
    print("efficientnet_b0 output shape:", model(x).shape)
