import torch.nn as nn
from utils.dino_utils import load_dino_model, extract_dino_features
from models.clip_classifier import ClipClassifier

class DINOWithClassifier(nn.Module):
    def __init__(self, device, hidden_dim=256, num_classes=2):
        super().__init__()
        self.dino_model, _ = load_dino_model(device)  # only return model, not transform
        self.classifier = ClipClassifier(input_dim=768, hidden_dim=hidden_dim, num_classes=num_classes)

        # Freeze all DINO layers
        for param in self.dino_model.parameters():
            param.requires_grad = False

        self.device = device

    def forward(self, x):
        features = extract_dino_features(self.dino_model, x)  # returns CLS token
        return self.classifier(features)
