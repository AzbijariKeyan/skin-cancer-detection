import clip
import torch.nn as nn
import torch

class CLIPClassifier(nn.Module):
    def __init__(self, base_model, output_dim):
        super().__init__()
        self.base_model = base_model
        self.proj = nn.Linear(base_model.visual.output_dim, output_dim)

    def forward(self, x):
        with torch.no_grad():
            features = self.base_model.encode_image(x)
        return self.proj(features)

def get_model():
    model, _ = clip.load("ViT-B/32", device="cpu") 
    return CLIPClassifier(model, 2)
