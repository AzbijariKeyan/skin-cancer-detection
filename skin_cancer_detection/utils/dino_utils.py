import torch
from torchvision import models, transforms


def load_dino_model(device=None):
    """
    Loads a pretrained DINO ViT model and its associated transform.

    Returns:
        model (torch.nn.Module): Feature extractor
        transform (torchvision.transforms.Compose): Preprocessing pipeline
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Load pretrained DINO ViT
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    model.eval()

    # Extract features from [CLS] token
    def forward_features(x):
        x = model._process_input(x)
        n = x.shape[0]
        cls_token = model.class_token.expand(n, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + model.encoder.pos_embedding
        x = model.encoder.dropout(x)
        x = model.encoder(x)
        x = model.encoder.ln(x)
        return x[:, 0]  # Return CLS token features

    model.forward_features = forward_features

    # Use the ViT transform pipeline
    transform = models.ViT_B_16_Weights.IMAGENET1K_V1.transforms()

    return model, transform


@torch.no_grad()
def extract_dino_features(model, image_batch):
    features = model.forward_features(image_batch)
    features = features / features.norm(dim=-1, keepdim=True)  # normalize
    return features.float()
