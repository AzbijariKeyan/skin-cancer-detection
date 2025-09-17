import clip
import torch


def load_clip_model(device=None):
    """
    Load the CLIP model and preprocessing transform.

    Args:
        device (str or torch.device, optional): Device to load the model on. Defaults to CUDA if available.

    Returns:
        model: CLIP model (with both image and text encoders).
        preprocess: torchvision transform for preprocessing images.
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device) 
    model.eval()  # freeze parameters
    return model, preprocess


@torch.no_grad()
def extract_clip_features(model, image_batch):
    """
    Encode a batch of preprocessed images into CLIP feature vectors.

    Args:
        model: CLIP model returned from load_clip_model.
        image_batch (torch.Tensor): Batch of images of shape (B, 3, H, W).

    Returns:
        torch.Tensor: Normalized feature vectors of shape (B, feature_dim).
    """
    # Forward through image encoder
    features = model.encode_image(image_batch)
    # L2 normalize features
    features = features / features.norm(dim=-1, keepdim=True)
    return features
