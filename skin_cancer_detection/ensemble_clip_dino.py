import os
import argparse
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from utils.clip_utils import load_clip_model, extract_clip_features
from utils.dino_utils import load_dino_model, extract_dino_features
from models.clip_classifier import ClipClassifier


def evaluate_ensemble(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # Load models and transforms
    clip_model, clip_transform = load_clip_model(device)
    dino_model, dino_transform = load_dino_model(device)

    # Load classifiers
    clip_classifier = ClipClassifier(input_dim=512, hidden_dim=args.hidden_dim, num_classes=args.num_classes).to(device)
    dino_classifier = ClipClassifier(input_dim=768, hidden_dim=args.hidden_dim, num_classes=args.num_classes).to(device)
    clip_classifier.load_state_dict(torch.load(args.clip_ckpt, map_location=device))
    dino_classifier.load_state_dict(torch.load(args.dino_ckpt, map_location=device))
    clip_classifier.eval()
    dino_classifier.eval()

    # Load test set
    test_dataset = ImageFolder(root=args.test_dir, transform=clip_transform)  
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)

    all_labels, all_probs = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # Get features
            clip_features = extract_clip_features(clip_model, images).float()
            dino_images = torch.stack([dino_transform(image.cpu()) for image in images.cpu()]).to(device)
            dino_features = extract_dino_features(dino_model, dino_images).float()

            # Get softmax outputs from both
            clip_probs = torch.softmax(clip_classifier(clip_features), dim=1)
            dino_probs = torch.softmax(dino_classifier(dino_features), dim=1)

            ensemble_probs = 0.7 * clip_probs + 0.3 * dino_probs

            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(ensemble_probs[:, 1].cpu().tolist())  # prob for malignant

    # Try multiple thresholds
    threshold = 0.4
    preds = [1 if p >= threshold else 0 for p in all_probs]
    print("Classification Report:")
    print(classification_report(all_labels, preds, target_names=args.class_names))
    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, preds))
    auc = roc_auc_score(all_labels, all_probs)
    print(f"ROC AUC Score: {auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ensemble of CLIP and DINO classifiers")
    parser.add_argument("--test_dir", type=str, default="data/isic_2018/test")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--class_names", nargs='+', default=['benign', 'malignant'])
    parser.add_argument("--clip_ckpt", type=str, default="models/clip_classifier_final.pth")
    parser.add_argument("--dino_ckpt", type=str, default="models/dino_classifier_final.pth")
    args = parser.parse_args()
    evaluate_ensemble(args)
