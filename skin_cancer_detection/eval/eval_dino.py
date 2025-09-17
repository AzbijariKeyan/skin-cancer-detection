import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from utils.dino_utils import load_dino_model, extract_dino_features
from models.clip_classifier import ClipClassifier


def evaluate(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # Load DINO model and transform
    dino_model, transform = load_dino_model(device)

    # Load test set
    test_dataset = ImageFolder(root=args.test_dir, transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )

    # Load trained classifier
    classifier = ClipClassifier(
        input_dim=768,  # DINO ViT-B/16 CLS token dim
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes
    ).to(device)
    classifier.load_state_dict(torch.load(args.checkpoint, map_location=device))
    classifier.eval()

    # Evaluation loop
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            features = extract_dino_features(dino_model, images)
            logits = classifier(features)
            probs = torch.softmax(logits, dim=1)[:, 1] if args.num_classes == 2 else None
            preds = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            if probs is not None:
                all_probs.extend(probs.cpu().tolist())

    # Metrics
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=args.class_names))

    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    if all_probs:
        auc = roc_auc_score(all_labels, all_probs)
        print(f"ROC AUC Score: {auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DINO-based classifier")
    parser.add_argument("--test_dir", type=str, default="../data/isic_2018/test")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--class_names", nargs='+', default=['benign', 'malignant'])
    parser.add_argument("--checkpoint", type=str, default="../models/dino_classifier_final.pth")
    args = parser.parse_args()
    evaluate(args)
