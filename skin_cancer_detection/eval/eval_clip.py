import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.clip_utils import load_clip_model, extract_clip_features
from models.clip_classifier import ClipClassifier
from torchvision.datasets import ImageFolder


def evaluate(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    # Load CLIP and preprocess
    clip_model, preprocess = load_clip_model(device)

    # Load test dataset
    test_dataset = ImageFolder(
        root=args.test_dir, 
        transform=preprocess
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Initialize and load classifier
    classifier = ClipClassifier(
        input_dim=clip_model.visual.output_dim,
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes
    ).to(device)
    classifier.load_state_dict(torch.load(args.checkpoint, map_location=device))
    classifier.eval()

    if device == "mps":
        clip_model.float()
        classifier = classifier.float()

    # Collect predictions and labels
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            features = extract_clip_features(clip_model, images).float()  # force float32 for mac
            logits = classifier(features)
            probs = torch.softmax(logits, dim=1)[:, 1] if args.num_classes == 2 else None
            preds = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            if probs is not None:
                all_probs.extend(probs.cpu().tolist())

    # Compute metrics
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=args.class_names))

    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    if all_probs:
        auc = roc_auc_score(all_labels, all_probs)
        print(f"ROC AUC Score: {auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CLIP-based classifier on ISIC 2018 test set")
    parser.add_argument("--test_dir", type=str, default="../data/isic_2018/test")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--class_names", nargs='+', default=['benign','malignant'], help="Names of the target classes, in order of label encoding.")
    parser.add_argument("--checkpoint", type=str, default="../models/clip_classifier_final.pth")
    args = parser.parse_args()
    evaluate(args)
