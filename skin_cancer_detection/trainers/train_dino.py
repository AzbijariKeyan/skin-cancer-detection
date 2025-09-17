import os
import argparse
from tqdm import tqdm
import pickle
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from utils.dino_utils import load_dino_model, extract_dino_features
from models.clip_classifier import ClipClassifier  # Reuse same MLP head


def train(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # Load DINO ViT model and transform
    dino_model, transform = load_dino_model(device)

    # Freeze everything by default
    for name, param in dino_model.named_parameters():
        param.requires_grad = False

    # Unfreeze the last transformer encoder block
    for name, param in dino_model.encoder.layers[-1].named_parameters():
        param.requires_grad = True

    # Also unfreeze LayerNorm at the output
    for name, param in dino_model.encoder.ln.named_parameters():
        param.requires_grad = True

    dino_model.train() 


    # Load datasets
    train_dataset = ImageFolder(root=args.train_dir, transform=transform)
    val_dataset = ImageFolder(root=args.val_dir, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )

    # Define classifier head
    classifier = ClipClassifier(
        input_dim=768,  # DINO ViT-B/16 has 768-dim CLS token
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes
    ).to(device)

    # Use reweighted loss to boost malignant class recall
    class_weights = torch.tensor([1.0, 8.0], dtype=torch.float32).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer (classifier only)
    #optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
    optimizer = torch.optim.Adam(
        list(classifier.parameters()) + [p for p in dino_model.parameters() if p.requires_grad],
        lr=args.lr
    )

    train_losses = []
    val_accuracies = []

    # Training loop
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        total_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images, labels = images.to(device), labels.to(device)
            features = extract_dino_features(dino_model, images)
            outputs = classifier(features)

            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)

        epoch_loss = total_loss / len(train_loader.dataset)
        print(f"Epoch {epoch} Training Loss: {epoch_loss:.4f}")

        # Validation
        classifier.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                features = extract_dino_features(dino_model, images)
                preds = classifier(features).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        train_losses.append(epoch_loss)
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch} Validation Accuracy: {val_acc:.4f}\n")

    with open("dino_training_metrics.pkl", "wb") as f:
        pickle.dump({"train_losses": train_losses, "val_accuracies": val_accuracies}, f)

    # Save model
    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    torch.save(classifier.state_dict(), args.checkpoint)
    print(f"Saved DINO classifier to {args.checkpoint}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DINO-based classifier on ISIC 2018")
    parser.add_argument("--train_dir", type=str, default="../data/isic_2018/train")
    parser.add_argument("--val_dir", type=str, default="../data/isic_2018/val")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--checkpoint", type=str, default="../models/dino_classifier_final.pth")
    args = parser.parse_args()
    train(args)
