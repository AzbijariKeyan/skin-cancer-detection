import os
import sys
import argparse
from tqdm import tqdm
import pickle
import torch
from torch.utils.data import DataLoader
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.clip_utils import load_clip_model, extract_clip_features
from models.clip_classifier import ClipClassifier
from torchvision.datasets import ImageFolder


def train(args):
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # Load CLIP model and preprocess transform
    clip_model, preprocess = load_clip_model(device)

    # Freeze everything first
    for name, param in clip_model.named_parameters():
        param.requires_grad = False

    # Unfreeze last transformer block of ViT and LayerNorms
    for name, param in clip_model.visual.transformer.resblocks[-1].named_parameters():
        param.requires_grad = True

    for name, param in clip_model.visual.ln_post.named_parameters():
        param.requires_grad = True

    clip_model.train()

    # Prepare datasets and loaders
    train_dataset = ImageFolder(
        root=args.train_dir, 
        transform=preprocess
    )
    val_dataset = ImageFolder(
        root=args.val_dir, 
        transform=preprocess
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Initialize classifier head
    classifier = ClipClassifier(
        input_dim=clip_model.visual.output_dim,
        hidden_dim=args.hidden_dim,
        num_classes=args.num_classes
    ).to(device)

    if device == "mps":
        clip_model.float()  # Ensure CLIP runs in float32
        classifier = classifier.float()  # Ensure classifier is float32 too


    #criterion = torch.nn.CrossEntropyLoss()
    # Class counts: benign = 1336, malignant = 167
    # Inverse frequency weighting (to help minority class)
    class_weights = torch.tensor([1.0, 8.0], dtype=torch.float32).to(device) #replace 5.0 with 1336 / 167
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    #optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
    optimizer = torch.optim.Adam(
        list(classifier.parameters()) + [p for p in clip_model.parameters() if p.requires_grad],
        lr=args.lr
    )

    train_losses = []
    val_accuracies = []

    # Training loop
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images, labels = images.to(device), labels.to(device)

            # Extract CLIP features
            features = extract_clip_features(clip_model, images).float()  # force float32 for mac

            # Forward and backward pass
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        print(f"Epoch {epoch} Training Loss: {epoch_loss:.4f}")

        # Validation
        classifier.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                features = extract_clip_features(clip_model, images)
                preds = classifier(features).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total
        train_losses.append(epoch_loss)
        val_accuracies.append(val_acc)

        print(f"Epoch {epoch} Validation Accuracy: {val_acc:.4f}\n")

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    torch.save(classifier.state_dict(), args.checkpoint)
    print(f"Saved classifier checkpoint to {args.checkpoint}")
    with open("clip_training_metrics.pkl", "wb") as f:
        pickle.dump({"train_losses": train_losses, "val_accuracies": val_accuracies}, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a CLIP-based classifier on ISIC 2018")
    parser.add_argument("--train_dir", type=str, default="../data/isic_2018/train")
    parser.add_argument("--val_dir", type=str, default="../data/isic_2018/val")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--checkpoint", type=str, default="../models/clip_classifier_final.pth")
    args = parser.parse_args()
    train(args)
