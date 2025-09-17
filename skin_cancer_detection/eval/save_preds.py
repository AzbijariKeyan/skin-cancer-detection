import torch
import pickle
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import os

MODEL_PATH = "../models/dino_classifier_fintune.pth"  
DATA_DIR = "../data/isic_2018/val"              
OUTPUT_PATH = "../figures/preds_dino.pkl"  

from models.cnn_model import get_model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = get_model()
model.load_state_dict(torch.load(MODEL_PATH))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

y_true, y_pred, y_scores = [], [], []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.sigmoid(outputs).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)

        y_scores.extend(probs)
        y_pred.extend(preds)
        y_true.extend(labels.numpy())

os.makedirs("figures", exist_ok=True)

with open(OUTPUT_PATH, "wb") as f:
    pickle.dump({
        "y_true": y_true,
        "y_pred": y_pred,
        "y_scores": y_scores
    }, f)

print(f"Saved predictions to {OUTPUT_PATH}")
