import os
import sys
import torch
import pickle
from torchvision import datasets
from torch.utils.data import DataLoader
from torch.nn.functional import softmax

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.dino_model import DINOWithClassifier
from utils.dino_utils import load_dino_model  

MODEL_PATH = "../models/dino_classifier_final.pth"           
OUTPUT_PATH = "../figures/preds_dino_final.pkl"              
DATA_DIR = "../data/isic_2018/val"                     

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

model = DINOWithClassifier(device=device)
model.classifier.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

_, transform = load_dino_model(device)  # just to get the correct transform

val_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

all_preds = []
all_labels = []
all_scores = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        probs = softmax(outputs, dim=1)

        preds = torch.argmax(probs, dim=1)
        score_class_1 = probs[:, 1]  

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_scores.extend(score_class_1.cpu().numpy())

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, 'wb') as f:
    pickle.dump({
        'preds': all_preds,
        'labels': all_labels,
        'probs': all_scores
    }, f)

print(f"Saved predictions to {OUTPUT_PATH}")
