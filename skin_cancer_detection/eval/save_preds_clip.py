import os
import sys
import torch
import pickle
from torchvision import datasets
from torch.utils.data import DataLoader
from torch.nn.functional import softmax
import clip
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.clip_classifier import ClipClassifier

MODEL_PATH = "../models/clip_classifier_final.pth"
OUTPUT_PATH = "../figures/preds_clip_final.pkl"
DATA_DIR = "../data/isic_2018/val"

device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")

base_model, clip_preprocess = clip.load("ViT-B/32", device=device)
for p in base_model.parameters():
    p.requires_grad = False

model = ClipClassifier(input_dim=base_model.visual.output_dim,
                       hidden_dim=256, num_classes=2).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

class CLIPWithClassifier(torch.nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def forward(self, x):
        with torch.no_grad():
            feats = self.base.encode_image(x).float()
        return self.head(feats)

clip_model = CLIPWithClassifier(base_model, model).to(device)
clip_model.eval()

val_dataset = datasets.ImageFolder(DATA_DIR, transform=clip_preprocess)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

all_preds = []
all_labels = []
all_scores = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = clip_model(images)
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
