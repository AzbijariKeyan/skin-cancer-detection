import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from models.cnn_model import get_model
from utils.data_utils import get_loaders
from config import VAL_DIR, TEST_DIR, MODEL_SAVE_PATH, NUM_CLASSES
import numpy as np

def evaluate(split='val', threshold=0.5):
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print("Using device:", device)
    
    model = get_model(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.to(device)
    model.eval()

    _, loader = get_loaders(VAL_DIR, TEST_DIR) if split == 'val' else get_loaders(TEST_DIR, TEST_DIR)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            outputs = model(images)
            preds = torch.sigmoid(outputs)
            preds = preds.cpu().numpy()
            labels = labels.cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    bin_preds = (all_preds > threshold).astype(int)

    print(f"\nEvaluation on {split.upper()} set:")
    print(f"Accuracy:  {accuracy_score(all_labels, bin_preds):.4f}")
    print(f"Precision: {precision_score(all_labels, bin_preds):.4f}")
    print(f"Recall:    {recall_score(all_labels, bin_preds):.4f}")
    print(f"F1 Score:  {f1_score(all_labels, bin_preds):.4f}")
    print(f"ROC AUC:   {roc_auc_score(all_labels, all_preds):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(all_labels, bin_preds)}")

if __name__ == '__main__':
    for t in [0.5]:
        print(f"\n--- Threshold: {t} ---")
        evaluate(split='val', threshold=t)

