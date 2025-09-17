import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd

def load_preds(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    return data["labels"], data["preds"], data["probs"]

def compute_metrics(y_true, y_pred, y_scores):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "AUC": roc_auc_score(y_true, y_scores)
    }

# Load and compute
dino_y, dino_pred, dino_prob = load_preds("figures/preds_dino_final.pkl")
clip_y, clip_pred, clip_prob = load_preds("figures/preds_clip_final.pkl")

dino_metrics = compute_metrics(dino_y, dino_pred, dino_prob)
clip_metrics = compute_metrics(clip_y, clip_pred, clip_prob)

# Create table
df = pd.DataFrame([dino_metrics, clip_metrics], index=["DINO", "CLIP"])
print(df.round(4))
df.to_csv("figures/metric_comparison_new.csv")
