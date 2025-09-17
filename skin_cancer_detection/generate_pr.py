import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

def load_preds(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
        y_true = data["labels"]
        y_pred = data["probs"]
        return y_true, y_pred

def plot_pr_curve(y_true_clip, y_pred_clip, y_true_dino, y_pred_dino):
    # Compute precision-recall
    p_clip, r_clip, _ = precision_recall_curve(y_true_clip, y_pred_clip)
    p_dino, r_dino, _ = precision_recall_curve(y_true_dino, y_pred_dino)

    ap_clip = average_precision_score(y_true_clip, y_pred_clip)
    ap_dino = average_precision_score(y_true_dino, y_pred_dino)

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(r_clip, p_clip, label=f"CLIP (AP = {ap_clip:.3f})")
    plt.plot(r_dino, p_dino, label=f"DINO (AP = {ap_dino:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Validation Set)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("precision_recall_curves.png")
    plt.show()

if __name__ == "__main__":
    clip_path = "figures/preds_clip_final.pkl"
    dino_path = "figures/preds_dino_final.pkl"

    y_true_clip, y_pred_clip = load_preds(clip_path)
    y_true_dino, y_pred_dino = load_preds(dino_path)

    plot_pr_curve(y_true_clip, y_pred_clip, y_true_dino, y_pred_dino)
