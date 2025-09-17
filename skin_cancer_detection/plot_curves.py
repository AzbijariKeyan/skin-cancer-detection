import matplotlib.pyplot as plt
import pickle

def load_metrics(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)

clip = load_metrics("trainers/clip_training_metrics.pkl")
dino = load_metrics("trainers/dino_training_metrics.pkl")

epochs_clip = range(1, len(clip["train_losses"]) + 1)
epochs_dino = range(1, len(dino["train_losses"]) + 1)

# --- Loss ---
plt.figure()
plt.plot(epochs_clip, clip["train_losses"], label="CLIP Train Loss")
plt.plot(epochs_dino, dino["train_losses"], label="DINO Train Loss")
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("loss_comparison.png")

# --- Accuracy ---
plt.figure()
plt.plot(epochs_clip, clip["val_accuracies"], label="CLIP Val Accuracy")
plt.plot(epochs_dino, dino["val_accuracies"], label="DINO Val Accuracy")
plt.title("Validation Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_comparison.png")

plt.show()
