import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from collections import Counter

with open("figures/preds_dino_final.pkl", "rb") as f:
    data = pickle.load(f)

y_true = data['labels']
y_pred = data['preds']
y_scores = data['probs']
class_names = ['Benign', 'Malignant']

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('figures/confusion_matrix.png')
    plt.show()

def plot_roc_curve(y_true, y_scores):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='AUC = %0.2f' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('figures/roc_curve.png')
    plt.show()

def plot_class_distribution(y_true):
    counts = Counter(y_true)
    sizes = [counts.get(0, 0), counts.get(1, 0)]
    plt.figure()
    plt.pie(sizes, labels=class_names, autopct='%1.1f%%',
            colors=['#66b3ff', '#ff9999'], startangle=90)
    plt.axis('equal')
    plt.title('Class Distribution')
    plt.savefig('figures/class_distribution_dino.png')
    plt.show()

if __name__ == "__main__":
    plot_confusion_matrix(y_true, y_pred)
    plot_roc_curve(y_true, y_scores)
    plot_class_distribution(y_true)
