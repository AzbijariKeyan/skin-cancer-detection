import torch
import torch.nn as nn
import torch.optim as optim
from models.cnn_model import get_model
from utils.data_utils import get_loaders, get_transforms
from collections import Counter
from torchvision import datasets
from config import TRAIN_DIR, VAL_DIR, NUM_EPOCHS, LEARNING_RATE, MODEL_SAVE_PATH, NUM_CLASSES

def train():
    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print("Using device:", device)

    model = get_model(num_classes=NUM_CLASSES)
    model = model.to(device)

    #pos_weight = compute_pos_weight().to(device) #recall
    criterion = nn.BCEWithLogitsLoss() #pos_weight=pos_weight
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_loader, val_loader = get_loaders(TRAIN_DIR, VAL_DIR)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
        
        epoch_loss = running_loss / len(train_loader.dataset)
        print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {epoch_loss:.4f}')

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print('Model saved to ', MODEL_SAVE_PATH)

#for recall
def compute_pos_weight():
    dataset = datasets.ImageFolder(TRAIN_DIR, transform=get_transforms(train=False))
    counts = Counter([label for _, label in dataset])
    benign = counts[0]
    melanoma = counts[1]
    pos_weight = benign / melanoma
    return torch.tensor([pos_weight], dtype=torch.float32)

if __name__ == '__main__':
    train()
