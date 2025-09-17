import matplotlib.pyplot as plt 
import torch
import torchvision
import numpy as np
from utils.data_utils import get_loaders
from config import TRAIN_DIR, VAL_DIR

def imshow(img, title=None):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    if title:
        plt.title(title)
    plt.axis('off')
    plt.show()

def test_loader():
    train_loader, _ = get_loaders(TRAIN_DIR, VAL_DIR)
    class_names = train_loader.dataset.classes

    dataiter = iter(train_loader)
    images, labels = next(dataiter)

    label_names = [class_names[label] for label in labels]
    print(f'Label names: {label_names}')
    imshow(torchvision.utils.make_grid(images[:8]), title=f'Labels: {label_names[:8]}')

if __name__ == '__main__':
    test_loader()