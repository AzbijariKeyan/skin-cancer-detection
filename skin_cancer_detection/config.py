import os

#paths
DATA_DIR = 'data/isic_2018'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODEL_SAVE_PATH = 'model.pth'

#hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
NUM_WORKERS = 4

#model
IMG_SIZE = 224 
NUM_CLASSES = 1 #binary (melanoma vs benign)