import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

IMG_SRC = '/Users/keyanazbijari/Desktop/CS231N/skin_cancer_detection/raw_data/ISIC2018_Task3_Training_Input'
LABELS_CSV = '/Users/keyanazbijari/Desktop/CS231N/skin_cancer_detection/raw_data/ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv'
DEST_DIR = 'data/isic_2018'

df = pd.read_csv(LABELS_CSV)
df = df[df['MEL'].notna()]

df['label'] = df['MEL'].apply(lambda x: 'melanoma' if x == 1 else 'benign')

train_val, test = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=42)
train, val = train_test_split(train_val, test_size=0.15, stratify=train_val['label'], random_state=42)

def copy_images(df_split, split_name):
    for _, row in df_split.iterrows():
        src = os.path.join(IMG_SRC, row['image'] + '.jpg')
        label = row['label']
        dst_dir = os.path.join(DEST_DIR, split_name, label)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, row['image'] + '.jpg')
        shutil.copy(src, dst)

copy_images(train, 'train')
copy_images(val, 'val')
copy_images(test, 'test')

print("Dataset successfully organized.")
