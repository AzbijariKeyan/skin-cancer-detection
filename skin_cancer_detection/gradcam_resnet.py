import os
import random
import torch
import numpy as np
import cv2
from PIL import Image

from torchvision import transforms
from models.cnn_model import get_model  
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

TEST_DIR = "data/isic_2018/test/melanoma"
MODEL_PATH = "model.pth"  
OUTPUT_PATH = "resnet18_gradcam_2.png"
RAW_CAM_PATH = "resnet18_raw_cam_2.png"

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

fname = random.choice(os.listdir(TEST_DIR))
image_path = os.path.join(TEST_DIR, fname)
print(f"Selected image: {image_path}")

image = Image.open(image_path).convert("RGB")
orig_image_np = np.array(image)

# Match training preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])
input_tensor = preprocess(image).unsqueeze(0).to(device)

model = get_model()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

target_layer = model.layer4[-1]
cam = GradCAM(model=model, target_layers=[target_layer])

logits = model(input_tensor)
pred_class = logits.argmax(dim=1).item()
print("Logits:", logits)
print("Predicted class:", pred_class)

grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_class)])[0]

import matplotlib.pyplot as plt
plt.imsave(RAW_CAM_PATH, grayscale_cam, cmap='jet')
print(f"Saved raw CAM to {RAW_CAM_PATH}")

resized_image = cv2.resize(orig_image_np, (224, 224))
rgb_image = np.float32(resized_image) / 255.0
overlay = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

Image.fromarray(overlay).save(OUTPUT_PATH)
print(f"Saved Grad-CAM overlay to {OUTPUT_PATH}")
