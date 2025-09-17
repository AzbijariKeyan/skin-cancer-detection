# Skin Lesion Classification (CS231n Project)

## Overview
This project applies **deep learning to medical image analysis**, focusing on **binary classification of skin lesions (melanoma vs. benign)** using the **ISIC 2018 dataset**. The work highlights the potential of computer vision in healthcare, while considering ethical challenges such as dataset bias and the need for human oversight.  

## Features
- Implemented in **PyTorch** with modular training/evaluation pipelines.  
- Explored **CNN architectures** including ResNet and EfficientNet.  
- Leveraged **transfer learning** from ImageNet-pretrained models.  
- Applied **data augmentation** (rotations, flips, color jitter, normalization) to improve generalization.  
- Evaluated with **accuracy, precision, recall, F1-score**, and confusion matrices.  

## Results
- Demonstrated performance improvements using transfer learning vs. training from scratch.  
- Highlighted trade-offs between accuracy and recall in a high-stakes domain like melanoma detection.  

## Ethical Notes
- Emphasized that models must complement, not replace, human experts.  
- Addressed the risks of false negatives in medical AI systems.  
