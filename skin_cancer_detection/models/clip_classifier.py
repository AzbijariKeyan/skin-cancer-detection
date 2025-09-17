import torch
import torch.nn as nn

class ClipClassifier(nn.Module):
    """
    A simple MLP head for CLIP image features.
    """
    def __init__(self, input_dim=1024, hidden_dim=256, num_classes=2):
        super(ClipClassifier, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        return self.fc(x)
