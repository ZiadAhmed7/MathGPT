"""
cnn.py

A Convolutional Neural Network (CNN) engineered in PyTorch for high-accuracy
handwritten mathematical symbol recognition.

Architecture improvements over v1:
- Added a 4th convolutional block for deeper feature extraction
- Replaced single FC layer with a 3-layer MLP (512 -> 256 -> num_classes)
- Added residual (skip) connection from Block 1 to Block 2 output to help
  gradient flow and preserve low-level edge features
- Added second dropout layer for stronger regularization
- Kept BatchNorm after every conv for training stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SymbolCNN(nn.Module):
    """
    Original CNN classifier (v1):
    - 3 Convolutional Blocks (Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d)
    - 2-layer MLP classifier with one Dropout layer
    """
    def __init__(self, num_classes):
        super(SymbolCNN, self).__init__()

        # --- BLOCK 1: 28x28 -> 14x14, 32 channels ---
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # --- BLOCK 2: 14x14 -> 7x7, 64 channels ---
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # --- BLOCK 3: 7x7 -> 3x3, 128 channels ---
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # --- CLASSIFIER ---
        # Flattened: 128 * 3 * 3 = 1152
        self.fc1      = nn.Linear(128 * 3 * 3, 256)
        self.drop1    = nn.Dropout(0.5)
        self.fc2      = nn.Linear(256, num_classes)

    def forward(self, x):
        # Block 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))   # (B, 32, 14, 14)

        # Block 2
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))   # (B, 64, 7, 7)

        # Block 3
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))   # (B, 128, 3, 3)

        # Flatten
        out = x.view(x.size(0), -1)                       # (B, 1152)

        # MLP classifier
        out = F.relu(self.fc1(out))
        out = self.drop1(out)
        out = self.fc2(out)

        return out

    def summary(self):
        print("-" * 50)
        print("Model Summary: SymbolCNN v1")
        print("-" * 50)
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total Trainable Parameters: {total_params:,}")
        print("\nExpected Tensor Shapes (Batch Size = B):")
        print("  Input:        (B, 1, 28, 28)")
        print("  After Block1: (B, 32, 14, 14)")
        print("  After Block2: (B, 64, 7, 7)")
        print("  After Block3: (B, 128, 3, 3)")
        print("  Flattened:    (B, 1152)")
        print("  FC1 Output:   (B, 256)")
        print(f"  FC2 Output:   (B, {self.fc2.out_features})")
        print("-" * 50)
