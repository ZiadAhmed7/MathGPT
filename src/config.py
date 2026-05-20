import os
from pathlib import Path
import torch

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "dataset" / "processed"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
MODELS_DIR = PROJECT_ROOT / "training" / "saved_models"

# Ensure models directory exists
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters
IMG_SIZE = 28        # EMNIST and generated images are 28x28
BATCH_SIZE = 64
LEARNING_RATE = 0.0005   # Slightly lower LR suits the deeper model better
EPOCHS = 30              # More epochs — early stopping will cut it short if needed
PATIENCE = 7             # Give the model more room before stopping
SEED = 42

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
