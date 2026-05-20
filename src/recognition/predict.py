"""
predict.py

Handles dynamic loading of the trained PyTorch SymbolCNN checkpoint and 
runs inference on handwritten math symbol images.
"""

import sys
from pathlib import Path

import torch
import numpy as np
from torchvision import transforms
from PIL import Image, ImageOps

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEVICE, MODELS_DIR
from src.recognition.cnn import SymbolCNN


class SymbolPredictor:
    """
    Loads saved model weights, dynamically adjusts structure based on training classes,
    and formats input samples to run forward propagation inference.
    """

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = MODELS_DIR / "best_symbol_cnn.pth"

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model weights checkpoint not found at: {model_path}. Please train the model first."
            )

        print(f"[Predictor] Loading model checkpoint from {model_path} on {DEVICE}...")
        
        # Load checkpoint dictionary (weights_only=False allows unpickling custom dictionaries safely)
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        self.classes = checkpoint["classes"]

        # Dynamically instantiate CNN with the exact number of classes saved during training
        self.model = SymbolCNN(len(self.classes)).to(DEVICE)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()  # Freeze BatchNorm & Dropout behaviors for clean inference

        # Transforms must match the exact standard normalization used during training
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            # Normalizes pixel intensities from range [0.0, 1.0] -> [-1.0, 1.0] for stable gradients
            transforms.Normalize((0.5,), (0.5,)),
        ])

    def predict_patch(self, patch: np.ndarray):
        """
        Runs neural inference on a single 28x28 grayscale NumPy segment.
        """
        # Convert NumPy image array to standard PIL image
        pil_img = Image.fromarray(patch.astype(np.uint8), mode="L")
        
        # Apply normalization transforms & add a batch dimension: (1, 1, 28, 28)
        tensor = self.transform(pil_img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():  # Disables gradient computations to save memory and processing time
            outputs = self.model(tensor)
            # Softmax projects raw model scores (logits) into a clear probability distribution
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, idx = torch.max(probs, 1)

        label = self.classes[idx.item()]
        return label, confidence.item()

    def predict(self, image_path, visualize=False):
        """
        Infers symbol classification from an image file path (used by standalone CLI).
        """
        image = Image.open(image_path)
        display_img = image.copy()

        # Handle light background paper photos by inverting them to dark background
        gray_temp = image.convert("L")
        if np.mean(np.array(gray_temp)) > 127:
            print("[Predictor] Light background detected - auto-inverting.")
            image = ImageOps.invert(image.convert("L"))
            gray_temp = image

        # Crop to strict symbol boundaries to eliminate empty margin space
        bbox = gray_temp.getbbox()
        if bbox:
            image = image.crop(bbox)
            w, h = image.size
            max_dim = max(w, h)
            
            # Place crop on a perfect square canvas
            square = Image.new("L", (max_dim, max_dim), 0)
            square.paste(image, ((max_dim - w) // 2, (max_dim - h) // 2))
            
            # Add standard 15% margin padding
            pad = max(int(max_dim * 0.15), 2)
            new_dim = max_dim + 2 * pad
            padded = Image.new("L", (new_dim, new_dim), 0)
            padded.paste(square, (pad, pad))
            image = padded

        # Resize to EMNIST-scale 28x28 and predict
        patch = np.array(image.resize((28, 28)))
        label, confidence = self.predict_patch(patch)

        if visualize:
            import matplotlib.pyplot as plt
            plt.imshow(display_img, cmap="gray")
            plt.title(f"Prediction: {label} | Confidence: {confidence*100:.1f}%")
            plt.axis("off")
            plt.show()

        return label, confidence


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict a single symbol from an image.")
    parser.add_argument("image_path", help="Path to the image file")
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    predictor = SymbolPredictor()
    label, conf = predictor.predict(args.image_path, visualize=args.visualize)
    print(f"Prediction : {label}")
    print(f"Confidence : {conf * 100:.2f}%")
