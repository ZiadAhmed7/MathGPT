import sys
from pathlib import Path
# Add src directory to path to allow imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.config import DEVICE, MODELS_DIR
from training.dataset_loader import get_dataloaders
from src.recognition.cnn import SymbolCNN

def evaluate_model():
    print(f"Evaluating using device: {DEVICE}")
    
    # Get DataLoaders and Classes
    _, _, test_loader, train_dataset = get_dataloaders()
    classes = train_dataset.classes
    num_classes = len(classes)
    
    # Load Model
    model_path = MODELS_DIR / "best_symbol_cnn.pth"
    if not model_path.exists():
        print(f"Error: No saved model found at {model_path}. Please train first.")
        return
        
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    
    model = SymbolCNN(num_classes).to(DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully.")
    
    all_preds = []
    all_labels = []
    
    # Inference
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    # Calculate Metrics
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=classes))
    
    print("Generating Confusion Matrix Plot...")
    cm = confusion_matrix(all_labels, all_preds)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    cax = ax.matshow(cm, cmap='Blues')
    fig.colorbar(cax)
    
    # Set labels
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=90)
    ax.set_yticklabels(classes)
    
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Math Symbol Recognition', pad=20)
    
    # Add text annotations
    for i in range(len(classes)):
        for j in range(len(classes)):
            text = ax.text(j, i, cm[i, j], ha="center", va="center", 
                           color="white" if cm[i, j] > cm.max()/2 else "black")
            
    plt.tight_layout()
    
    # Save confusion matrix plot
    plot_path = MODELS_DIR / "confusion_matrix.png"
    plt.savefig(plot_path)
    print(f"Confusion matrix saved to {plot_path}")

if __name__ == "__main__":
    evaluate_model()
