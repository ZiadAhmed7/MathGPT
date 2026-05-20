import sys
from pathlib import Path
import random

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.recognition.predict import SymbolPredictor

def test_model():
    print("=" * 60)
    print(" TESTING MATHGPT CNN ON NEW OPERATOR DATASET")
    print("=" * 60)

    try:
        predictor = SymbolPredictor()
    except Exception as e:
        print(f"Failed to load predictor: {e}")
        return

    test_dir = ROOT / "data" / "dataset" / "processed" / "test"
    
    classes_to_test = ["plus", "equals", "minus", "multiply", "divide"]
    
    for cls in classes_to_test:
        cls_dir = test_dir / cls
        if not cls_dir.exists():
            print(f"Directory {cls_dir} does not exist. Skipping.")
            continue
            
        files = list(cls_dir.glob("*.png"))
        if not files:
            print(f"No test images found for class '{cls}'.")
            continue
            
        print(f"\nClass: {cls.upper()}")
        print("-" * 30)
        
        # Select 5 random test images
        samples = random.sample(files, min(len(files), 5))
        
        for filepath in samples:
            label, confidence = predictor.predict(filepath)
            status = "PASS" if label == cls else "FAIL"
            print(f"  File: {filepath.name} | Prediction: {label:<10} | Confidence: {confidence*100:6.2f}% | Status: {status}")

if __name__ == "__main__":
    test_model()
