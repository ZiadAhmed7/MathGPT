import sys
import cv2
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.preprocessing.preprocess import preprocess
from src.segmentation.segment import segment, extract_patch
from src.segmentation.order import order_symbols, merge_overlapping_boxes
from src.recognition.predict import SymbolPredictor

def debug_pipeline():
    print("=" * 60)
    print(" PIPELINE DEBUGGER FOR eqtest3.png")
    print("=" * 60)

    image_path = ROOT / "data" / "samples" / "eqtest3.png"
    if not image_path.exists():
        print(f"File {image_path} does not exist.")
        return

    # Load image
    img = cv2.imread(str(image_path))
    print(f"Image shape: {img.shape}")

    # Preprocessing
    binary = preprocess(img)
    print(f"Binary image shape: {binary.shape}")

    # Raw segmentation
    raw_boxes = segment(binary)
    print(f"\nRaw Segmented Boxes (Total: {len(raw_boxes)}):")
    for i, box in enumerate(raw_boxes):
        print(f"  Box {i+1}: x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]} (area={box[2]*box[3]})")

    # Overlapping merge
    merged_boxes = merge_overlapping_boxes(raw_boxes)
    print(f"\nAfter Merging overlapping boxes (Total: {len(merged_boxes)}):")
    for i, box in enumerate(merged_boxes):
        print(f"  Box {i+1}: x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]} (area={box[2]*box[3]})")

    # Ordering
    ordered_boxes = order_symbols(merged_boxes)
    print(f"\nAfter Sorting left-to-right (Total: {len(ordered_boxes)}):")
    for i, box in enumerate(ordered_boxes):
        print(f"  Box {i+1}: x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]} (area={box[2]*box[3]})")

    # Predictor
    try:
        predictor = SymbolPredictor()
    except Exception as e:
        print(f"Failed to load predictor: {e}")
        return

    print("\nRunning Classifications:")
    print("-" * 60)
    for i, box in enumerate(ordered_boxes):
        patch = extract_patch(binary, box)
        label, confidence = predictor.predict_patch(patch)
        print(f"Symbol #{i+1} at x={box[0]}: Predicted label='{label}' with confidence={confidence*100:.2f}%")

if __name__ == "__main__":
    debug_pipeline()
