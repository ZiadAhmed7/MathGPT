import sys
import cv2
from pathlib import Path
from PIL import Image

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.preprocessing.preprocess import preprocess
from src.segmentation.segment import segment, extract_patch
from src.segmentation.order import order_symbols, merge_overlapping_boxes

def save_patches():
    image_path = ROOT / "data" / "samples" / "eqtest3.png"
    if not image_path.exists():
        print(f"File {image_path} does not exist.")
        return

    # Load image
    img = cv2.imread(str(image_path))
    binary = preprocess(img)

    raw_boxes = segment(binary)
    merged_boxes = merge_overlapping_boxes(raw_boxes)
    ordered_boxes = order_symbols(merged_boxes)

    out_dir = ROOT / "data" / "samples" / "debug_patches"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving patches to {out_dir}:")
    for i, box in enumerate(ordered_boxes):
        patch = extract_patch(binary, box)
        filename = out_dir / f"patch_{i+1}_box_{box[0]}_{box[1]}.png"
        Image.fromarray(patch).save(filename)
        print(f"  Saved patch {i+1} at x={box[0]} to {filename.name}")

if __name__ == "__main__":
    save_patches()
