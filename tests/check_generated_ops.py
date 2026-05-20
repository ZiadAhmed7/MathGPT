import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

def check_images():
    train_dir = ROOT / "data" / "dataset" / "processed" / "train"
    
    for cls in ["multiply", "equals"]:
        cls_dir = train_dir / cls
        if not cls_dir.exists():
            print(f"Directory {cls_dir} does not exist.")
            continue
            
        files = list(cls_dir.glob("*.png"))
        print(f"\nChecking class: {cls} (Found {len(files)} files)")
        
        blank_count = 0
        non_blank = []
        
        for f in files[:1000]:  # check first 1000
            img = np.array(Image.open(f))
            if np.max(img) <= 20:  # essentially blank (max pixel value <= 20)
                blank_count += 1
            else:
                non_blank.append(img)
                
        print(f"  Blank files: {blank_count} / {min(len(files), 1000)}")
        if non_blank:
            print(f"  Average pixel value of non-blank: {np.mean(non_blank):.2f}")

if __name__ == "__main__":
    check_images()
