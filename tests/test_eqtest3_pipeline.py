import sys
import cv2
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.pipeline.run_pipeline import run_pipeline

def test_pipeline_on_eqtest3():
    print("=" * 60)
    print(" PIPELINE RUN ON eqtest3.png")
    print("=" * 60)

    image_path = ROOT / "data" / "samples" / "eqtest3.png"
    if not image_path.exists():
        print(f"File {image_path} does not exist.")
        return

    # Load image
    img = cv2.imread(str(image_path))
    print(f"Image shape: {img.shape}")

    # Run pipeline
    result = run_pipeline(img)
    
    print("\nPipeline Result:")
    status = result.get('status', 'error')
    print(f"  Status: {status}")
    if status == 'error':
        print(f"  Error: {result.get('error', 'Unknown error')}")
        return
        
    print(f"  Expression: {result.get('recognized_expression', '')}")
    print(f"  Solution: {result.get('solution', '')}")
    print(f"  Explanation: {result.get('explanation', '')[:200]}...")
        
    print("\nDetected Symbols:")
    for sym in result.get('symbols', []):
        box = sym['box']
        print(f"    {sym['symbol']:<10} | box: x={box[0]}, y={box[1]}, w={box[2]}, h={box[3]}")

if __name__ == "__main__":
    test_pipeline_on_eqtest3()
