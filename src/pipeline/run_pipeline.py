"""
run_pipeline.py

Primary orchestrator and backend execution controller of the MathGPT project.
Integrates all independent stages (Vision Preprocessing -> Segmentation -> Ordering 
-> CNN Classification -> Formula Reconstruction -> Symbolic Solving -> LLM Tutoring).

Exposes:
  - run_pipeline(image) : Main entry point used by backend server and CLI.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure project root is in system path to handle relative module imports
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from src.preprocessing.preprocess import preprocess
from src.preprocessing.camera_preprocess import prepare_camera_image
from src.segmentation.segment import segment, extract_patch
from src.segmentation.order import order_symbols, merge_overlapping_boxes
from src.recognition.predict import SymbolPredictor
from src.reconstruction.reconstruct import reconstruct_expression
from src.solver.steps import generate_steps
from src.explanation.explain import explain_solution

# Maintain a single instance of SymbolPredictor in RAM to avoid expensive reinitializations
_predictor: SymbolPredictor | None = None


def _get_predictor() -> SymbolPredictor:
    """
    Returns the Singleton SymbolPredictor instance. Instantiates it on first call.
    """
    global _predictor
    if _predictor is None:
        _predictor = SymbolPredictor()
    return _predictor


def run_pipeline(image: np.ndarray, source: str = "upload") -> dict:
    """
    Executes the complete, end-to-end MathGPT pipeline on a source image.

    source: "draw" | "upload" | "camera" — camera applies extra normalization first.
    """
    try:
        working = image
        if source == "camera":
            working = prepare_camera_image(image)

        # --- STAGE 1: IMAGE PREPROCESSING ---
        binary = preprocess(working)

        # --- STAGE 2: GEOMETRIC SEGMENTATION ---
        # Locates independent stroke boundary contours across the binary canvas
        raw_boxes = segment(binary)
        if not raw_boxes:
            return _error("No mathematical symbols detected in the image.")

        # --- STAGE 3: STROKE MERGING & READING ORDER SORT ---
        # Combines separated multi-stroke characters (like '=' or '÷') and orders them left-to-right
        merged_boxes = merge_overlapping_boxes(raw_boxes)
        ordered_boxes = order_symbols(merged_boxes)

        if not ordered_boxes:
            return _error("No symbols remained after contour cleanup.")

        # --- STAGE 4: NEURAL NETWORK RECOGNITION (CNN) ---
        # Crop, square-pad, and resize each segmented symbol to 28x28 EMNIST format, then classify
        predictor = _get_predictor()
        recognized = []
        # Confidence threshold: blurry camera patches produce lower CNN scores
        # so we use a more lenient threshold for camera input to avoid discarding
        # all symbols. Canvas/upload images get a stricter filter.
        CONFIDENCE_THRESHOLD = 0.25 if source == "camera" else 0.40

        for box in ordered_boxes:
            patch = extract_patch(binary, box)
            label, confidence = predictor.predict_patch(patch)

            if confidence < CONFIDENCE_THRESHOLD:
                continue  # Discard low-confidence detections silently

            recognized.append({
                "x": box[0],
                "y": box[1],
                "w": box[2],
                "h": box[3],
                "symbol": label,
                "confidence": round(confidence, 4),
            })

        # --- STAGE 5: FORMULA RECONSTRUCTION ---
        # Parses isolated labels into a cohesive LaTeX expression, detecting superscripts spatially
        recon_result = reconstruct_expression(recognized)
        expression = recon_result.get("expression", "")

        if not expression:
            return _error("Could not parse a mathematically valid expression.")

        # --- STAGE 6: ALGEBRAIC SYMBOLIC SOLVER ---
        # Employs SymPy to solve linear variables or arithmetic evaluations step-by-step
        solution_str = ""
        steps = []
        try:
            if "=" in expression:
                steps = generate_steps(expression)
                if steps:
                    solution_str = steps[-1].get("latex", "")
            else:
                # Pure arithmetic or expression fallback (e.g. '3x + 2')
                from src.solver.steps import parse_side, fmt
                val = parse_side(expression)
                solution_str = fmt(val)
        except Exception as e:
            return _error(f"Invalid expression. The AI thought you wrote: '{expression}'")

        # --- STAGE 7: LLM TUTOR EXPLANATION ---
        # Passes structured steps to local LLM container (via Ollama) to synthesize step-by-step tutoring explanations
        explanation = ""
        if steps:
            explanation = explain_solution(expression, steps)

        # --- STAGE 8: FORMAT OUTPUT RESULTS ---
        symbols_out = [
            {"symbol": s["symbol"], "box": [s["x"], s["y"], s["w"], s["h"]]}
            for s in recognized
        ]

        return {
            "status": "success",
            "recognized_expression": expression,
            "solution": solution_str,
            "explanation": explanation,
            "symbols": symbols_out,
            "source": source,
        }

    except Exception as e:
        return _error(str(e))


def _error(msg: str) -> dict:
    """
    Standardized dictionary payload returned on pipeline execution crashes.
    """
    return {
        "status": "error",
        "recognized_expression": "",
        "solution": "",
        "explanation": "",
        "symbols": [],
        "error": msg,
    }


if __name__ == "__main__":
    import argparse
    import cv2
    from src.pipeline.debug import show_full_debug_dashboard

    parser = argparse.ArgumentParser(description="Run the MathGPT pipeline.")
    parser.add_argument("image_path", help="Path to the equation image file")
    parser.add_argument("--debug", action="store_true", help="Launch interactive step-by-step visual dashboard")
    args = parser.parse_args()

    img = cv2.imread(args.image_path)
    if img is None:
        print(f"[Error] Could not locate or read image: {args.image_path}")
        sys.exit(1)

    if args.debug:
        show_full_debug_dashboard(img)
    else:
        result = run_pipeline(img)
        print("\n" + "=" * 50)
        print(f"Status             : {result['status']}")
        if result["status"] == "error":
            print(f"Error              : {result['error']}")
        else:
            print(f"Expression         : {result['recognized_expression']}")
            print(f"Solution           : {result['solution']}")
            print("\n" + "-" * 50)
            print("AI Step-by-Step Explanation:")
            print("-" * 50)
            print(result['explanation'])
            print("=" * 50)
