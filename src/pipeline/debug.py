"""
debug.py

Interactive, multi-panel diagnostic dashboard utilizing Matplotlib to visualize
every single step of image processing, segmentation, and classification.
"""

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any
from pathlib import Path

from src.preprocessing.preprocess import preprocess
from src.segmentation.segment import segment, extract_patch
from src.segmentation.order import order_symbols, merge_overlapping_boxes
from src.recognition.predict import SymbolPredictor
from src.reconstruction.reconstruct import reconstruct_expression


def show_full_debug_dashboard(image: np.ndarray) -> None:
    """
    Spawns a graphical diagnostic window mapping visual progress through the pipeline stages.
    Also logs thorough diagnostic data directly to the terminal.
    """
    print("\n[Visual Debugger] Launching MathGPT Step-by-Step Diagnostics Dashboard...")

    # --- PANEL 1: ORIGINAL SOURCE INPUT ---
    original = image.copy()
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    # --- PANEL 2: ADAPTIVE BINARY CANVASES ---
    binary = preprocess(image)
    binary_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    # --- PANEL 3: RAW CONTOUR SEGMENTATION ---
    raw_boxes = segment(binary)
    vis_raw = original.copy()
    for i, box in enumerate(raw_boxes):
        x, y, w, h = box
        cv2.rectangle(vis_raw, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(vis_raw, f"#{i+1}", (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    vis_raw_rgb = cv2.cvtColor(vis_raw, cv2.COLOR_BGR2RGB)

    # --- PANEL 4: MERGING COMPOSITES & READING SEQUENCE SORT ---
    merged_boxes = merge_overlapping_boxes(raw_boxes)
    ordered_boxes = order_symbols(merged_boxes)

    # Instantiate prediction engine
    predictor = SymbolPredictor()

    recognized = []
    patches = []
    vis_merged = original.copy()

    for i, box in enumerate(ordered_boxes):
        x, y, w, h = box
        patch = extract_patch(binary, box)
        patches.append(patch)

        # Classify patch with CNN model
        label, confidence = predictor.predict_patch(patch)

        recognized.append({
            "x": box[0], "y": box[1], "w": box[2], "h": box[3],
            "symbol": label, "confidence": confidence,
            "patch": patch
        })

        # Draw green bounding boxes and model prediction overlays on image
        cv2.rectangle(vis_merged, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis_merged, f"{i+1}:{label}", (x, max(y - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    vis_merged_rgb = cv2.cvtColor(vis_merged, cv2.COLOR_BGR2RGB)

    # --- PANEL 5: FORMULA STRING RECONSTRUCTION ---
    recon_result = reconstruct_expression(recognized)
    reconstructed_expression = recon_result.get("expression", "")

    # Execute step-by-step Math Solver & LLM Tutoring Explanations internally
    solution_str = ""
    explanation_str = ""
    try:
        if reconstructed_expression:
            if "=" in reconstructed_expression:
                from src.solver.steps import generate_steps
                from src.explanation.explain import explain_solution
                steps = generate_steps(reconstructed_expression)
                if steps:
                    solution_str = steps[-1].get("latex", "")
                    explanation_str = explain_solution(reconstructed_expression, steps)
            else:
                from sympy import sympify
                val = sympify(reconstructed_expression.replace("^", "**"))
                solution_str = str(val)
                explanation_str = f"Arithmetic operation evaluated to: {solution_str}."
    except Exception as e:
        solution_str = f"Error: {e}"
        explanation_str = f"Could not solve: {e}"

    # ==========================================
    # LOG DIAGNOSTICS TO TERMINAL
    # ==========================================
    print("\n" + "=" * 60)
    print("               MATHGPT DIAGNOSTIC LOGS               ")
    print("=" * 60)
    print(f"1. Detected Raw Silhouettes    : {len(raw_boxes)}")
    print(f"2. Merged Math Characters       : {len(ordered_boxes)}")
    print("3. Model Classifications:")
    for idx, r in enumerate(recognized):
        print(f"   [{idx + 1}] Boundary [x={r['x']}, y={r['y']}, w={r['w']}, h={r['h']}]")
        print(f"       Classified: '{r['symbol']}' with confidence: {r['confidence']:.2%}")
    print(f"\n4. Final Reconstructed String  : {reconstructed_expression}")
    print(f"5. Calculated Solver Solution  : {solution_str}")
    print("\n" + "-" * 60)
    print("6. AI STEP-BY-STEP EXPLANATION:")
    print("-" * 60)
    if explanation_str:
        print(explanation_str)
    else:
        print("No tutoring steps generated.")
    print("=" * 60)

    # ==========================================
    # CONSTRUCT GRAPHICAL MATPLOTLIB WINDOW
    # ==========================================
    fig = plt.figure(figsize=(14, 10))
    fig.canvas.manager.set_window_title("MathGPT Pipeline Visual Diagnostics")

    # ROW 1: Pipeline stage representations
    ax1 = fig.add_subplot(2, 4, 1)
    ax1.imshow(original_rgb)
    ax1.set_title("1. Original Input", fontsize=10, fontweight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 4, 2)
    ax2.imshow(binary_rgb)
    ax2.set_title("2. Adaptive Binary", fontsize=10, fontweight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(2, 4, 3)
    ax3.imshow(vis_raw_rgb)
    ax3.set_title(f"3. Raw Contours ({len(raw_boxes)})", fontsize=10, fontweight="bold")
    ax3.axis("off")

    ax4 = fig.add_subplot(2, 4, 4)
    ax4.imshow(vis_merged_rgb)
    ax4.set_title("4. Merged & Sorted", fontsize=10, fontweight="bold")
    ax4.axis("off")

    # ROW 2: Crop patches sent to CNN classification model
    n_patches = len(patches)
    if n_patches > 0:
        sub_grid_spec = fig.add_gridspec(2, max(6, n_patches), hspace=0.4, wspace=0.3)

        for idx, patch in enumerate(patches):
            label = recognized[idx]["symbol"]
            conf = recognized[idx]["confidence"]

            # Place isolated patches side-by-side in Row 2
            ax_patch = fig.add_subplot(sub_grid_spec[1, idx])
            ax_patch.imshow(patch, cmap="gray")
            ax_patch.set_title(f"#{idx+1}: {label}\n({conf:.1%})", fontsize=9, color="green" if conf > 0.8 else "red")
            ax_patch.axis("off")

            # Draw structural borders
            ax_patch.patch.set_edgecolor('black')
            ax_patch.patch.set_linewidth(1)

    # Supertitle banner
    fig.suptitle(
        f"MathGPT Pipeline Diagnostics Dashboard\n"
        f"Reconstructed Expression:  \"{reconstructed_expression}\"",
        fontsize=16,
        fontweight="bold",
        color="darkgreen"
    )

    plt.tight_layout()

    # Save visual debug dashboard to data/samples/
    debug_img_path = Path("data/samples/debug_output.png")
    debug_img_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(debug_img_path, dpi=150)
    print(f"\n[Visual Debugger] Saved diagnostics dashboard image to: {debug_img_path.resolve()}")

    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize the step-by-step pipeline stages.")
    parser.add_argument("image_path", help="Path to the equation image file")
    args = parser.parse_args()

    img = cv2.imread(args.image_path)
    if img is None:
        print(f"[Error] Could not locate or read image at: {args.image_path}")
        sys.exit(1)

    show_full_debug_dashboard(img)
