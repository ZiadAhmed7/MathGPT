# MathGPT - Comprehensive Project Explanation Guide

Welcome to the comprehensive guide for MathGPT. This document is written to help the entire team understand every stage of the project pipeline, the AI models involved, the codebase structure, and the mathematical logic running under the hood.

---

## 1. High-Level Architecture Overview

MathGPT takes a handwritten mathematical equation (from a camera, uploaded image, or digital canvas) and converts it into a digital LaTeX format, algebraically solves it, and provides a step-by-step natural language explanation.

The core of this system resides in the **Pipeline Orchestrator (`src/pipeline/run_pipeline.py`)**. 
When a user clicks "Solve" in the UI, the pipeline executes the following 8 stages sequentially:

1. **Preprocessing:** Cleans the image.
2. **Segmentation:** Draws boxes around individual symbols.
3. **Ordering:** Merges broken strokes and sorts symbols left-to-right.
4. **Recognition (CNN):** Predicts what each symbol is.
5. **Reconstruction:** Builds a mathematical string (detecting exponents).
6. **Solving:** Solves the math using SymPy.
7. **Explanation:** An LLM acts as a tutor.
8. **UI Output:** Sends the results back to React.

---

## 2. Stage-by-Stage Breakdown

### Stage 1: Preprocessing (`src/preprocessing/`)
- **What it does:** Converts the raw, potentially messy image into a clean black-and-white (binary) silhouette.
- **How it works:** If the image comes from a camera, it passes through `camera_preprocess.py` to handle uneven lighting and blur. It uses thresholding techniques (like Otsu's method) to separate the dark ink from the white paper, outputting a binary array where symbols are white pixels and the background is black.

### Stage 2: Segmentation (`src/segmentation/segment.py`)
- **What it does:** Locates the physical boundaries of each handwritten stroke.
- **How it works:** It uses OpenCV (`cv2.findContours`) to find all disconnected groupings of white pixels. 
- **Noise Filtering:** It calculates the total area of the image and sets an adaptive threshold (`~0.007%` of the image area). Any contour smaller than this is discarded as camera noise or paper grain.
- **Formatting:** Each cropped symbol is pasted onto a square black canvas and padded with a **15% margin**, then resized to 28x28 pixels. This perfectly matches the EMNIST dataset format, which is critical for the CNN to recognize it accurately.

### Stage 3: Ordering & Merging (`src/segmentation/order.py`)
- **What it does:** Groups disconnected strokes into single symbols and sorts them.
- **How it works (Merging):** Many mathematical characters are made of multiple strokes (e.g., the two horizontal lines in `=`, or the dots in `÷`). The system checks if bounding boxes overlap horizontally and have a vertical gap less than 55% of the median symbol height. If they do, it merges them into a single bounding box. It also merges horizontal splits caused by faint pen strokes.
- **How it works (Sorting):** Once all symbols are cleanly boxed, it sorts them strictly from left to right based on their X-coordinates to form a reading sequence.

### Stage 4: CNN Recognition (`src/recognition/cnn.py`)
- **What it does:** Predicts the mathematical character inside each 28x28 bounding box.
- **How it works:** The custom PyTorch `SymbolCNN` uses three Convolutional Blocks to extract spatial features:
  1. `Conv2d (32 channels) -> BatchNorm -> ReLU -> MaxPool`
  2. `Conv2d (64 channels) -> BatchNorm -> ReLU -> MaxPool`
  3. `Conv2d (128 channels) -> BatchNorm -> ReLU -> MaxPool`
- These features are flattened and passed through a Fully Connected (Linear) layer with Dropout (to prevent overfitting) to output the final class prediction (e.g., 'plus', '3', 'letter_x'). 
- **Confidence Thresholds:** Camera inputs are allowed a lower confidence threshold (`0.25`) because they are inherently blurrier, whereas clear digital canvas uploads require a stricter threshold (`0.40`).

### Stage 5: Formula Reconstruction (`src/reconstruction/reconstruct.py`)
- **What it does:** Converts a list of individual symbols (e.g., `["2", "x", "2"]`) into a logical string (`2x^2`).
- **How it works:** It maps text labels to standard math notation. Crucially, it detects **superscripts (exponents)** by analyzing the geometry. If a symbol (like "2") is situated physically higher on the Y-axis and is smaller in height than the previous symbol (the base, like "x"), the system identifies it as an exponent and injects a power caret (`^`).

### Stage 6: Symbolic Solver (`src/solver/steps.py`)
- **What it does:** Algebraically solves the reconstructed formula.
- **How it works:** It uses `SymPy`, Python's symbolic math library. The system dynamically finds the target variable (usually `x`). It then generates mathematical steps by:
  1. Subtracting variable terms from the right-hand side.
  2. Subtracting constant numbers from the left-hand side.
  3. Dividing by the final coefficient.
- Each action generates a clean LaTeX string representing that step (e.g., "Subtract 5 from both sides").

### Stage 7: LLM Explanation (`src/explanation/explain.py`)
- **What it does:** Generates natural, child-friendly tutoring text.
- **How it works:** It communicates with a local instance of Ollama running a lightweight LLM (like `phi3-short`). It constructs a strict prompt injecting the SymPy steps and explicitly instructs the LLM *not* to use complex LaTeX. This ensures the explanations look like plain text ("Divide both sides by 7") rather than raw code (`\frac{x}{7}`).

### Stage 8: UI Integration (`run_ui.py` & `App.js`)
- **What it does:** Bridges the Python AI backend with the React frontend.
- **How it works:** Instead of running a complex web server, MathGPT uses `pywebview`. This launches the React app in a native desktop window. When the user draws on the canvas and clicks "Solve", the React app passes the image directly into Python's `run_pipeline` function.

---

## 3. Training & Datasets (`training/train.py`)

To achieve the ~0.061 validation loss, the model was trained carefully:
- **Imbalance Handling:** Operators (`+`, `-`, `=`) occur less frequently than digits. The `CrossEntropyLoss` function uses weights to penalize the model more if it gets rare classes wrong.
- **Optimization:** Trained with Adam and a `ReduceLROnPlateau` scheduler (which halves the learning rate if the validation loss stops improving for 2 epochs).
- **Checkpoints:** The best-performing model weights are automatically saved to `training/saved_models/best_symbol_cnn.pth`.

## 4. Codebase Navigation Cheatsheet

- `src/pipeline/run_pipeline.py`: Start here to understand the execution flow.
- `src/recognition/cnn.py`: The Neural Network architecture.
- `src/reconstruction/reconstruct.py`: The spatial logic for finding exponents.
- `src/solver/steps.py`: The algebra logic using SymPy.
- `UI/App.js`: The frontend React codebase.
- `training/train.py`: The deep learning training loop.

*This concludes the MathGPT Project Explanation.*
