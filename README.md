---
title: MathGPT
emoji: 🧮
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
hardware: cpu-basic
---

# MathGPT

MathGPT is a clean, modular, environment-portable AI system capable of translating handwritten mathematical equations into solved, explainable digital formats.

## 🚀 Environment Setup (Portable)

We strongly recommend **Python 3.11** for stability and hardware compatibility (especially for native PyTorch CUDA support on Windows).

### 1. Create and Activate Virtual Environment
**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
```
**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(For Windows NVIDIA GPU users, install CUDA PyTorch to speed up training: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`)*

---

## 🏗️ Project Architecture & Structure

The codebase has been refactored into a clear, modular structure to cleanly separate data, training, testing, and production inference.

```text
MathGPT/
│
├── data/                               # Dataset and samples
│   ├── dataset/                        # Auto-generated dataset (train/test/val)
│   ├── fonts/                          # Fonts used for synthetic data
│   └── samples/                        # Test images and sample JSONs
│
├── src/                                # Core inference and application logic
│   ├── config.py                       # Shared configuration parameters
│   ├── preprocessing/                  # Image cleaning, binarization (Pending)
│   ├── segmentation/                   # OpenCV contour extraction & spatial ordering
│   ├── recognition/                    # CNN classification module
│   ├── reconstruction/                 # Mathematical expression builder (Superscripts, fractions)
│   ├── solver/                         # Equation solving logic using SymPy
│   ├── explanation/                    # LLM step-by-step logic
│   ├── pipeline/                       # End-to-end integration (run_pipeline.py)
│   └── ui/                             # Desktop bridge (pywebview → run_pipeline)
│
├── training/                           # Strictly Model training and evaluation
│   ├── train.py                        # Training pipeline
│   ├── evaluate.py                     # Generates confusion matrices / metrics
│   ├── dataset_loader.py               # EMNIST + synthetic operators DataLoader
│   └── saved_models/                   # Trained weights (.pth checkpoints)
│
├── scripts/                            # Standalone scripts (e.g., prepare_dataset.py)
├── experiments/                        # Experimental/Debug code (experiment.py)
└── tests/                              # Unit/Integration Tests
```

---

## ⚙️ End-to-End Runtime Pipeline

Once fully implemented, the execution flow for a user's uploaded equation image will be:

1. **Input**: A raw image (camera, whiteboard, or scanned paper) containing a mathematical equation.
2. **Preprocessing (`src/preprocessing`)**: Binarization (e.g., Otsu's thresholding) and morphological noise removal.
3. **Segmentation (`src/segmentation`)**: OpenCV extracts contours to draw bounding boxes around individual handwritten mathematical symbols.
4. **Ordering (`src/segmentation`)**: Bounding boxes are sorted logically left-to-right (while retaining spatial top-to-bottom relationships for superscripts/fractions).
5. **Recognition (`src/recognition`)**: Each segmented character patch is fed into the PyTorch CNN to output the top predicted mathematical symbol.
6. **Reconstruction (`src/reconstruction`)**: The ordered symbols and their spatial coordinates are transformed into an executable mathematical string (e.g., `x^2 + 5 = 0`).
7. **Solving (`src/solver`)**: Symbolic math tools (SymPy) evaluate the expression or solve for variables.
8. **Explanation (`src/explanation`)**: The original equation and the generated solution steps are passed to an LLM to produce natural language tutoring.
9. **UI Output (`UI/` + `src/ui`)**: The React desktop UI renders the parsed expression, solution, explanation, and optional debug images.

---

## 🖥️ Desktop UI (local integration)

The UI talks to Python **directly** through [pywebview](https://pywebview.flowrl.com/) — no HTTP server or REST API.

```powershell
# 1. Activate venv and install deps (includes pywebview)
pip install -r requirements.txt

# 2. Build the React UI once
cd UI
npm install
npm run build
cd ..

# 3. Launch the desktop app
python run_ui.py
```

Draw on the whiteboard, upload an image, or use the camera — then click **Solve equation**. The embedded UI calls `run_pipeline(image)` in the same Python process.

---

## 🧠 Usage Commands

### 1. Prepare Dataset
Procedurally generate math operators into `data/dataset/processed/`.
```powershell
python scripts/prepare_dataset.py
```

### 2. Train the Model
```powershell
python training/train.py --epochs 20 --batch_size 64
```

### 3. Evaluate on Test Set
```powershell
python training/evaluate.py
```

### 4. Single Symbol Inference
Predict an isolated symbol from a file path:
```powershell
python src/recognition/predict.py "data/samples/number4test.png" --visualize
```

---

## 🚧 Remaining Implementation Tasks
1. **OpenCV Segmentation**: Implement the contour extraction logic (`src/segmentation/segment.py`).
2. **End-to-End Hookup**: Connect the segmentation outputs (bounding boxes + cropped patches) to the `reconstruct_expression` logic.
3. **UI polish**: Further refine recognition accuracy and desktop UX (`UI/`, `run_ui.py`).
