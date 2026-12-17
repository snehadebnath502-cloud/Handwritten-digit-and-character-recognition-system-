# Handwritten Equation Recognition & Evaluator

An end-to-end computer vision and deep learning tool that reads handwritten arithmetic expressions directly from photographs and computes their final value. Powered by **OpenCV**, **TensorFlow/Keras**, and Python's secure **`ast` module**, the pipeline removes uneven shadows, paper texture, and notebook lines, isolates individual symbols, standardizes stroke thickness, and produces an annotated output image with the solved result.

---

## Core Capabilities

* **Adaptive Background & Line Cleanup:** Isolates handwritten pen or pencil ink (`extract_clean_ink_mask`) using large-kernel Gaussian background subtraction, Otsu binarization, and page-wide horizontal morphological filtering to eliminate lighting gradients and ruled lines while keeping `-` and `+` operators intact.
* **Speck-Resistant Symbol Segmentation:** Extracts character contours (`segment_characters`), rejects dust specks and tiny marks using ink-density checks and median-area outlier filtering, and organizes bounding boxes into natural top-to-bottom, left-to-right reading order.
* **Automatic Stroke-Weight Normalization:** Uses Euclidean distance transforms (`prepare_28x28_input`) to measure each character's thickness and selectively dilate thin strokes before centering it on a clean `28×28` white background with solid black ink.
* **Multi-Scale Ensemble Classification:** Passes every character through the CNN at three complementary scale and stroke presets (`predict_character_ensemble`) and averages their softmax probabilities across all 16 supported symbols for more reliable predictions.
* **Secure Expression Solver (`ast`):** Evaluates recognized token sequences (`calculate_expression`) via a restricted Abstract Syntax Tree walker instead of unsafe `eval()`, handling bracket conversion (`[` `]` $\rightarrow$ `(` `)`), implicit multiplication (such as `2(3+4)` $\rightarrow$ `2*(3+4)`), leading-zero trimming, and optional `%`-as-division mode.
* **Automated Path Detection & Colab Ready:** Includes a smart path resolver (`resolve_image_path`) that locates uploaded images inside `/content`, supports `compile=False` fallback loading for cross-version `.h5` models, saves high-resolution annotated output (`project_output.png`), and triggers automatic downloads in Google Colab.

---

## Processing Pipeline

```text
Input Photograph (Full-Page or Cropped)
   │
   ▼
[1. Ink Extraction & Cleanup]
   │  • Gaussian Background Subtraction + Otsu Thresholding
   │  • Page-Wide Ruled-Line & Speckle Suppression
   ▼
[2. Character Detection & Ordering]
   │  • Ink-Density & Median-Area Outlier Filtering
   │  • Reading-Order Row Clustering (Left-to-Right, Top-to-Bottom)
   ▼
[3. 28×28 Normalization & Ensemble Inference]
   │  • Distance-Transform Stroke Standardization
   │  • Averaged Softmax Predictions across 3 Scale/Stroke Variants
   ▼
[4. Safe Evaluation & Visualization]
   • Restricted AST Math Parser (Brackets & Implicit Multiplication)
   • Annotated Bounding-Box Image + 28×28 Character Preview Strip
```

---

## Example Output

### 1. Detected Equation & Calculated Result (`1+2+3+4 = 10`)

![Annotated Result](assets/project_output.png)

### 2. Normalized `28×28` Model Inputs

![Model Input Strip](assets/cnn_previews.png)

> **Tip:** Save your generated `project_output.png` (and an optional screenshot of the `28×28` character strip) inside an `assets/` folder in your repository so they display automatically on GitHub.

---

## Supported Symbol Classes

The CNN model (`math_solver_model.h5`) predicts 16 classes in the exact index order below:

```python
['%', '*', '+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']']
```

| Type | Symbols | Behavior |
| :--- | :--- | :--- |
| **Digits** | `0` – `9` | Strips leading zeros on multi-digit integers automatically |
| **Operators** | `+`, `-`, `*`, `%` | Toggle `percent_as_division=True` to evaluate `%` as `/` |
| **Brackets** | `[`, `]` | Converted to `(` and `)` with implicit multiplication support |

---

## Requirements

* **Python:** `3.9` or higher
* **Model File:** `math_solver_model.h5` (in the project folder or `/content/math_solver_model.h5` on Colab)
* **Libraries:** `numpy`, `opencv-python`, `tensorflow`, `matplotlib`, `Pillow`

---

## How to Run

### Option 1: Google Colab (Recommended)

1. Upload **`math_solver_model.h5`** and your handwritten equation photo (for example, `project_output.png.jpeg`) to the `/content/` directory.
2. Paste the script into a Colab cell and run it. The built-in `resolve_image_path()` helper automatically locates your image if the filename differs slightly.
3. View the inline annotated result and `28×28` preview strip; `/content/project_output.png` will be saved and downloaded automatically.

---

### Option 2: Local Environment

1. **Clone the repository and install dependencies:**

   ```bash
   git clone https://github.com/your-username/handwritten-equation-solver.git
   cd handwritten-equation-solver
   pip install -r requirements.txt
   ```

2. **Point to your image inside `solver.py`:**

   ```python
   read_and_calculate(
       "path/to/your/equation.png",
       rotate_deg=0,
       percent_as_division=False,
       show_output=True,
       auto_download=False,
   )
   ```

3. **Execute the script:**

   ```bash
   python solver.py
   ```

---

## Project Layout

```text
├── README.md                   # Project documentation
├── requirements.txt            # Python package dependencies
├── solver.py                   # Segmentation, ensemble CNN & AST math solver
├── math_solver_model.h5        # Pre-trained 16-class Keras CNN weights
└── assets/
    ├── project_output.png      # Annotated equation & final result image
    └── cnn_previews.png        # Preprocessed 28×28 input strip
```