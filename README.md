# Wildfire Detection — Binary Image Classification with PyTorch (From-Scratch MLP)

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Course](https://img.shields.io/badge/HCMUS-Digital%20Image%20%26%20Video%20Processing-0052CC)](https://www.hcmus.edu.vn/)

A from-scratch Multi-Layer Perceptron (MLP) built in PyTorch for binary wildfire image classification (`fire` vs. `nofire`). Every core deep-learning component—activation functions and their derivatives, weight initializers, explicit forward/backward passes, SGD + Momentum + $L_2$ weight updates, data augmentation, and evaluation metrics—is implemented directly using low-level tensor operations without relying on `torch.nn.Linear`, `torch.nn.init`, `torch.optim`, or `sklearn.metrics`.

> **Full Technical Report (Vietnamese):** [`doc/24120457_report_th02.pdf`](doc/24120457_report_th02.pdf) (LaTeX source in [`report/`](report/))

---

## Key Highlights

- **Explicit Forward & Backward Propagation:** `BinaryMLP` inherits `torch.nn.Module` and implements both `forward()` and manual `backward()` with analytical gradients, $L_2$ regularization, gradient norm clipping, and SGD with Momentum (`0.85`).
- **Custom Tensor Activations (`source/activations.py`):** `Sigmoid`, `Tanh`, and `ReLU` along with their analytical derivatives, numerical overflow clamping, and unit tests.
- **Custom Weight Initializers (`source/initializers.py`):** `Random Normal` ($\sigma = 1.0$), `Xavier / Glorot`, and `He / Kaiming`, benchmarked side-by-side under identical hyperparameters.
- **Custom Data Pipeline & Augmentations (`source/dataset.py`):** Stratified 70/15/15 split (`seed=42`), $64 \times 64 \times 3 \rightarrow 12{,}288$-D normalization to $[0, 1]$, and on-the-fly training augmentations (random horizontal flip, rotation in $[-15^\circ, +15^\circ]$ with border reflection, and brightness/contrast jitter).
- **Custom Evaluation Metrics (`source/metrics.py`):** Confusion matrix (`TP`, `TN`, `FP`, `FN`) and five binary metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `Specificity`) at threshold `0.5`, verified with unit tests.

---

## Model Architecture

The network flattens each $64 \times 64 \times 3$ RGB image into a $12{,}288$-dimensional vector and passes it through two hidden layers (`256` and `64` units) to a single Sigmoid output neuron (**3,162,497 trainable parameters**).

<p align="center">
  <img src="report/images/figures/02_model_architecture.png" alt="BinaryMLP Architecture" width="85%"/>
</p>

---

## Dataset

- **Source:** [Wildfire Detection Image Data (Kaggle)](https://www.kaggle.com/datasets/brsdincer/wildfire-detection-image-data)
- **Balanced Subset:** **1,900 images** (950 `fire`, 950 `nofire`)
- **Backup Split Archive:** [Google Drive (Train / Val / Test)](https://drive.google.com/drive/folders/1xSllQqsUgxK6NRVOGPRzk0LobLADRICX)

| Split | `nofire` | `fire` | Total | Ratio | Augmentation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 665 | 665 | **1,330** | 70% | Flip, Rotation ($\pm 15^\circ$), Brightness/Contrast |
| **Validation** | 142 | 142 | **284** | 15% | None |
| **Test** | 143 | 143 | **286** | 15% | None |

---

## Experimental Results

All experiments were executed on **NVIDIA GeForce RTX 2050** (Python 3.13, PyTorch `2.6.0+cu124`) with `batch_size = 64`, `lr = 0.015`, `momentum = 0.85`, and `L2 = 1e-4`.

### 1. Weight Initialization Comparison (`ReLU`, 30 Epochs)

| Initializer | Epoch 1 Loss | Epoch 30 Loss | Best Val Loss | Test Acc (%) | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Random Normal` ($\sigma = 1.0$) | 5.0093 | 0.4404 | 0.3412 | 82.17% | 0.7884 |
| `Xavier / Glorot` | **0.4062** | 0.1556 | **0.1379** | 92.66% | 0.9258 |
| `He / Kaiming` | 0.4103 | **0.1436** | 0.1533 | **93.01%** | **0.9296** |

<p align="center">
  <img src="source/outputs/03_weight_init_convergence.png" alt="Weight Initialization Convergence" width="90%"/>
</p>

### 2. Activation Function Comparison (35 Epochs)

| Configuration | Best Epoch | Best Val Loss | Test Acc (%) | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sigmoid + Xavier` | 30 | 0.1700 | 92.66% | 0.9296 | 0.9231 | 0.9263 |
| `Tanh + Xavier` *(selected by Best Val Loss)* | **29** | **0.1355** | 93.01% | 0.9241 | **0.9371** | 0.9306 |
| `ReLU + He` | 32 | 0.1452 | **93.71%** | **0.9371** | **0.9371** | **0.9371** |

### 3. Best Model Evaluation on Test Set (`Tanh + Xavier`, $N = 286$)

- **Accuracy:** `93.01%` ($266 / 286$)
- **Precision:** `0.9241` | **Recall:** `0.9371` | **F1-Score:** `0.9306` | **Specificity:** `0.9231`
- **Confusion Matrix:** `TP = 134`, `TN = 132`, `FP = 11`, `FN = 9`

<p align="center">
  <img src="source/outputs/05_test_confusion_matrix.png" alt="Test Confusion Matrix and Metrics" width="90%"/>
</p>

---

## Project Structure

```text
.
├── doc/
│   └── 24120457_report_th02.pdf      # Final compiled PDF report (28 pages)
├── report/                           # Clean LaTeX source (XeLaTeX + BibTeX)
│   ├── main.tex
│   ├── references.bib
│   ├── setup/                        # packages.tex, macros.tex
│   ├── frontmatter/                  # titlepage.tex
│   ├── chapters/                     # 01-mo-dau.tex ... 06-ket-luan.tex
│   └── images/                       # Report figures & HCMUS logo
├── source/
│   ├── activations.py                # Sigmoid, Tanh, ReLU + analytical derivatives
│   ├── dataset.py                    # Stratified split, preprocessing & augmentation
│   ├── initializers.py               # Random Normal, Xavier/Glorot, He/Kaiming
│   ├── metrics.py                    # Confusion matrix & 5 binary classification metrics
│   ├── model.py                      # BinaryMLP (explicit forward, backward & SGD)
│   ├── visualize.py                  # 300 DPI plotting utilities
│   ├── main.ipynb                    # End-to-end experiment notebook
│   └── outputs/                      # Generated 300 DPI experiment figures
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/HuynhThoai1/wildfire-detection-pytorch-ffnn.git
   cd wildfire-detection-pytorch-ffnn
   pip install -r requirements.txt
   ```

2. **Prepare the dataset:**
   Download the split dataset from the [Google Drive backup](https://drive.google.com/drive/folders/1xSllQqsUgxK6NRVOGPRzk0LobLADRICX) (or the [Kaggle source](https://www.kaggle.com/datasets/brsdincer/wildfire-detection-image-data)) and place `train/`, `val/`, `test/` under `source/data/`.

3. **Run the notebook:**
   Open and run [`source/main.ipynb`](source/main.ipynb) in Jupyter / VS Code to reproduce all training curves, comparisons, and test metrics.

---

## Author

- **Huỳnh Chí Thoại** (`24120457`) — Class `24_23`
- **Course:** Digital Image & Video Processing (*Xử lý ảnh số & Video số*) — Lab #02
- **Institution:** University of Science, VNU-HCM (HCMUS)
- **Instructors:** Dr. Lý Quốc Ngọc, M.Sc. Nguyễn Mạnh Hùng
