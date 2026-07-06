# 🌌 GalaxyNet — Galaxy Morphology Classification with ResNet-18

Multi-class classification of galaxy morphology from telescope imagery, using **transfer learning** with a **ResNet-18** backbone in **PyTorch**. The project runs three progressively more sophisticated fine-tuning experiments on the **Galaxy10 DECals** dataset (17,736 images, 10 morphology classes) and ships an interactive web app for live inference.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white">
  <img alt="Best test accuracy" src="https://img.shields.io/badge/Test%20Accuracy-76.4%25-4a9eff">
  <img alt="Macro AUC" src="https://img.shields.io/badge/Macro%20AUC-0.966-34d88a">
</p>

---

## 📋 Table of Contents

- [Results](#-results)
- [Dataset](#-dataset)
- [Approach: Three Experiments](#-approach-three-experiments)
- [Key Findings](#-key-findings)
- [Engineering Highlights](#-engineering-highlights)
- [Interactive Web App](#-interactive-web-app)
- [Getting Started](#-getting-started)
- [Running on Google Colab](#-running-on-google-colab)
- [Pre-trained Weights](#-pre-trained-weights)
- [Project Structure](#-project-structure)
- [The 10 Morphology Classes](#-the-10-morphology-classes)
- [Tech Stack](#-tech-stack)
- [Acknowledgements](#-acknowledgements)

---

## 📊 Results

All metrics are on a held-out **test set** (10% stratified split, never seen during training or validation).

| Experiment | Strategy | Test Accuracy | Macro AUC | Trainable Params |
|---|---|:---:|:---:|:---:|
| **1 — Baseline** | Head-only · basic aug · StepLR | 45.1% | 0.873 | 1.2% |
| **2 — Advanced Aug** ⭐ | Fine-tune · heavy aug · CosineAnnealingLR | **76.4%** | **0.966** | 94.0% |
| **3 — Progressive** | OneCycleLR · Mixup · RandAugment | 73.7% | 0.958 | up to 100% |

⭐ **Experiment 2 is the best model** and is the one served by the web app.

### Best model — Experiment 2

| Confusion Matrix | Per-Class AUC | Training Curves |
|:---:|:---:|:---:|
| ![Exp2 confusion matrix](results/plots/exp2_adv_aug_confusion.png) | ![Exp2 per-class AUC](results/plots/exp2_adv_aug_auc.png) | ![Exp2 training curves](results/plots/exp2_adv_aug_curves.png) |

The model reaches **AUC > 0.98** on visually distinctive classes (Edge-on galaxies, Round Smooth, Cigar-shaped Smooth). The hardest class is **Disturbed** — an inherently ambiguous morphology with few clean examples.

---

## 🔭 Dataset

**[Galaxy10 DECals](https://astronn.readthedocs.io/en/latest/galaxy10.html)** — 17,736 galaxy images at 256×256 RGB (g, r, z bands), labeled across 10 morphology classes by the [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo/) citizen-science project. Imaging comes from the DESI Legacy Imaging Surveys.

- **Source:** [Zenodo record 10845026](https://zenodo.org/records/10845026) (~2.7 GB HDF5)
- **Splits:** stratified 75% train / 15% validation / 10% test — every class appears in every split
- **Class imbalance** is handled with a `WeightedRandomSampler` (oversampling minority classes during training)

Download it with the included script:

```bash
python download_data.py
```

---

## 🧪 Approach: Three Experiments

Each experiment isolates a specific transfer-learning technique so its contribution is measurable. Full reasoning and failure-mode notes live in the docstrings of [`train.py`](train.py).

### Experiment 1 — Baseline
- **Freeze** the entire ResNet-18 backbone; train only a new classifier head.
- Basic augmentation (flip, rotation, mild color jitter), Adam, `StepLR`.
- **Goal:** establish a floor and gauge how far frozen ImageNet features get us. Since galaxies look nothing like ImageNet, this is expected to be weak — and it is (45%).

### Experiment 2 — Advanced Augmentation + Fine-Tuning ⭐
- **Unfreeze** the last residual blocks (94% of params) with **differential learning rates** (backbone 10× lower than head).
- Heavy, domain-appropriate augmentation: galaxies have 360° rotational symmetry and can be freely flipped, so aggressive rotation/flip/affine/blur is physically justified.
- `AdamW` + `CosineAnnealingLR` + label smoothing.
- **Result:** the big jump — 45% → 76%.

### Experiment 3 — Progressive Unfreezing + Mixup
- Start frozen, then **progressively unfreeze** deeper layers on a schedule (Howard & Ruder, 2018) to avoid catastrophic forgetting.
- `OneCycleLR` superconvergence + **Mixup** + **RandAugment** + **RandomErasing**.
- **Goal:** squeeze out maximum accuracy with the full transfer-learning toolkit.

---

## 🔍 Key Findings

**More sophisticated ≠ automatically better.** Experiment 3 — despite using the most advanced techniques — did **not** beat Experiment 2 (73.7% vs 76.4%). Two reasons:

1. **It was under-trained for its own recipe.** Progressive unfreezing means the deep layers only opened up at epochs 6/12/18, giving them far fewer effective fine-tuning epochs than Experiment 2 (which had them open from epoch 1). Heavy regularization (Mixup + RandAugment + RandomErasing) needs *more* training budget to pay off — 30 epochs wasn't enough.
2. **Mixup makes training accuracy misleading.** Because Mixup trains on *blended* images with soft labels, the reported training accuracy (~35%) looks alarming but is an artifact — validation accuracy (73%) is the real signal.

This is a genuine, documented result: the fanciest method is only worth it if you can afford the training budget it demands.

---

## 🛠 Engineering Highlights

Beyond the modeling, several real engineering problems were found and fixed:

- **75× faster data loading.** The source HDF5 file is chunked as `(555, 16, 16, 1)` with gzip compression — reconstructing one image touches ~768 scattered compressed chunks, so shuffled per-image reads were catastrophically slow (**~137 min/epoch**). Fixed by reading the whole array once contiguously into RAM, then splitting/shuffling in memory (**~1–2 min/epoch**).
- **Resume-from-epoch checkpointing.** Full training state (model, optimizer, scheduler, AMP scaler, early-stopping counters, history) is saved every epoch, so an interrupted run (e.g. a Colab timeout) continues from where it left off instead of restarting.
- **Progressive-unfreeze optimizer bug fix.** Newly unfrozen layers were flipping `requires_grad=True` but never being added to the optimizer's param groups — so they silently never trained. Fixed so Experiment 3 actually works as designed.
- **Augmentation pipeline fix.** `RandomErasing` was placed before `ToTensor()` (it operates on tensors, not PIL images), crashing Experiment 3 on its first batch. Reordered.
- **Best-model serving.** The web app loads whichever checkpoint has the highest recorded validation accuracy, so the strongest model is always served regardless of experiment number.

---

## 🖥 Interactive Web App

A polished Flask + vanilla-JS web app ("precision astronomical instrument" theme) for live inference:

- **Drag-and-drop** galaxy image upload with instant preview
- **Probability spectrum** across all 10 classes (emission-line visualization)
- **Model Performance** section with interactive experiment comparison and click-to-zoom training plots
- **Morphology Atlas** — reference cards for all 10 classes
- Auto-loads the best available checkpoint and reports its validation accuracy

```bash
python app.py
# → http://localhost:5000
```

---

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/ahmedashrafk13/image-classification.git
cd image-classification
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

> **GPU note:** `requirements.txt` installs the default PyTorch build. For an older NVIDIA driver, install a matching CUDA build first, e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`.

### 2. Download the dataset

```bash
python download_data.py     # ~2.7 GB from Zenodo
```

### 3. Train

```bash
python train.py                    # run all three experiments
python train.py --exp 2            # run only experiment 2
python train.py --epochs 50 --batch 64   # override defaults
python train.py --no-download      # skip download (data already present)
```

Checkpoints are written to `results/checkpoints/` and plots to `results/plots/`.

### 4. Launch the web app

```bash
python app.py
```

---

## ☁️ Running on Google Colab

Colab's free T4 GPU trains this comfortably. In a GPU notebook (`Runtime → Change runtime type → T4 GPU`):

```python
!git clone https://github.com/ahmedashrafk13/image-classification.git
%cd image-classification
!pip install -r requirements.txt
!python download_data.py
!python train.py --no-download
```

**Tip:** mount Google Drive and point `results/` at it so checkpoints survive disconnects — training auto-resumes from the last saved epoch:

```python
from google.colab import drive; drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/galaxynet-results/checkpoints
!rm -rf results && ln -s /content/drive/MyDrive/galaxynet-results results
```

---

## 📦 Pre-trained Weights

Pre-trained checkpoints for all three experiments are available on the **[Releases page](https://github.com/ahmedashrafk13/image-classification/releases)**.

Download and drop the `.pth` files into `results/checkpoints/`, then run `python app.py` — it automatically loads the best one (Experiment 2, 77.4% val accuracy).

| File | Experiment | Val Accuracy |
|---|---|:---:|
| `exp2_best.pth` | Advanced Augmentation ⭐ | 77.4% |
| `exp3_best.pth` | Progressive Unfreezing | 73.3% |
| `exp1_best.pth` | Baseline | 47.2% |

---

## 📁 Project Structure

```
image-classification/
├── train.py              # Entry point — runs the three experiments
├── download_data.py      # Fetches Galaxy10 DECals from Zenodo
├── app.py                # Flask inference web server
├── requirements.txt
├── src/
│   ├── dataset.py        # HDF5 loading, splits, augmentation, dataloaders
│   ├── model.py          # ResNet-18 builder + fine-tuning strategies
│   ├── trainer.py        # Training loop: AMP, Mixup, early stopping, resume
│   └── evaluate.py       # Metrics: accuracy, per-class AUC, confusion matrix
├── web/
│   ├── templates/index.html
│   └── static/{css,js}/  # Frontend
└── results/
    ├── checkpoints/      # Model weights (see Releases)
    └── plots/            # Training curves, confusion matrices, AUC charts
```

---

## 🌠 The 10 Morphology Classes

| # | Class | Description |
|:-:|---|---|
| 0 | Disturbed | Irregular structure from gravitational disturbance or tidal interaction |
| 1 | Merging | Two or more galaxies actively merging |
| 2 | Round Smooth | Elliptical galaxy with a round, featureless profile |
| 3 | In-between Round Smooth | Slightly elongated elliptical |
| 4 | Cigar-shaped Smooth | Highly elongated smooth galaxy |
| 5 | Barred Spiral | Spiral with a prominent stellar bar through the nucleus |
| 6 | Unbarred Tight Spiral | Spiral with tightly wound arms, no bar |
| 7 | Unbarred Loose Spiral | Spiral with loosely wound arms, no bar |
| 8 | Edge-on without Bulge | Thin edge-on disk, no central bulge |
| 9 | Edge-on with Bulge | Edge-on disk with a visible central bulge |

---

## 🧰 Tech Stack

**PyTorch** · **torchvision** (ResNet-18, transforms) · **scikit-learn** (stratified splits, metrics) · **h5py** (dataset I/O) · **NumPy** · **matplotlib** / **seaborn** (plots) · **Flask** (web app)

---

## 🙏 Acknowledgements

- **Dataset:** [Galaxy10 DECals](https://github.com/henrysky/Galaxy10) by Henry Leung & Jo Bovy, built on [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo/) labels and [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/) imaging.
- **Backbone:** ResNet-18 (He et al., 2015), ImageNet-pretrained via torchvision.
- **Progressive unfreezing:** Howard & Ruder, *Universal Language Model Fine-tuning* (2018).
