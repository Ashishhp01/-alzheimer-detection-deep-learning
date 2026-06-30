# 🧠 Alzheimer's Disease Detection using Ensemble Deep Learning

An end-to-end deep learning system for binary Alzheimer's disease classification from brain MRI scans, combining **MobileNetV2** and **EfficientNetB0** through a weighted ensemble strategy, deployed as a real-time Flask web application.

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?logo=tensorflow)
![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Overview

This project evaluates two lightweight CNN architectures for Alzheimer's detection across **two independent MRI datasets**, then combines their predictions using a confidence-weighted ensemble to produce a robust, deployable diagnostic screening tool.

| Model | Dataset | Images | Accuracy |
|---|---|---|---|
| **MobileNetV2** | LukeCheugh MRI (Kaggle) | ~5,350 | **94%** |
| **EfficientNetB0** | OASIS MRI (Washington University) | ~42,000 | **77%** |
| **Weighted Ensemble** | Both (combined inference) | — | **~85%** |

---

## ✨ Features

- 🔬 **Dual-model architecture** — Transfer learning with MobileNetV2 and EfficientNetB0
- ⚖️ **Weighted ensemble** — Confidence-proportional prediction fusion (0.6 / 0.4)
- 📊 **Cross-dataset evaluation** — Tested on both preprocessed and raw clinical MRI data
- 🌐 **Flask web application** — Drag-and-drop MRI upload with real-time inference
- 📈 **Per-model breakdown** — View individual model predictions alongside the ensemble result
- ⚡ **CPU-friendly** — No GPU required for inference

---

## 🗂️ Datasets

1. **[LukeCheugh MRI Dataset](https://www.kaggle.com/datasets/lukechugh/best-alzheimer-mri-dataset-99-accuracy)** — Preprocessed, clean MRI scans (2,700 Alzheimer / 2,650 Normal)
2. **[OASIS MRI Dataset](https://www.kaggle.com/datasets/ninadaithal/imagesoasis)** — Raw clinical MRI scans from Washington University (19,195 Alzheimer / 23,000 Normal)

> Two distinct MRI sources were intentionally used to evaluate model generalization across varying data quality and imaging conditions — a deliberate design choice to test robustness rather than relying on a single dataset.

---

## 🏗️ Architecture

```
                    ┌─────────────────────┐
                    │   MRI Image Upload   │
                    └──────────┬───────────┘
                               │
              ┌────────────────┴────────────────┐
              ▼                                  ▼
    ┌───────────────────┐            ┌────────────────────┐
    │   MobileNetV2      │            │   EfficientNetB0    │
    │  (rescale=1./255)  │            │ (preprocess_input)  │
    │   94% accuracy      │            │   77% accuracy       │
    └─────────┬───────────┘            └──────────┬──────────┘
              │                                    │
              │         Weighted Average           │
              └──────────────┬─────────────────────┘
                              ▼
                Score = (0.6 × MobileNetV2) +
                        (0.4 × EfficientNetB0)
                              │
                              ▼
                  ┌───────────────────────┐
                  │  Alzheimer / Normal    │
                  │   + Confidence %       │
                  └───────────────────────┘
```

---

## 🛠️ Tech Stack

- **Deep Learning:** TensorFlow, Keras
- **Web Framework:** Flask
- **Data Processing:** NumPy, Pillow, scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Frontend:** HTML5, CSS3, JavaScript

---

## 📁 Project Structure

```
Alzheimer_Project/
├── app.py                      # Flask web application
├── train_mri.py                 # MobileNetV2 training script
├── train_oasis.py               # EfficientNetB0 training script
├── ensemble.py                  # Ensemble testing script
├── requirements.txt
├── templates/
│   ├── index.html               # Upload & prediction UI
│   └── about.html                # Project documentation page
├── static/
│   └── uploads/                  # Uploaded images (runtime)
├── models/                       # Trained .h5 models (not included — see below)
└── data/                         # Datasets (not included — see below)
```

> **Note:** Model weights (`.h5`) and datasets are excluded from this repository due to GitHub's file size limits. See [Setup](#-setup--installation) below for download instructions.

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/Ashishhp01/-alzheimer-detection-deep-learning.git
cd -alzheimer-detection-deep-learning
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download datasets
- [LukeCheugh MRI Dataset](https://www.kaggle.com/datasets/lukechugh/best-alzheimer-mri-dataset-99-accuracy) → place in `data/MRI/`
- [OASIS MRI Dataset](https://www.kaggle.com/datasets/ninadaithal/imagesoasis) → place in `data/OASIS/`

Each folder should contain `Alzheimer/` and `Normal/` subfolders.

### 4. Train the models
```bash
python train_mri.py        # Trains MobileNetV2 on LukeCheugh dataset
python train_oasis.py      # Trains EfficientNetB0 on OASIS dataset
```

### 5. Test the ensemble
```bash
python ensemble.py
```

### 6. Run the web application
```bash
python app.py
```
Open your browser at `http://localhost:5000`

---

## 📊 Results

### Classification Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| MobileNetV2 (LukeCheugh) | 94.0% | 94.0% | 94.0% | 94.0% |
| EfficientNetB0 (OASIS) | 77.0% | 82.0% | 74.0% | 78.0% |
| **Weighted Ensemble** | **~85.0%** | **~85.0%** | **~85.0%** | **~85.0%** |

### Key Insight
The performance gap between models reflects **dataset difficulty**, not architectural weakness — EfficientNetB0 achieving 77% on raw, unprocessed clinical scans (OASIS) demonstrates meaningful learning capability despite significantly more challenging input data than the preprocessed LukeCheugh dataset used for MobileNetV2.

---

## 🧪 Key Technical Findings

- **Preprocessing mismatch causes model collapse:** Using `rescale=1./255` on EfficientNetB0 (which expects `preprocess_input()` normalization) caused complete prediction collapse (std < 0.005). Switching to the correct model-specific preprocessing resolved this entirely.
- **Frozen base layers improve CPU stability:** Fine-tuning deeper layers of EfficientNetB0 on CPU-only hardware introduced BatchNormalization instability; keeping the base fully frozen produced stable, reproducible results.
- **Grayscale handling:** OASIS MRI scans are single-channel; explicit `color_mode="rgb"` conversion was required for compatibility with both 3-channel pretrained models.

---

## 🚀 Future Improvements

- [ ] GPU-accelerated fine-tuning for improved EfficientNetB0 accuracy
- [ ] Grad-CAM visualization for model interpretability
- [ ] Multi-class staging (Mild/Moderate/Severe) instead of binary classification
- [ ] Expanded dataset diversity for improved generalization

---

## ⚠️ Disclaimer

This project is developed for **academic and research purposes only** as part of a final year project. It is **NOT intended for clinical diagnosis or medical use**. Always consult a qualified medical professional for Alzheimer's diagnosis and treatment.

---

## 👥 Authors

- Bishakha Gupta
- Ashish Pundir
- Sejal Rawat
- Vishal Anand

Department of Computer Science & Engineering, Graphic Era Hill University, Dehradun

---

## 📄 License

This project is licensed under the MIT License.
