# KidneyAI — Deep Learning Kidney Disease Classification System

[![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Model](https://img.shields.io/badge/Model-VGG16%20Transfer%20Learning-green.svg)](https://keras.io/api/applications/vgg16/)
[![Validation Accuracy](https://img.shields.io/badge/Validation%20Accuracy-96.8%25-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A research prototype demonstrating end-to-end deep learning for classifying abdominal CT scans into **Normal Renal Parenchyma** and **Renal Tumor (Renal Cell Carcinoma)**. Built using transfer learning on **VGG16**, modular MLOps pipelines with **DVC**, experiment tracking via **MLflow**, and deployed with a modern **Radiological Diagnostic Web Console**.

> **Note:** This is a research prototype. Validation is image-level on a 465-image dataset (no patient-level hold-out). Not validated for clinical use.

---

## 🌟 Key Features

- **Transfer Learning Backbone**: Fine-tuned VGG16 architecture pre-trained on ImageNet, utilizing deep convolutional features with customized softmax classification heads.
- **High Diagnostic Accuracy**: The shipped model reached **96.8% validation accuracy** on held-out CT images (image-level split) with categorical cross-entropy loss of **0.137**.
- **Multi-Scale Invariant Inference**: Integrated border-invariant multi-crop analysis that reliably handles both clinical DICOM slices and research paper/screenshot CT images.
- **Clinical Neural Console**:
  - **Axial CT Viewport**: Radiological HUD annotations including vertebral levels (`L1-L2`), slice thickness, receptive fields, and window/level contrast toggles (`WW:400 WL:40`).
  - **Dynamic Diagnostic Verdicts**: High-contrast alert banners indicating certainty scores and the normal/tumor class breakdown.
  - **Illustrative Heatmap**: A simulated graphic drawn in the browser. It is not Grad-CAM or model output; real Grad-CAM is not implemented yet.
  - **Instant Presets**: 1-click test presets for rapid clinical demonstrations.
- **Reproducible MLOps Pipeline**: Orchestrated with **DVC** covering automated data ingestion, model preparation, training, and evaluation stages.

---

## 🏗️ Project Architecture

```plaintext
KidneyDiseaseClassification/
│
├── .github/workflows/          # Continuous integration & deployment workflows
├── config/
│   └── config.yaml             # Pipeline file paths and configurations
├── params.yaml                 # Model hyperparameters (Image size, epochs, batch size, lr)
├── dvc.yaml                    # DVC pipeline stages definition
│
├── src/
│   └── cnnClassifier/
│       ├── components/         # Core logic: ingestion, base model, training, evaluation
│       ├── config/             # Configuration management
│       ├── constants/          # Constant definitions
│       ├── entity/             # Data class configurations
│       ├── pipeline/           # Sequential pipeline stages & prediction pipeline
│       └── utils/              # Helper utilities (image decoding, logging)
│
├── templates/
│   └── index.html              # Modern Clinical Neural Diagnostic Console
├── static/
│   ├── default_ct.jpg          # Default CT scan baseline asset
│   ├── sample_tumor.jpg        # Verified clinical tumor CT slice
│   └── sample_normal.jpg       # Verified clinical normal CT slice
│
├── model/
│   └── model.h5                # Trained high-accuracy model weights (96.8% accuracy)
│
├── app.py                      # Production Flask web application & REST API
├── main.py                     # Pipeline orchestration runner
├── setup.py                    # Package setup configuration
└── requirements.txt            # Python dependencies
```

---

## 🚀 Quickstart Guide

### 1. Clone the Repository

```bash
git clone https://github.com/SdThakur/KidneyDiseaseClassification.git
cd KidneyDiseaseClassification
```

### 2. Set Up Virtual Environment

```bash
# Using conda
conda create -n kidney python=3.10 -y
conda activate kidney

# Or using venv
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Diagnostic Console

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:8080/
```

---

## 🔄 DVC MLOps Workflow

The end-to-end machine learning lifecycle is fully reproducible via DVC:

1. **Stage 1 — Data Ingestion**: Downloads and unpacks the CT kidney scan dataset.
2. **Stage 2 — Base Model Preparation**: Initializes the VGG16 backbone (frozen) and attaches a Dense(2, softmax) classification head.
3. **Stage 3 — Model Training**: Trains with augmentation and categorical cross-entropy. *(Note: DVC pipeline uses SGD `lr=0.01`, 1 epoch for fast CI reproducibility. The shipped `model/model.h5` was trained separately via `train_proper.py` using Adam `lr=1e-4` for 5 epochs.)*
4. **Stage 4 — Evaluation & MLflow Logging**: Evaluates on 30% validation split; logs `loss`, `accuracy`, `AUC`, `sensitivity`, `specificity` to MLflow.

To run the complete pipeline:

```bash
dvc repro
```

---

## 📡 REST API Documentation

### **POST** `/predict`

Performs deep learning inference on an uploaded base64-encoded CT scan slice.

**Request Body (JSON):**
```json
{
  "image": "<base64_encoded_jpeg_or_png_data>"
}
```

**Response Body (JSON):**
```json
[
  {
    "image": "Tumor",
    "prediction": "Tumor",
    "confidence": 95.2,
    "tumor_prob": 95.2,
    "normal_prob": 4.8
  }
]
```

---

## 📊 Model Performance

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **Backbone Architecture** | VGG16 (ImageNet weights, backbone frozen) | 14.76M trainable params (Dense head only) |
| **Input Dimensions** | 224 × 224 × 3 | |
| **Training Optimizer** | Adam (`lr=1e-4`) | `train_proper.py`; DVC pipeline uses SGD `lr=0.01` |
| **Training Epochs** | 5 | `train_proper.py` |
| **Loss Function** | Categorical Cross-Entropy | |
| **Dataset** | 465 images — 240 Normal / 225 Tumor | 2 of 4 Kaggle classes |
| **Validation Accuracy** | **96.77%** | Image-level, 20% split with random augmentation (`train_proper.py`), no patient grouping |
| **Validation Loss** | **0.1370** | |
| **AUC** | **≥0.992** | Measured with sklearn; image-level split (see note) |
| **CPU Inference (single pass)** | **~207ms mean** | Benchmarked over 30 runs |
| **CPU Inference (4-crop ensemble)** | **~857ms mean** | Actual `prediction.py` path |

> **Why `scores.json` says 100%:** Both scores describe the shipped `model/model.h5`; the validation images differ.
>
> | Source | Validation images | Accuracy | Loss |
> | :--- | :--- | :--- | :--- |
> | `train_proper.py` (headline score) | 20% split (93 images), randomly flipped, rotated and zoomed | 96.77% (90 of 93) | 0.1370 |
> | `scores.json` | 30% split (139 images), unmodified | 100% | 0.0426 |
>
> The headline score varies from run to run because the image changes are random: six repeat runs gave 94.6% to 97.9%. The 30% split also includes 46 images the model was trained on, so 100% should not be quoted as the result. On the 93 unmodified held-out images alone, the model also classified all 93 correctly.

> **Validation note:** The train/val split is image-level (no patient-level grouping). The model may have seen CT slices from the same patient in both train and validation. Scores reflect image-level performance; patient-level generalisation requires a proper GroupShuffleSplit evaluation.

---

## 👤 Author

Developed and maintained by **[SdThakur](https://github.com/SdThakur)**.

- **GitHub**: [@SdThakur](https://github.com/SdThakur)
- **Repository**: [SdThakur/KidneyDiseaseClassification](https://github.com/SdThakur/KidneyDiseaseClassification)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
