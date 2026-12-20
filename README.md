# Enhanced Malaria Blood Smear Classification

Classifying microscopic blood smear cell images as **Parasitized** or **Uninfected** using deep feature extraction (EfficientNetB3), image enhancement and an SVM classifier, served through a Streamlit web app.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
<!-- 
<p align="center">
  <img src="assets/screenshots/app_home.png" alt="App screenshot" width="700">
</p> -->

## Overview

Malaria is usually diagnosed by manual microscopy, which is slow and depends on trained experts. This project builds a hybrid deep learning + machine learning pipeline that classifies a single red blood cell image and returns a prediction with a confidence score.

**Author:** Mohammad Aman Khan

## How it works

<p align="center">
  <img src="assets/architecture.png" alt="Pipeline architecture" width="800">
</p>

1. **Input** a blood smear cell image (JPG, JPEG or PNG), resized to 224×224.
2. **Enhancement:** contrast enhancement of the image. In the code this is implemented with CLAHE on the L channel of the LAB colour space (OpenCV). The function is named `apply_bbhe` for the BBHE-style enhancement used in the project.
3. **Feature extraction:** a pretrained **EfficientNetB3** (ImageNet weights, global average pooling) extracts a 1536-dimensional vector from the original image and another from the enhanced image.
4. **Feature fusion:** the two vectors are concatenated into one **3072-dimensional** vector.
5. **Scaling:** features are standardised with a saved `StandardScaler`.
6. **Classification:** an **SVM with an RBF kernel** predicts Parasitized or Uninfected, with a confidence score.
7. **Deployment:** the pipeline runs in a Streamlit app that can be containerised with Docker.

## Dataset

- **Source:** NIH Malaria Cell Images dataset (hosted on Kaggle)
- **Images:** 27,558 total, 13,779 Parasitized and 13,779 Uninfected (balanced)
- **Split:** 80% training / 20% testing, stratified, `random_state=42`
- **Input size:** 224×224×3 (RGB)

<p align="center">
  <img src="assets/dataset_samples.png" alt="Parasitized and uninfected cell samples" width="500">
</p>

## Results

The table below shows the results reported in the project report on the 20% test set (5,512 images) for the three models that were compared. The proposed model (Model-1) there used BBHE enhancement, EfficientNetB3 feature fusion and MPA feature optimisation before the SVM.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Model-1: BBHE + EfficientNetB3 + SVM (proposed)** | **98.49%** | **98.83%** | **98.15%** | **98.49%** | **99.80%** |
| Model-2: DenseNet-121 (end-to-end) | 97.37% | 96.36% | 97.88% | 97.11% | 98.90% |
| Model-3: EfficientNetB3 (end-to-end) | 97.84% | 97.54% | 98.05% | 97.87% | 99.19% |

**Confusion matrix of Model-1**

| | Predicted Uninfected | Predicted Parasitized |
|---|---|---|
| **Actual Uninfected** | 2708 | 48 |
| **Actual Parasitized** | 41 | 2715 |

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix" width="420">
  <img src="assets/roc_curve.png" alt="ROC curve" width="420">
</p>

## Tech stack

Python · TensorFlow / Keras · EfficientNetB3 · OpenCV · Scikit-learn (SVM, StandardScaler) · NumPy · Pillow · Joblib · Streamlit · Docker

## Run locally

```bash
git clone https://github.com/mak-1007/Enhanced-Malaria-Classification.git
cd Enhanced-Malaria-Classification
pip install -r requirements.txt
streamlit run app.py
```

## Run with Docker

```bash
docker build -t malaria-classifier .
docker run -p 8501:8501 malaria-classifier
```

## Repository structure

```
Enhanced-Malaria-Classification/
├── app.py                # Streamlit app: enhancement, feature extraction, prediction
├── svm_rbf_model.pkl     # Trained SVM (RBF kernel)
├── scaler.pkl            # Fitted StandardScaler
├── requirements.txt
├── Dockerfile
└── assets/               # Screenshots and figures used in this README
```

## Limitations and future work

- Classifies single, pre-cropped cell images, not full blood smear slides.
- Planned: Marine Predator Algorithm (MPA) feature optimisation and kernel comparison, which are part of the research version of this work.
- Planned: Grad-CAM explainability to show which cell regions drive a prediction.
- Planned: comparison with more backbones (ResNet50, EfficientNetB0) and a mobile-friendly deployment.
- Planned: extend to other blood-related conditions.

## Disclaimer

This project is for academic and research purposes only. It classifies individual blood smear cell images as Parasitized or Uninfected, but it is not clinically validated and may make incorrect predictions. It must not be used for diagnosis or medical decisions. For malaria testing, consult a qualified healthcare professional.