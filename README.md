# 🧠 Explainable Multi-Stage Alzheimer's Disease Detection

An AI-powered web application for **multi-stage Alzheimer's disease detection** from brain MRI scans using a **Hybrid CNN-Transformer** architecture with **Grad-CAM** explainability.

This project combines deep learning and Explainable AI (XAI) to classify MRI images into four Alzheimer's disease stages while providing visual explanations that highlight the regions influencing the model's predictions. The approach is based on our IEEE-published research. :contentReference[oaicite:1]{index=1}

---

## 📖 About the Project

Early diagnosis of Alzheimer's disease is essential for improving patient care and treatment planning. This project proposes a lightweight hybrid deep learning architecture that combines:

- EfficientNet-B0 for local feature extraction
- Transformer Encoder for global context learning
- Grad-CAM for model interpretability

The application allows users to upload an MRI scan and receive:
- Predicted Alzheimer's stage
- Prediction confidence
- Grad-CAM visualization
- User-friendly web interface

---

## ✨ Features

- ✅ Multi-class Alzheimer's disease classification
- ✅ Hybrid CNN + Transformer architecture
- ✅ Explainable AI using Grad-CAM
- ✅ MRI image upload through Flask web application
- ✅ Interactive prediction interface
- ✅ Lightweight and efficient model

---

## 🧠 Disease Classes

The model classifies MRI scans into four stages:

- Non-Demented
- Very Mild Demented
- Mild Demented
- Moderate Demented

---

## 🏗 Model Architecture

MRI Image
↓
EfficientNet-B0
↓
Feature Projection
↓
Transformer Encoder
↓
Classification Head
↓
Disease Prediction
↓
Grad-CAM Visualization

---

## 📊 Performance

| Metric | Score |
|---------|-------|
| Accuracy | **99.84%** |
| Precision | **99.84%** |
| Recall | **99.86%** |
| F1-Score | **99.85%** |

These results are reported in our IEEE publication using a dataset of 33,522 MRI images. :contentReference[oaicite:2]{index=2}

---

## 🛠 Tech Stack

### Programming Language
- Python

### Deep Learning
- TensorFlow / Keras
- EfficientNet-B0
- Transformer Encoder

### Explainable AI
- Grad-CAM

### Web Framework
- Flask

### Libraries
- NumPy
- OpenCV
- Pillow
- Matplotlib
- Scikit-learn

---

## 📂 Project Structure

```
alzhemiers/
│── app.py
│── requirements.txt
│── Hybrid_KF_pynb.ipynb
│── model/
│── static/
│── templates/
│── utils/
│── reports/
└── README.md
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Move into the project

```bash
cd YOUR_REPOSITORY
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open in browser

```
http://127.0.0.1:5000
```

---

## 📸 Application

Upload an MRI image through the web interface to:

- Predict Alzheimer's stage
- View prediction confidence
- Generate Grad-CAM visualization

---

## 📄 Research Publication

**Title**

> Explainable Multi-Stage Alzheimer's Disease Detection: A Hybrid CNN-Transformer Framework with Grad-CAM Interpretability :contentReference[oaicite:3]{index=3}

Published in IEEE Conference Proceedings.

---

## 👥 Authors

- Ch. Devi Prasad
- K. Swaroopa
- E. Ram Kumar
- P. Kumarsai
- P. Bhanu Prasad
- Snehith Reddy :contentReference[oaicite:4]{index=4}

---

## 📜 License

This project is intended for educational and research purposes.

---

## ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.

---

## 📧 Contact

**Ch. Devi Prasad**

GitHub: https://github.com/deviprasadchebodula

Email: deviprasadchebodula@gmail.com
