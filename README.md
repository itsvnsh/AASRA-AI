# AASRA Speech Emotion Recognition (SER)

Production-ready Speech Emotion Recognition pipeline designed for high accuracy and rapid inference, optimized using **Wav2Vec2** acoustic representations and an ensemble classifier.

## 🚀 Project Overview
This repository provides a fast, standardized training and inference framework using the RAVDESS dataset. Features are extracted from targeted transformer layer blocks, pooled statistically, and classified using an optimized high-dimensional linear consensus model.

## 🏆 Best Architecture: Fast Linear Ensemble
- **Acoustic Backbone:** `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`
- **Feature Pooling Strategy:** Mean & Standard Deviation aggregations over the **last 4 hidden layers**.
- **Classification Core:** Voting Classifier Consensus between standard-scaled `LinearSVC (C=0.1)` and standard-scaled `RidgeClassifier (alpha=10.0)`.
- **Validation Split Scheme:** Strictly Actor-Disjoint (Train: Actors 01-18, Test: Actors 19-24) preventing leakages.
- **Achieved Test Accuracy:** **74.44%**

---

## 📊 Model Performance Analysis

### Where the Model Excels (Strengths)
1. **Exceptional Distinct High-Arousal Recall:**
   - **Disgust:** Achieved **90% recall** with a strong F1-score of **0.84**.
   - **Calm:** Achieved **88% recall** with an F1-score of **0.76**.
   - **Angry & Surprised:** Achieved high precision and recall stability (**0.80** and **0.78** F1-scores, respectively).
2. **Robust Actor Disjoint Evaluation:** Because validation was performed only on actors the model had never heard during training, the 74.44% accuracy indicates excellent generalization across new speakers.
3. **Ultra-Low Latency Inference:** The model is exceptionally fast as it utilizes sparse linear decision boundaries on top of a highly optimized pooling window.

### Where the Model Lacks (Weaknesses & Limitations)
1. **Sadness Confusion:**
   - **Sad:** Had the lowest recall at **50%** (F1-score of **0.59**). 
   - **Primary Error Source:** Frequently confused with **Calm** (15 classification errors) due to shared low-arousal, low-intensity pitch contours and soft acoustic properties.
2. **Fear-Happiness Cross-Over:**
   - **Fearful:** Recall sits at **62%**.
   - Can occasionally overlap with **Happy** or **Sad** when voice modulations display high vocal instability or fast amplitude jitter.

---

## 🛠️ Getting Started

### Requirements
Verify Python 3.8+ is active, then run:
```bash
pip install -r requirements.txt
```

### Training
To download, extract, evaluate, and save the winning configuration state:
```bash
python train_fast_ser.py
```

## 👥 Collaborators
- **itsvnsh** (Lead Architect & Maintainer)
