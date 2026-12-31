# AASRA-AI — Speech Emotion Recognition (SER)

FastAPI web application and training pipeline for vocal-expression analysis using **Wav2Vec2** acoustic representations and a `LogisticRegression` classifier trained on the RAVDESS dataset.

> **Disclaimer:** This is a research/demo prototype for vocal-expression classification, not a clinical diagnosis or validated distress assessment.

---

## Architecture

- **Acoustic Backbone:** `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`
- **Feature Pooling:** Masked `mean` and `std` pooling over the average of the last 4 hidden layers concatenated with the final hidden layer (4096-dim feature vector, 16 kHz mono audio trimmed at -30 dB and capped at 5 s).
- **Classifier:** `StandardScaler` + `LogisticRegression(C=0.02, class_weight="balanced")`
- **Validation Split:** Strictly actor-disjoint (Train: Actors `01–18`, Test: Actors `19–24`, 360 test utterances)
- **Actor-Disjoint Test Accuracy:** **75.83%** (Macro F1: `0.761`, Weighted F1: `0.756`)

---

## Model Performance

### Where It Is Best (Strengths)
- **High-Recall & High-F1 Emotions:**
  - **Disgust:** `93.8%` recall, `0.865` F1-score (`45/48` correct).
  - **Calm:** `89.6%` recall, `0.741` F1-score (`43/48` correct).
  - **Surprised:** `85.4%` recall, `0.788` F1-score (`41/48` correct).
  - **Neutral:** `90.5%` precision, `79.2%` recall, `0.844` F1-score (`19/24` correct).
- **High-Precision Angry Detection:** **Angry** achieves `91.4%` precision (`0.771` F1-score).
- **Cross-Speaker Generalization:** Evaluated on completely unseen speakers (Actors `19–24`), confirming the embeddings generalize beyond speaker identity.
- **Fast Inference:** Frozen Wav2Vec2 feature extraction paired with a lightweight linear head (`model/ravdess_ser_w2v2.joblib`) runs with low latency and supports calibrated class probabilities.

### Where It Is Worst (Weaknesses & Limitations)
- **Sad vs. Calm Confusion:** **Sad** has the lowest performance at `54.2%` recall (`0.591` F1-score); `17` of `48` sad samples are misclassified as **Calm** due to shared low-arousal, soft acoustic energy.
- **Angry & Happy Overlap with Surprised:** **Angry** (`66.7%` recall) and **Happy** (`68.8%` recall) each have `7` samples misclassified as **Surprised** when pitch and energy spike.
- **Dataset Domain Gap:** Trained solely on RAVDESS acted North American English speech, which limits accuracy on spontaneous, conversational, noisy, or non-English audio.

---

## Future Improvements
- **Separate Low-Arousal States:** Combine Wav2Vec2 embeddings with explicit prosodic features (F0/pitch contour, jitter, shimmer, speaking rate) or focal/class-weighted loss to reduce Sad-vs-Calm confusion.
- **End-to-End Fine-Tuning / LoRA:** Unfreeze top transformer layers or apply LoRA adapters instead of relying solely on frozen feature pooling.
- **Cross-Dataset & Multilingual Training:** Incorporate additional corpora (e.g., CREMA-D, IEMOCAP, MSP-Podcast, and multilingual speech) plus noise/reverb augmentation for real-world microphone robustness.
- **Personalized Calibration:** Blend model probabilities with the user's personal acoustic baseline already tracked in `/api/baseline`.

---

## Getting Started

### Requirements
Python 3.13 (or 3.10+) and `ffmpeg` installed on the system:
```bash
pip install -r requirements.txt
```

### Run the API & Web App
```bash
uvicorn app:app --host 0.0.0.0 --port 10000
```

### Retrain the Model
Place the RAVDESS 16 kHz speech dataset at `/tmp/ravdess/Audio_Speech_Actors_01-24_16k` and run:
```bash
python train_fast_ser.py
```
This exports `model/ravdess_ser_w2v2.joblib` and updates `model/metrics.txt`.

---

## Collaborations

Contributions, issue reports, and pull requests are welcome!
- **Lead Maintainer:** [itsvnsh](https://github.com/itsvnsh)
- **How to Collaborate:**
  1. Fork the repository and create a feature branch (`git checkout -b feature/your-improvement`).
  2. Keep evaluation strictly actor-disjoint when benchmarking SER changes and update `model/metrics.txt` with full classification reports.
  3. Open a Pull Request describing your changes, evaluation metrics, and any new dependencies.
