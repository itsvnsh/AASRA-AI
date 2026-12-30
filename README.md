# AASRA-AI — Vocal Emotion Recognition System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/Framework-FastAPI-009688)
![Model](https://img.shields.io/badge/Model-Wav2Vec2-orange)
![Dataset](https://img.shields.io/badge/Dataset-RAVDESS-purple)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-75.83%25-success)
![Project](https://img.shields.io/badge/Project-Collaborative-blue)
![Status](https://img.shields.io/badge/Version-Functional%20v5-brightgreen)

**AASRA-AI** is an AI-powered vocal emotion recognition project designed to analyze speech audio and identify vocal expressions using machine learning and deep learning techniques.

Functional v5 retains the interface and modules from v4 while replacing the primary microphone prediction system with a RAVDESS dataset-trained vocal-expression classifier.

The system uses pretrained Wav2Vec2 representations and a balanced Logistic Regression classifier to recognize eight different vocal-expression categories.

---

## Features

- **Vocal Emotion Recognition:** Identifies emotional expressions from speech audio.
- **Eight Emotion Categories:** Recognizes neutral, calm, happy, sad, angry, fearful, disgust, and surprised.
- **Wav2Vec2 Feature Extraction:** Uses pretrained speech representations for extracting meaningful audio features.
- **Dataset-Trained Classifier:** Uses RAVDESS speech recordings for model training and evaluation.
- **Actor-Disjoint Evaluation:** Evaluates generalization using separate training and testing actors.
- **FastAPI Backend:** Provides the application backend.
- **Existing Interface:** Retains the interface and modules developed in Functional v4.

## Supported Emotion Categories

| Emotion | Description |
|---|---|
| Neutral | Emotionally neutral vocal expression |
| Calm | Calm vocal expression |
| Happy | Positive or joyful vocal expression |
| Sad | Sad vocal expression |
| Angry | Angry vocal expression |
| Fearful | Fearful vocal expression |
| Disgust | Disgusted vocal expression |
| Surprised | Surprised vocal expression |

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Speech Representation | Wav2Vec2 |
| Pretrained Model | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` |
| Feature Extraction | Hidden-state embeddings |
| Classifier | Logistic Regression |
| Feature Scaling | StandardScaler |
| Dataset | RAVDESS |
| Model Evaluation | Actor-disjoint validation |

## Model Architecture

The primary vocal-expression recognition pipeline consists of the following stages:

1. **Audio Input:** Speech audio is supplied to the application.
2. **Preprocessing:** Audio is processed at a 16 kHz sampling rate.
3. **Feature Extraction:** A pretrained Wav2Vec2 model extracts representations from the audio.
4. **Embedding Generation:** The mean and standard deviation of the last four hidden states are combined to generate a 4096-dimensional feature vector.
5. **Feature Scaling:** Extracted embeddings are scaled before classification.
6. **Emotion Classification:** A balanced Logistic Regression classifier predicts one of the eight emotion categories.

### Classifier Configuration

- Algorithm: Logistic Regression
- Regularization: `C = 0.02`
- Class balancing: Enabled
- Feature scaling: StandardScaler
- Feature dimensions: 4096

## Dataset

The model is trained using the **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)** dataset.

RAVDESS contains acted emotional speech recordings designed for research in speech and emotion recognition.

### Dataset Configuration

| Parameter | Value |
|---|---|
| Dataset | RAVDESS |
| Audio Sampling Rate | 16 kHz |
| Number of Classes | 8 |
| Training Actors | 01–18 |
| Testing Actors | 19–24 |
| Training Samples | 1,080 |
| Testing Samples | 360 |
| Total Evaluated Samples | 1,440 |

### Actor-Disjoint Evaluation

To evaluate the model's ability to generalize across different speakers, an actor-disjoint split is used.

- Training: Actors 01–18
- Testing: Actors 19–24

No actors from the testing set are included in the training set.

This approach provides a more meaningful evaluation of speaker-independent performance than randomly splitting individual audio recordings.

## Model Performance

<details>
<summary><strong>Evaluation Results</strong></summary>

| Metric | Result |
|---|---:|
| Test Accuracy | **75.83%** |
| Training Samples | 1,080 |
| Testing Samples | 360 |
| Emotion Classes | 8 |
| Evaluation Method | Actor-disjoint |

Detailed classification metrics, including precision, recall, F1-score, and confusion matrix information, are available in:

`model/metrics.txt`

</details>

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/itsvnsh/AASRA-AI.git
cd AASRA-AI
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

### 3. Activate the Environment

For macOS/Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
uvicorn app:app --reload --reload-exclude '.venv/*'
```

The FastAPI application should be accessible at:

- Application: http://127.0.0.1:8000
- API Documentation: http://127.0.0.1:8000/docs

## Model Training

The classifier can be trained using the provided training script:

```bash
python train_fast_ser.py
```

The training pipeline uses the RAVDESS dataset, extracts Wav2Vec2 embeddings, scales the features, and trains a balanced Logistic Regression classifier.

Evaluation results are documented in:

```text
model/metrics.txt
```

## Project Structure

```text
AASRA-AI/
│
├── app.py
├── requirements.txt
├── train_fast_ser.py
│
├── model/
│   └── metrics.txt
│
└── README.md
```

*The structure above highlights the main files documented for Functional v5. Other interface, module, and model files are retained as part of the existing project.*

## Research Limitations and Responsible Use

AASRA-AI is a research and hackathon project focused on vocal-expression classification.

Important limitations:

- The classifier is trained on acted English speech recordings.
- RAVDESS does not represent every real-world speaking environment.
- Test accuracy should not be interpreted as performance on unseen languages or populations.
- Vocal expressions do not necessarily represent a person's actual emotional or psychological state.
- The system is not a clinical diagnostic tool.
- It is not a validated distress detection or mental-health assessment system.

The reported 75.83% accuracy applies specifically to the actor-disjoint RAVDESS evaluation described above. It should not be generalized to Indian or multilingual populations.

## Collaboration

AASRA-AI is a collaborative project developed through teamwork and shared contributions.

The project uses GitHub for version control and collaborative development.

## Future Improvements

Potential areas for further development include:

- Evaluation on multilingual speech datasets.
- Testing under real-world background noise.
- Improving generalization across speakers.
- Exploring alternative speech representation models.
- Expanding evaluation across different recording conditions.

## Acknowledgements

- **RAVDESS:** Ryerson Audio-Visual Database of Emotional Speech and Song.
- **Hugging Face:** For pretrained Wav2Vec2 model availability.
- **audeering:** For the pretrained Wav2Vec2 emotion representation model.

## License

Please refer to the repository's LICENSE file for licensing information.

---

**AASRA-AI — Advancing AI-powered vocal expression recognition through collaborative research and development.**
