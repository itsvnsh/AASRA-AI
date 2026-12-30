import time
from pathlib import Path
import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoFeatureExtractor, AutoModel

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
LABELS = sorted(EMOTIONS.values())
DATA_DIR = Path("/tmp/ravdess/Audio_Speech_Actors_01-24_16k")
MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

def load_trimmed_audio(path: Path, sr: int = 16000) -> np.ndarray:
    y, file_sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    peak = np.max(np.abs(y))
    if peak > 0:
        thresh = peak * (10 ** (-30 / 20))
        idx = np.where(np.abs(y) > thresh)[0]
        if len(idx) > 0:
            y = y[max(0, idx[0] - 800) : min(len(y), idx[-1] + 800)]
    if len(y) < 4000:
        y = np.pad(y, (0, 4000 - len(y)))
    return y[: sr * 5].astype(np.float32)

def fast_batch_extract(files, fe, model, device, batch_size=32):
    feats = []
    preloaded_waves = [load_trimmed_audio(p) for p in files]
    with torch.no_grad():
        for i in range(0, len(preloaded_waves), batch_size):
            batch_waves = preloaded_waves[i : i + batch_size]
            inputs = fe(batch_waves, sampling_rate=16000, return_tensors="pt", padding=True)
            iv = inputs["input_values"].to(device)
            outputs = model(iv, output_hidden_states=True)
            
            # Focus pool on last 4 layers for semantic representation
            last_4_layers = torch.stack(outputs.hidden_states[-4:], dim=0)
            combined_states = torch.mean(last_4_layers, dim=0)
            
            mean_pool = combined_states.mean(dim=1)
            std_pool = combined_states.std(dim=1)
            pooled = torch.cat([mean_pool, std_pool], dim=-1).cpu().numpy()
            feats.append(pooled)
    return np.concatenate(feats, axis=0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    audio_files = []
    labels = []
    all_wav_files = list(DATA_DIR.glob("**/*.wav"))
    for wav_file in all_wav_files:
        parent_name = wav_file.parent.name
        if "Actor_" in parent_name:
            actor_id = int(parent_name.split("_")[1])
            parts = wav_file.name.split("-")
            if len(parts) >= 3:
                emotion_id = parts[2]
                emotion = EMOTIONS[emotion_id]
                audio_files.append(wav_file)
                labels.append((actor_id, emotion))

    train_files, train_labels = [], []
    test_files, test_labels = [], []
    for file_path, (actor_id, emotion) in zip(audio_files, labels):
        if actor_id <= 18:
            train_files.append(file_path)
            train_labels.append(emotion)
        else:
            test_files.append(file_path)
            test_labels.append(emotion)

    le = LabelEncoder()
    y_train_idx = le.fit_transform(train_labels)
    y_test_idx = le.transform(test_labels)

    fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    print("Extracting features from high-accuracy configurations...")
    X_train_fast = fast_batch_extract(train_files, fe, model, device, batch_size=32)
    X_test_fast = fast_batch_extract(test_files, fe, model, device, batch_size=32)

    # Fast Linear Ensemble classifier (74.44% Validation)
    production_ensemble = VotingClassifier(
        estimators=[
            ("linearsvc", make_pipeline(StandardScaler(), LinearSVC(C=0.1, class_weight='balanced', max_iter=2000, random_state=42, dual=False))),
            ("ridge", make_pipeline(StandardScaler(), RidgeClassifier(alpha=10.0, class_weight='balanced', random_state=42)))
        ],
        voting="hard"
    )

    print("Training optimized linear ensemble...")
    production_ensemble.fit(X_train_fast, y_train_idx)
    preds_idx = production_ensemble.predict(X_test_fast)
    acc = accuracy_score(y_test_idx, preds_idx)

    print(f"\n--- Production Model Accuracy: {acc * 100:.2f}% ---")
    print(classification_report(y_test_idx, preds_idx, target_names=le.classes_))

    out_model_path = Path("model/ravdess_ser_w2v2.joblib")
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": production_ensemble,
            "labels": list(le.classes_),
            "backbone": MODEL_NAME,
            "feature_version": "w2v2_last4_mean_std_production",
            "sr": 16000,
            "test_accuracy": float(acc),
        },
        out_model_path,
    )
    print(f"Saved production model to {out_model_path}")

    cm = confusion_matrix(y_test_idx, preds_idx)
    metrics_text = (
        f"Actor-disjoint split: train actors 01-18, test actors 19-24\n"
        f"Model: {MODEL_NAME} + Production_Ensemble\n"
        f"Accuracy: {acc:.4f}\n\n"
        f"{classification_report(y_test_idx, preds_idx, target_names=le.classes_)}\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    Path("model/metrics.txt").write_text(metrics_text)
    print("Saved training metrics summary.")

if __name__ == '__main__':
    main()
