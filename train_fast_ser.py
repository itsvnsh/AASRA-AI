from pathlib import Path
import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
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
DATA_DIR = Path("/tmp/ravdess/Audio_Speech_Actors_01-24_16k")
MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


def load_trimmed_audio(path: Path, sr: int = 16000) -> np.ndarray:
    """Load mono audio resampled to 16 kHz, trimmed at -30 dB, and capped at 5 s."""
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


def extract_w2v2_features(files, fe, model, device, batch_size=32):
    """Extract 4096-dim masked mean/std embeddings from the last 4 and final Wav2Vec2 layers."""
    feats = []
    preloaded_waves = [load_trimmed_audio(p) for p in files]
    with torch.no_grad():
        for i in range(0, len(preloaded_waves), batch_size):
            batch_waves = preloaded_waves[i : i + batch_size]
            inputs = fe(batch_waves, sampling_rate=16000, return_tensors="pt", padding=True)
            iv = inputs["input_values"].to(device)
            am = inputs.get("attention_mask")
            if am is not None:
                am = am.to(device)

            outputs = model(iv, attention_mask=am, output_hidden_states=True)
            hs = torch.stack(outputs.hidden_states[-4:], dim=0).float()
            h_avg, h_last = hs.mean(dim=0), hs[-1]

            if am is not None and hasattr(model, "_get_feature_vector_attention_mask"):
                mask = model._get_feature_vector_attention_mask(h_last.shape[1], am).unsqueeze(-1).float()
            else:
                mask = torch.ones((h_last.shape[0], h_last.shape[1], 1), device=device)

            denom = mask.sum(dim=1).clamp(min=1.0)
            m1 = (h_avg * mask).sum(dim=1) / denom
            s1 = torch.sqrt(((h_avg - m1.unsqueeze(1)) ** 2 * mask).sum(dim=1) / denom + 1e-6)
            m2 = (h_last * mask).sum(dim=1) / denom
            s2 = torch.sqrt(((h_last - m2.unsqueeze(1)) ** 2 * mask).sum(dim=1) / denom + 1e-6)
            feats.append(torch.cat([m1, s1, m2, s2], dim=-1).cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_files, train_labels = [], []
    test_files, test_labels = [], []
    for wav_file in sorted(DATA_DIR.glob("**/*.wav")):
        parent_name = wav_file.parent.name
        if "Actor_" not in parent_name:
            continue
        actor_id = int(parent_name.split("_")[1])
        parts = wav_file.name.split("-")
        if len(parts) < 3 or parts[2] not in EMOTIONS:
            continue
        emotion = EMOTIONS[parts[2]]
        if actor_id <= 18:
            train_files.append(wav_file)
            train_labels.append(emotion)
        else:
            test_files.append(wav_file)
            test_labels.append(emotion)

    le = LabelEncoder()
    y_train_idx = le.fit_transform(train_labels)
    y_test_idx = le.transform(test_labels)

    fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device)
    model.eval()

    print("Extracting Wav2Vec2 features...")
    X_train = extract_w2v2_features(train_files, fe, model, device, batch_size=32)
    X_test = extract_w2v2_features(test_files, fe, model, device, batch_size=32)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.02, max_iter=3000, class_weight="balanced", random_state=42),
    )
    clf.fit(X_train, y_train_idx)
    preds_idx = clf.predict(X_test)
    acc = accuracy_score(y_test_idx, preds_idx)

    report = classification_report(y_test_idx, preds_idx, target_names=le.classes_, digits=3)
    cm = confusion_matrix(y_test_idx, preds_idx)
    print(f"\n--- Production Model Accuracy: {acc * 100:.2f}% ---")
    print(report)

    out_model_path = Path("model/ravdess_ser_w2v2.joblib")
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "labels": list(le.classes_),
            "backbone": MODEL_NAME,
            "feature_version": "w2v2_last4_mean_std_v1",
            "sr": 16000,
            "test_accuracy": float(acc),
            "classifier_name": "LogReg C=0.02",
        },
        out_model_path,
    )
    print(f"Saved production model to {out_model_path}")

    metrics_text = (
        f"Actor-disjoint split: train actors 01-18, test actors 19-24\n"
        f"Model: {MODEL_NAME} + LogReg C=0.02\n"
        f"Accuracy: {acc:.4f}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    Path("model/metrics.txt").write_text(metrics_text)
    print("Saved training metrics summary.")


if __name__ == "__main__":
    main()
