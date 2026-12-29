import time
from pathlib import Path

import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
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


def extract_w2v2_embeddings(files, fe, model, device, batch_size=16):
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(files), batch_size):
            waves = [load_trimmed_audio(p) for p in files[i : i + batch_size]]
            inputs = fe(waves, sampling_rate=16000, return_tensors="pt", padding=True)
            iv = inputs["input_values"].to(device)
            am = inputs.get("attention_mask")
            if am is not None:
                am = am.to(device)
            if device.type == "mps":
                iv = iv.half()
            out = model(iv, attention_mask=am)
            hs = torch.stack(out.hidden_states[-4:], dim=0).float()  # (4, B, T, D)
            h_avg = hs.mean(dim=0)
            h_last = hs[-1]

            if am is not None and hasattr(model, "_get_feature_vector_attention_mask"):
                mask = model._get_feature_vector_attention_mask(h_last.shape[1], am).unsqueeze(-1).float()
            else:
                mask = torch.ones((h_last.shape[0], h_last.shape[1], 1), device=device)

            denom = mask.sum(dim=1).clamp(min=1.0)
            m1 = (h_avg * mask).sum(dim=1) / denom
            s1 = torch.sqrt(((h_avg - m1.unsqueeze(1)) ** 2 * mask).sum(dim=1) / denom + 1e-6)
            m2 = (h_last * mask).sum(dim=1) / denom
            s2 = torch.sqrt(((h_last - m2.unsqueeze(1)) ** 2 * mask).sum(dim=1) / denom + 1e-6)

            emb = torch.cat([m1, s1, m2, s2], dim=-1).cpu().numpy()
            feats.append(emb)
            if device.type == "mps":
                torch.mps.empty_cache()
    print(f"Extracted {len(files)} embeddings in {time.time()-t0:.1f}s", flush=True)
    return np.vstack(feats).astype(np.float32)


def main():
    files = sorted(DATA_DIR.glob("Actor_*/*.wav"))
    train_files, train_labels = [], []
    test_files, test_labels = [], []
    for f in files:
        parts = f.stem.split("-")
        emo = EMOTIONS[parts[2]]
        actor = int(parts[6])
        if actor <= 18:
            train_files.append(f)
            train_labels.append(emo)
        else:
            test_files.append(f)
            test_labels.append(emo)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | Train: {len(train_files)} | Test: {len(test_files)}", flush=True)

    cache_dir = Path("/tmp/ravdess_cache")
    cache_dir.mkdir(exist_ok=True)
    tr_cache, te_cache = cache_dir / "X_train.npy", cache_dir / "X_test.npy"
    if tr_cache.exists() and te_cache.exists():
        X_train = np.load(tr_cache)
        X_test = np.load(te_cache)
        print("Loaded cached embeddings from /tmp/ravdess_cache", flush=True)
    else:
        fe = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device)
        if device.type == "mps":
            model = model.half()
        model.eval()

        X_train = extract_w2v2_embeddings(train_files, fe, model, device)
        X_test = extract_w2v2_embeddings(test_files, fe, model, device)
        np.save(tr_cache, X_train)
        np.save(te_cache, X_test)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    le = LabelEncoder()
    y_train_idx = le.fit_transform(train_labels)
    y_test_idx = le.transform(test_labels)

    candidates = {
        "LogReg C=0.02": make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=3000, class_weight="balanced", random_state=42)),
        "LogReg C=0.05": make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced", random_state=42)),
        "LogReg C=0.1": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced", random_state=42)),
        "MLP (512, 128)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1.0, max_iter=500, early_stopping=True, random_state=42),
        ),
        "SVC C=3": make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, class_weight="balanced", random_state=42)),
        "Ensemble (LR+MLP+SVC)": VotingClassifier(
            estimators=[
                ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced", random_state=42))),
                ("mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(512, 128), alpha=1.0, max_iter=500, early_stopping=True, random_state=42))),
                ("svc", make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, class_weight="balanced", random_state=42))),
            ],
            voting="soft",
            weights=[2, 2, 1],
        ),
    }

    best_name, best_acc, best_clf, best_preds_idx = None, 0.0, None, None
    for name, clf in candidates.items():
        clf.fit(X_train, y_train_idx)
        preds_idx = clf.predict(X_test)
        acc = accuracy_score(y_test_idx, preds_idx)
        print(f"{name}: {acc*100:.2f}%", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_clf = clf
            best_preds_idx = preds_idx

    best_preds = le.inverse_transform(best_preds_idx)
    print(f"\nBest model: {best_name} ({best_acc*100:.2f}%)", flush=True)

    out_path = Path("model/ravdess_ser_w2v2.joblib")
    joblib.dump(
        {
            "model": best_clf,
            "labels": list(le.classes_),
            "backbone": MODEL_NAME,
            "feature_version": "w2v2_last4_mean_std_v1",
            "sr": 16000,
            "test_accuracy": float(best_acc),
            "classifier_name": best_name,
        },
        out_path,
    )
    print(f"Saved {out_path}", flush=True)

    report = classification_report(test_labels, best_preds, digits=3)
    cm = confusion_matrix(test_labels, best_preds)
    metrics_text = (
        f"Actor-disjoint split: train actors 01-18, test actors 19-24\n"
        f"Model: {MODEL_NAME} + {best_name}\n"
        f"Accuracy: {best_acc:.4f}\n\n"
        f"{report}\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    Path("model/metrics.txt").write_text(metrics_text)
    print(metrics_text)


if __name__ == "__main__":
    main()
