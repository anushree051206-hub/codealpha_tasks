from pathlib import Path
import sys
import joblib
import numpy as np
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

def extract_features(path):
    audio, sr = librosa.load(path, duration=3.5, offset=0.3, sr=22050)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])

def label_from_filename(path):
    parts = path.stem.split("-")
    return EMOTIONS.get(parts[2]) if len(parts) >= 3 else None

def main():
    if not DATA_DIR.exists():
        sys.exit("Create emotion_recognition_speech/data/ and extract RAVDESS audio there.")
    paths = list(DATA_DIR.rglob("*.wav"))
    if not paths:
        sys.exit("No WAV files found under emotion_recognition_speech/data/.")
    X, y = [], []
    for path in paths:
        label = label_from_filename(path)
        if label is None:
            continue
        try:
            X.append(extract_features(path))
            y.append(label)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")
    if len(X) < 20:
        sys.exit("Not enough valid RAVDESS audio files found.")
    X, y = np.asarray(X), np.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Audio files used: {len(X)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, zero_division=0))
    joblib.dump({"model": model}, BASE / "emotion_model.joblib")
    print(f"Saved model to {BASE / 'emotion_model.joblib'}")

if __name__ == "__main__":
    main()
