from pathlib import Path
import argparse
import joblib
import librosa
import numpy as np

BASE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Predict emotion from a WAV audio file.")
parser.add_argument("audio_file", help="Path to a WAV speech recording")
args = parser.parse_args()
audio_path = Path(args.audio_file)
if not audio_path.is_file():
    raise SystemExit(f"Audio file not found: {audio_path}")

model = joblib.load(BASE / "emotion_model.joblib")["model"]
audio, sr = librosa.load(audio_path, duration=3.5, offset=0.3, sr=22050)
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
features = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).reshape(1, -1)
prediction = model.predict(features)[0]
confidence = float(model.predict_proba(features).max())
print(f"Predicted emotion: {prediction}")
print(f"Model confidence: {confidence:.1%}")
print("Experimental result only; not a reliable measure of someone's feelings.")
