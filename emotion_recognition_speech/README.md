# Project 2 – Emotion Recognition from Speech

## Objective
Recognize the emotion expressed in a speech recording using MFCC audio features and a Random Forest classifier.

## Dataset
Download the RAVDESS Emotional Speech Audio dataset separately. Extract its actor folders into `emotion_recognition_speech/data/`. Do not upload the dataset to GitHub unless its terms permit redistribution.

RAVDESS filename emotion codes:
01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised.

## Run
From repository root:
```bash
python emotion_recognition_speech/train.py
python emotion_recognition_speech/predict.py path/to/audio.wav
```
Training prints a classification report and saves `emotion_model.joblib`.

## Limitations
Emotion is complex and cannot be reliably inferred from voice alone. Accent, language, acting style, speaker identity and recording quality can affect results. This is an educational audio-classification demo, not a psychological assessment.
