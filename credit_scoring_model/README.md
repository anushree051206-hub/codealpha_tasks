# Project 1 – Credit Scoring Model

## Objective
Classify an applicant as lower-risk or higher-risk using financial and loan attributes.

## Features
Age, annual income, loan amount, loan term, existing debt, previous late payments and employment years.

## Run
From the repository root:
```bash
python credit_scoring_model/train.py
python credit_scoring_model/predict.py
```
Training creates a reproducible synthetic dataset, compares Logistic Regression and Random Forest, prints metrics, saves the best model and writes `confusion_matrix.png`.

**Responsible use:** This is a learning demo using synthetic data. It must not be used for real lending decisions.
