from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent

def create_dataset(path, n=2500, seed=42):
    # Synthetic data is generated for reproducible educational experimentation only.
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    income = rng.integers(180_000, 2_000_001, n)
    loan = rng.integers(20_000, 1_000_001, n)
    term = rng.choice([6, 12, 18, 24, 36, 48, 60], n)
    debt = rng.integers(0, 700_001, n)
    late = rng.poisson(0.8, n).clip(0, 8)
    employment = np.minimum(rng.integers(0, 31, n), age - 18)
    income_ratio = loan / np.maximum(income, 1)
    debt_ratio = debt / np.maximum(income, 1)
    score = (1.8 * income_ratio + 1.3 * debt_ratio + 0.38 * late
             + 0.018 * term - 0.025 * employment - 0.006 * (age - 21)
             + rng.normal(0, 0.45, n))
    risk = (score > np.quantile(score, 0.52)).astype(int)
    df = pd.DataFrame({
        "age": age, "annual_income": income, "loan_amount": loan,
        "loan_term_months": term, "existing_debt": debt,
        "late_payments": late, "employment_years": employment,
        "credit_risk": risk
    })
    df.to_csv(path, index=False)
    return df

def main():
    df = create_dataset(BASE / "credit_data.csv")
    X, y = df.drop(columns="credit_risk"), df["credit_risk"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, min_samples_leaf=3,
            class_weight="balanced", random_state=42
        )
    }
    best_name, best_model, best_auc = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, prob)
        print(f"\\n===== {name} =====")
        print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
        print(f"ROC-AUC: {auc:.3f}")
        print(classification_report(y_test, pred, target_names=["Lower risk", "Higher risk"]))
        if auc > best_auc:
            best_name, best_model, best_auc = name, model, auc

    joblib.dump({"model": best_model, "features": list(X.columns), "model_name": best_name},
                BASE / "credit_model.joblib")
    pred = best_model.predict(X_test)
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred), display_labels=["Lower risk", "Higher risk"]
    ).plot(cmap="Blues", values_format="d")
    plt.title(f"Credit Risk – {best_name}")
    plt.tight_layout()
    plt.savefig(BASE / "confusion_matrix.png", dpi=160)
    plt.close()
    print(f"Best model: {best_name} (ROC-AUC={best_auc:.3f})")
    print("Saved model, dataset and confusion_matrix.png.")
    print("Reminder: results are from synthetic educational data.")

if __name__ == "__main__":
    main()
