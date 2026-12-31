from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent
bundle = joblib.load(BASE / "credit_model.joblib")
applicant = pd.DataFrame([{
    "age": 29, "annual_income": 650000, "loan_amount": 250000,
    "loan_term_months": 24, "existing_debt": 50000,
    "late_payments": 0, "employment_years": 5
}])
model = bundle["model"]
probability = model.predict_proba(applicant)[0, 1]
prediction = int(probability >= 0.5)
print(f"Predicted class: {'Higher risk' if prediction else 'Lower risk'}")
print(f"Estimated higher-risk probability: {probability:.1%}")
print("Educational demo only – not a real lending decision.")
