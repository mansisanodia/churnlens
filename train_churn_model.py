"""
ChurnLens — Model Training Script
Usage: python train_churn_model.py --csv WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import argparse, json, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = [
    ("SeniorCitizen",    1),
    ("PaperlessBilling", "Yes"),
    ("OnlineSecurity",   "No"),
    ("TechSupport",      "No"),
    ("Contract",         "Month-to-month"),
    ("PaymentMethod",    "Electronic check"),
    ("InternetService",  "Fiber optic"),
]

def main(csv_path: str, out: str = "coefficients.json"):
    print(f"Loading {csv_path} …")
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    X = pd.DataFrame()
    for c in NUMERIC:
        X[c] = df[c].astype(float)
    for c, p in BINARY:
        X[c] = (df[c] == p).astype(int)
    y = (df["Churn"] == "Yes").astype(int).values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_s, X_te_s = X_tr.copy(), X_te.copy()
    X_tr_s[NUMERIC] = scaler.fit_transform(X_tr[NUMERIC])
    X_te_s[NUMERIC] = scaler.transform(X_te[NUMERIC])

    model = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
    model.fit(X_tr_s, y_tr)

    proba = model.predict_proba(X_te_s)[:, 1]
    pred  = (proba >= 0.5).astype(int)
    auc   = roc_auc_score(y_te, proba)
    acc   = accuracy_score(y_te, pred)

    print(f"\nROC-AUC : {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_te, pred, target_names=["Stay", "Churn"]))

    # De-standardize numeric coefficients so the browser needs no scaler
    coefs_scaled = model.coef_[0]
    intercept    = float(model.intercept_[0])
    means, stds  = scaler.mean_, scaler.scale_

    raw = {}
    for i, c in enumerate(NUMERIC):
        w = coefs_scaled[i]
        raw[c]     = float(w / stds[i])
        intercept -= float(w * means[i] / stds[i])
    for j, (c, _) in enumerate(BINARY):
        raw[c] = float(coefs_scaled[len(NUMERIC) + j])

    export = {
        "intercept":    intercept,
        "coefficients": raw,
        "metrics":      {"roc_auc": round(auc, 4), "accuracy": round(acc, 4)},
    }
    with open(out, "w") as f:
        json.dump(export, f, indent=2)
    print(f"\nSaved → {out}")

    print(f"\nBIAS = {intercept:.6f}")
    for k, v in raw.items():
        print(f"  {k:22s} = {v:+.6f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="coefficients.json")
    args = parser.parse_args()
    main(args.csv, args.out)
