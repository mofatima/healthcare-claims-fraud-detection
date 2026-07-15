"""
train_model.py

Trains a Random Forest and an XGBoost classifier to flag claims likely to be
upcoded, phantom-billed, or unbundled. Saves both models plus the feature
list and evaluation metrics for the Streamlit app to load.

Run from the project root: `python src/train_model.py`
"""

import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_fscore_support,
    confusion_matrix,
)
from xgboost import XGBClassifier

from features import engineer_features

RANDOM_SEED = 42


def main():
    claims = pd.read_csv("data/claims.csv")
    beneficiaries = pd.read_csv("data/beneficiaries.csv")

    X, y, feature_cols, _ = engineer_features(claims, beneficiaries)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )

    # class imbalance handling
    fraud_rate = y_train.mean()
    scale_pos_weight = (1 - fraud_rate) / fraud_rate

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)

    metrics = {}
    for name, model in [("random_forest", rf), ("xgboost", xgb)]:
        proba = model.predict_proba(X_test)[:, 1]
        preds = model.predict(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="binary", zero_division=0
        )
        auc = roc_auc_score(y_test, proba)
        cm = confusion_matrix(y_test, preds).tolist()
        metrics[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm,
        }
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, digits=3, zero_division=0))
        print(f"ROC-AUC: {auc:.4f}")

    # feature importance (from RF, generally more stable/interpretable for this use)
    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    importances.to_csv("models/feature_importance.csv", header=["importance"])

    joblib.dump(rf, "models/random_forest.joblib")
    joblib.dump(xgb, "models/xgboost.joblib")
    with open("models/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved models/random_forest.joblib, models/xgboost.joblib, models/metrics.json")


if __name__ == "__main__":
    main()
