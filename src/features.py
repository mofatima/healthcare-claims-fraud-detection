"""
features.py

Turns the raw claims table into a model-ready feature matrix. All features
are derived statistics a real revenue-integrity analyst would have access to
at review time (no direct leakage of the injected fraud label).
"""

import pandas as pd
import numpy as np

CATEGORICAL_COLS = ["specialty", "claim_type", "place_of_service", "sex"]

FEATURE_COLS = [
    "claim_amount",
    "amount_vs_code_median_ratio",
    "provider_claim_count",
    "provider_avg_amount",
    "provider_amount_std",
    "bene_claim_count",
    "same_day_same_provider_claims",
    "age",
    "chronic_conditions",
]


def engineer_features(claims: pd.DataFrame, beneficiaries: pd.DataFrame) -> pd.DataFrame:
    df = claims.merge(beneficiaries, on="bene_id", how="left")

    # amount relative to the typical (median) charge for that procedure code
    code_median = df.groupby("procedure_code")["claim_amount"].transform("median")
    df["amount_vs_code_median_ratio"] = df["claim_amount"] / code_median

    # provider-level billing behavior
    provider_stats = df.groupby("provider_id")["claim_amount"].agg(["count", "mean", "std"]).fillna(0)
    provider_stats.columns = ["provider_claim_count", "provider_avg_amount", "provider_amount_std"]
    df = df.merge(provider_stats, on="provider_id", how="left")

    # beneficiary-level claim volume
    bene_counts = df.groupby("bene_id")["claim_id"].transform("count")
    df["bene_claim_count"] = bene_counts

    # same bene + provider + day claim count -> flags phantom billing / unbundling
    same_day = df.groupby(["bene_id", "provider_id", "claim_date"])["claim_id"].transform("count")
    df["same_day_same_provider_claims"] = same_day

    # one-hot encode categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)

    dummy_cols = [c for c in df.columns if any(c.startswith(cat + "_") for cat in CATEGORICAL_COLS)]
    feature_cols = FEATURE_COLS + dummy_cols

    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    y = df["is_fraud"].astype(int)

    return X, y, feature_cols, df
