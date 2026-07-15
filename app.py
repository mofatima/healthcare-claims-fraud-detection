"""
app.py — Streamlit demo for the Healthcare Claims Fraud & Upcoding Detector.

Run with: streamlit run app.py
"""

import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from features import engineer_features, FEATURE_COLS  # noqa: E402

st.set_page_config(page_title="Claims Fraud & Upcoding Detector", layout="wide")


@st.cache_data
def load_data():
    claims = pd.read_csv("data/claims.csv")
    beneficiaries = pd.read_csv("data/beneficiaries.csv")
    providers = pd.read_csv("data/providers.csv")
    return claims, beneficiaries, providers


@st.cache_resource
def load_models():
    rf = joblib.load("models/random_forest.joblib")
    xgb = joblib.load("models/xgboost.joblib")
    with open("models/feature_cols.json") as f:
        feature_cols = json.load(f)
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    importance = pd.read_csv("models/feature_importance.csv", index_col=0)
    return rf, xgb, feature_cols, metrics, importance


claims, beneficiaries, providers = load_data()
rf_model, xgb_model, feature_cols, metrics, importance = load_models()
X_all, y_all, _, scored_df = engineer_features(claims, beneficiaries)
scored_df = scored_df.copy()
scored_df["rf_risk_score"] = rf_model.predict_proba(X_all[feature_cols])[:, 1]

st.title("Healthcare Claims Fraud & Upcoding Detector")
st.caption(
    "Random Forest + XGBoost classifiers trained on a synthetic Medicare-style "
    "claims dataset with injected upcoding, phantom-billing, and unbundling "
    "patterns. See README for why the data is synthetic and how labels were created."
)

tab1, tab2, tab3 = st.tabs(["Dashboard", "Score a Claim", "Model Performance"])

# ------------------------------------------------------------------ #
with tab1:
    st.subheader("Portfolio-level risk overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Claims", f"{len(claims):,}")
    col2.metric("Flagged as Fraud (labels)", f"{int(claims['is_fraud'].sum()):,}")
    col3.metric("Fraud Rate", f"{claims['is_fraud'].mean():.1%}")
    col4.metric("High-Risk Claims (model score > 0.7)", f"{(scored_df['rf_risk_score'] > 0.7).sum():,}")

    st.markdown("#### Fraud rate by specialty")
    rate_by_specialty = claims.groupby("specialty")["is_fraud"].mean().sort_values(ascending=False)
    st.bar_chart(rate_by_specialty)

    st.markdown("#### Claim volume and average amount by fraud type")
    by_type = claims.groupby("fraud_type").agg(
        claim_count=("claim_id", "count"),
        avg_amount=("claim_amount", "mean"),
    ).round(2)
    st.dataframe(by_type, width="stretch")

    st.markdown("#### Top 15 highest-risk providers (by model score)")
    provider_risk = (
        scored_df.groupby("provider_id")["rf_risk_score"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    provider_risk = provider_risk.merge(providers, on="provider_id")
    st.dataframe(provider_risk, width="stretch")

# ------------------------------------------------------------------ #
with tab2:
    st.subheader("Score a hypothetical claim")
    st.write("Enter claim details to get a real-time fraud/upcoding risk score.")

    c1, c2 = st.columns(2)
    with c1:
        claim_amount = st.number_input("Claim amount ($)", min_value=0.0, value=250.0, step=10.0)
        specialty = st.selectbox("Specialty", sorted(claims["specialty"].unique()))
        claim_type = st.selectbox("Claim type", sorted(claims["claim_type"].unique()))
        place_of_service = st.selectbox("Place of service", sorted(claims["place_of_service"].unique()))
    with c2:
        procedure_code = st.selectbox("Procedure code", sorted(claims["procedure_code"].unique()))
        same_day_claims = st.slider("Other claims same beneficiary+provider+day", 1, 6, 1)
        provider_claim_count = st.slider("Provider's total claim volume", 1, 2000, 200)
        age = st.slider("Beneficiary age", 65, 100, 74)

    if st.button("Score this claim", type="primary"):
        code_median = claims.loc[claims["procedure_code"] == procedure_code, "claim_amount"].median()
        provider_amounts = claims["claim_amount"]
        row = pd.DataFrame([{
            "claim_amount": claim_amount,
            "amount_vs_code_median_ratio": claim_amount / code_median if code_median else 1.0,
            "provider_claim_count": provider_claim_count,
            "provider_avg_amount": provider_amounts.mean(),
            "provider_amount_std": provider_amounts.std(),
            "bene_claim_count": 3,
            "same_day_same_provider_claims": same_day_claims,
            "age": age,
            "chronic_conditions": 2,
        }])
        for col in feature_cols:
            if col not in row.columns:
                row[col] = 0
        cat_map = {
            f"specialty_{specialty}": 1,
            f"claim_type_{claim_type}": 1,
            f"place_of_service_{place_of_service}": 1,
        }
        for k, v in cat_map.items():
            if k in row.columns:
                row[k] = v
        row = row[feature_cols]

        rf_score = rf_model.predict_proba(row)[0, 1]
        xgb_score = xgb_model.predict_proba(row)[0, 1]

        st.markdown("### Result")
        rc1, rc2 = st.columns(2)
        rc1.metric("Random Forest risk score", f"{rf_score:.1%}")
        rc2.metric("XGBoost risk score", f"{xgb_score:.1%}")

        avg_score = (rf_score + xgb_score) / 2
        if avg_score > 0.7:
            st.error("High risk — recommend manual review before payment.")
        elif avg_score > 0.4:
            st.warning("Moderate risk — flag for secondary review.")
        else:
            st.success("Low risk — consistent with normal billing patterns.")

# ------------------------------------------------------------------ #
with tab3:
    st.subheader("Model performance (held-out test set)")

    m1, m2 = st.columns(2)
    for col, name in zip([m1, m2], ["random_forest", "xgboost"]):
        with col:
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            m = metrics[name]
            st.write(f"Precision: {m['precision']:.3f}")
            st.write(f"Recall: {m['recall']:.3f}")
            st.write(f"F1 score: {m['f1']:.3f}")
            st.write(f"ROC-AUC: {m['roc_auc']:.3f}")
            cm = pd.DataFrame(
                m["confusion_matrix"],
                index=["Actual: Not Fraud", "Actual: Fraud"],
                columns=["Pred: Not Fraud", "Pred: Fraud"],
            )
            st.dataframe(cm, width="stretch")

    st.markdown("#### Feature importance (Random Forest)")
    st.bar_chart(importance.head(10))

    st.caption(
        "Metrics are on data generated with a known, injected fraud rate "
        "(~12%) — substantially higher than real-world fraud prevalence — "
        "chosen so the model has enough positive examples to learn from in "
        "a reasonably sized demo dataset. See README for details."
    )
