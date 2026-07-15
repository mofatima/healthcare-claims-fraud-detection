# Healthcare Claims Fraud & Upcoding Detection

A revenue-integrity analytics project that flags healthcare claims likely to
involve **upcoding**, **phantom billing**, or **unbundling**, using Random
Forest and XGBoost classifiers, with an interactive Streamlit app for
real-time claim scoring and portfolio-level dashboards.

## Why this project

Claims denial and underpayment trend analysis is my day job (revenue cycle
analyst, CPC-certified medical coder). This project applies the same domain
knowledge — CPT/HCPCS procedure codes, ICD-10 diagnosis codes, payer billing
patterns — to a supervised machine learning problem: can a model learn to
flag claims that look like fraud or coding abuse before they're paid?

## A note on the data

There is no public, downloadable healthcare claims dataset with ground-truth
fraud labels at the claim level — real fraud investigations are confidential,
and CMS's public claims files (the Medicare DE-SynPUF samples) are
de-identified but carry **no** fraud/upcoding labels.

To work around this, `src/generate_data.py` generates a synthetic Medicare-
style claims dataset — real CPT/HCPCS procedure codes, real ICD-10 diagnosis
codes, and realistic reimbursement ranges — and deliberately injects three
known fraud patterns so they can be labeled:

| Pattern | Description |
|---|---|
| **Upcoding** | A subset of providers systematically bill 2-4x the normal reimbursement rate for their procedure codes |
| **Phantom billing** | Duplicate or near-duplicate claims for the same beneficiary/provider/day |
| **Unbundling** | A single service split into several separately billed claims for the same beneficiary/provider/day |

This is a standard, disclosed technique for building fraud-detection
portfolio projects when real labeled data isn't publicly available — it
mirrors real revenue-integrity red flags (billing amount outliers, same-day
claim clustering) rather than inventing patterns with no basis in how fraud
actually presents in claims data.

**The injected fraud rate (~12%) is intentionally higher than real-world
fraud prevalence** (typically 1-5%), so the model has enough positive
examples to learn from in a demo-sized dataset. This is called out explicitly
rather than presented as a real-world estimate.

## Approach

1. **`src/generate_data.py`** — generates `data/providers.csv`,
   `data/beneficiaries.csv`, and `data/claims.csv` (~59K claims, 300
   providers, 6,000 beneficiaries).
2. **`src/features.py`** — engineers claim-level features a revenue-integrity
   analyst would actually have at review time: claim amount vs. the median
   charge for that procedure code, provider-level billing volume/variance,
   beneficiary claim frequency, and same-day/same-provider claim clustering
   (this last one is what catches phantom billing and unbundling).
3. **`src/train_model.py`** — trains a Random Forest and an XGBoost
   classifier (both class-weighted for the imbalanced fraud rate), evaluates
   on a held-out 25% test split, and saves the models, feature list, and
   metrics.
4. **`app.py`** — Streamlit app with three views: a portfolio-level risk
   dashboard (fraud rate by specialty, highest-risk providers), a live claim
   scorer, and model performance metrics.

## Results (held-out test set)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.873 | 0.978 | 0.923 | 0.997 |
| XGBoost | 0.874 | 0.968 | 0.919 | 0.998 |

The two most predictive features by a wide margin: **claim amount relative
to the procedure code's typical charge** (catches upcoding) and **same-day
claim volume per beneficiary/provider pair** (catches phantom billing and
unbundling) — which lines up with how the fraud was actually injected, a
useful sanity check that the model is learning real signal rather than
noise.

## Run it yourself

```bash
pip install -r requirements.txt

# 1. Generate the synthetic claims data
python src/generate_data.py

# 2. Train the models
python src/train_model.py

# 3. Launch the app
streamlit run app.py
```

## Project structure

```
├── app.py                  # Streamlit app
├── requirements.txt
├── src/
│   ├── generate_data.py    # synthetic claims generator + fraud injection
│   ├── features.py         # feature engineering
│   └── train_model.py      # model training + evaluation
├── data/                   # generated claims/provider/beneficiary CSVs
└── models/                 # saved models, metrics, feature importance
```

## Tech stack

Python, pandas, scikit-learn, XGBoost, Streamlit, joblib.

## Author

Mouzam Fatima — Revenue Cycle & Healthcare Data Analyst, M.S. Data Science
(University of Nebraska Omaha), CPC-certified.
[LinkedIn](#) · [Resume](#)
