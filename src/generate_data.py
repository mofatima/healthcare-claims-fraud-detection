"""
generate_data.py

Generates a synthetic Medicare-style claims dataset for the fraud/upcoding
detection project.

WHY SYNTHETIC DATA:
CMS's real public files (the DE-SynPUF Medicare claims samples) are
de-identified but carry NO fraud/upcoding labels -- there is no public,
downloadable healthcare claims dataset with ground-truth fraud labels at the
claim level (real fraud investigations are confidential). To build a
supervised model, this script generates a claims dataset that mirrors the
structure and billing patterns of real Medicare claims (using real CPT/HCPCS
procedure codes, real ICD-10 diagnosis codes, and realistic reimbursement
ranges) and deliberately injects known fraud/upcoding patterns so the
patterns are labeled. This is a standard technique in fraud-detection
tutorials/research when real labeled data isn't publicly available, and it
is disclosed here and in the README rather than presented as real claims.

Injected fraud patterns (label: is_fraud = 1):
  1. Upcoding providers  - a subset of providers systematically bill a
     higher-reimbursement procedure code than the diagnosis/visit supports,
     inflating claim amounts 2-4x the normal rate for that code.
  2. Phantom billing      - duplicate or near-duplicate claims for the same
     beneficiary/provider/day, simulating billing for services not rendered.
  3. Unbundling            - providers who split a single service into many
     separately billed claims for the same beneficiary on the same day.

Everything else is a normal, non-fraudulent claim with realistic noise.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

N_PROVIDERS = 300
N_BENEFICIARIES = 6000
N_BASE_CLAIMS = 55000
FRAUD_PROVIDER_RATE = 0.05   # share of providers that are systematic upcoders
PHANTOM_CLAIM_RATE = 0.02    # share of claims duplicated as phantom billing
UNBUNDLE_RATE = 0.02         # share of claims split into unbundled add-ons

# --- Real-world-style reference tables (illustrative subset, not exhaustive) ---

SPECIALTIES = [
    "Primary Care", "Cardiology", "Orthopedics", "Physical Therapy",
    "Radiology", "Dermatology", "Endocrinology", "Neurology",
    "Gastroenterology", "Ophthalmology",
]

# (procedure_code, description, specialty, typical_low, typical_high)
PROCEDURES = [
    ("99213", "Office visit, established patient, low complexity", "Primary Care", 70, 130),
    ("99214", "Office visit, established patient, moderate complexity", "Primary Care", 110, 190),
    ("99215", "Office visit, established patient, high complexity", "Primary Care", 160, 260),
    ("93000", "Electrocardiogram, routine", "Cardiology", 25, 60),
    ("93306", "Echocardiogram, complete", "Cardiology", 200, 420),
    ("27447", "Total knee arthroplasty", "Orthopedics", 12000, 22000),
    ("29881", "Knee arthroscopy w/ meniscectomy", "Orthopedics", 2500, 4800),
    ("97110", "Therapeutic exercise, per 15 min", "Physical Therapy", 30, 65),
    ("97140", "Manual therapy, per 15 min", "Physical Therapy", 28, 60),
    ("71046", "Chest X-ray, 2 views", "Radiology", 60, 140),
    ("70553", "MRI brain w/ and w/o contrast", "Radiology", 900, 1800),
    ("11720", "Debridement of nails", "Dermatology", 30, 70),
    ("17000", "Destruction of premalignant lesion", "Dermatology", 90, 200),
    ("83036", "Hemoglobin A1c test", "Endocrinology", 20, 55),
    ("95810", "Polysomnography, sleep study", "Neurology", 700, 1400),
    ("45378", "Colonoscopy, diagnostic", "Gastroenterology", 700, 1500),
    ("92014", "Eye exam, established patient", "Ophthalmology", 90, 180),
    ("99283", "Emergency dept visit, moderate severity", "Primary Care", 300, 650),
    ("99291", "Critical care, first hour", "Primary Care", 500, 950),
    ("36415", "Routine venipuncture (blood draw)", "Primary Care", 8, 20),
]

DIAGNOSES = [
    ("I10", "Essential hypertension"),
    ("E11.9", "Type 2 diabetes mellitus, w/o complications"),
    ("M17.9", "Osteoarthritis of knee, unspecified"),
    ("J44.9", "Chronic obstructive pulmonary disease, unspecified"),
    ("I25.10", "Atherosclerotic heart disease"),
    ("N18.3", "Chronic kidney disease, stage 3"),
    ("F41.9", "Anxiety disorder, unspecified"),
    ("M54.5", "Low back pain"),
    ("R07.9", "Chest pain, unspecified"),
    ("E78.5", "Hyperlipidemia, unspecified"),
    ("I48.91", "Atrial fibrillation, unspecified"),
    ("H25.9", "Age-related cataract, unspecified"),
    ("K21.9", "Gastro-esophageal reflux disease"),
    ("G47.33", "Obstructive sleep apnea"),
    ("Z00.00", "Routine general medical exam"),
]

PLACE_OF_SERVICE = ["Office", "Outpatient Hospital", "Inpatient Hospital", "Home", "Skilled Nursing Facility"]
CLAIM_TYPES = ["Carrier", "Outpatient", "Inpatient"]

START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 31)


def random_date():
    delta_days = (END_DATE - START_DATE).days
    return START_DATE + timedelta(days=random.randint(0, delta_days))


def build_providers():
    rows = []
    n_fraud = int(N_PROVIDERS * FRAUD_PROVIDER_RATE)
    fraud_provider_idx = set(random.sample(range(N_PROVIDERS), n_fraud))
    for i in range(N_PROVIDERS):
        specialty = random.choice(SPECIALTIES)
        rows.append({
            "provider_id": f"PRV{i:05d}",
            "specialty": specialty,
            "is_upcoding_provider": i in fraud_provider_idx,  # ground truth, not exposed as a feature
        })
    return pd.DataFrame(rows)


def build_beneficiaries():
    rows = []
    for i in range(N_BENEFICIARIES):
        rows.append({
            "bene_id": f"BENE{i:06d}",
            "age": int(np.clip(np.random.normal(72, 9), 65, 95)),
            "sex": random.choice(["M", "F"]),
            "chronic_conditions": random.randint(0, 5),
        })
    return pd.DataFrame(rows)


def pick_procedure_for_specialty(specialty):
    options = [p for p in PROCEDURES if p[2] == specialty]
    if not options:
        options = PROCEDURES
    return random.choice(options)


def generate_claims(providers, beneficiaries):
    claims = []
    claim_counter = 0

    for _ in range(N_BASE_CLAIMS):
        provider = providers.iloc[random.randrange(len(providers))]
        bene = beneficiaries.iloc[random.randrange(len(beneficiaries))]
        code, desc, _, lo, hi = pick_procedure_for_specialty(provider["specialty"])
        diag_code, diag_desc = random.choice(DIAGNOSES)
        base_amount = np.random.uniform(lo, hi)

        is_fraud = False
        fraud_type = "none"

        if provider["is_upcoding_provider"]:
            # systematically bill 2-4x the normal rate for the code
            base_amount *= np.random.uniform(2.0, 4.0)
            is_fraud = True
            fraud_type = "upcoding"

        claim_counter += 1
        claims.append({
            "claim_id": f"CLM{claim_counter:07d}",
            "bene_id": bene["bene_id"],
            "provider_id": provider["provider_id"],
            "specialty": provider["specialty"],
            "claim_type": random.choices(CLAIM_TYPES, weights=[0.7, 0.22, 0.08])[0],
            "place_of_service": random.choice(PLACE_OF_SERVICE),
            "procedure_code": code,
            "procedure_desc": desc,
            "diagnosis_code": diag_code,
            "diagnosis_desc": diag_desc,
            "claim_date": random_date().strftime("%Y-%m-%d"),
            "claim_amount": round(base_amount, 2),
            "is_fraud": int(is_fraud),
            "fraud_type": fraud_type,
        })

    df = pd.DataFrame(claims)

    # --- Inject phantom billing: duplicate claims same bene/provider/day ---
    n_phantom = int(len(df) * PHANTOM_CLAIM_RATE)
    phantom_rows = df.sample(n=n_phantom, random_state=RANDOM_SEED).copy()
    for _, row in phantom_rows.iterrows():
        claim_counter += 1
        dup = row.copy()
        dup["claim_id"] = f"CLM{claim_counter:07d}"
        dup["is_fraud"] = 1
        dup["fraud_type"] = "phantom_billing"
        # near-identical amount, same day, same bene+provider = duplicate service
        dup["claim_amount"] = round(row["claim_amount"] * np.random.uniform(0.95, 1.05), 2)
        df.loc[len(df)] = dup

    # --- Inject unbundling: same bene/provider/day gets 3-5 extra small claims ---
    n_unbundle_events = int(len(df) * UNBUNDLE_RATE)
    unbundle_seed_rows = df.sample(n=n_unbundle_events, random_state=RANDOM_SEED + 1)
    for _, row in unbundle_seed_rows.iterrows():
        n_extra = random.randint(2, 4)
        for _ in range(n_extra):
            claim_counter += 1
            code, desc, _, lo, hi = pick_procedure_for_specialty(row["specialty"])
            df.loc[len(df)] = {
                "claim_id": f"CLM{claim_counter:07d}",
                "bene_id": row["bene_id"],
                "provider_id": row["provider_id"],
                "specialty": row["specialty"],
                "claim_type": row["claim_type"],
                "place_of_service": row["place_of_service"],
                "procedure_code": code,
                "procedure_desc": desc,
                "diagnosis_code": row["diagnosis_code"],
                "diagnosis_desc": row["diagnosis_desc"],
                "claim_date": row["claim_date"],
                "claim_amount": round(np.random.uniform(lo, hi) * 0.4, 2),
                "is_fraud": 1,
                "fraud_type": "unbundling",
            }

    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def main():
    providers = build_providers()
    beneficiaries = build_beneficiaries()
    claims = generate_claims(providers, beneficiaries)

    providers.drop(columns=["is_upcoding_provider"]).to_csv("data/providers.csv", index=False)
    beneficiaries.to_csv("data/beneficiaries.csv", index=False)
    claims.to_csv("data/claims.csv", index=False)

    print(f"Providers:      {len(providers):,}")
    print(f"Beneficiaries:  {len(beneficiaries):,}")
    print(f"Claims:         {len(claims):,}")
    print(f"Fraud rate:     {claims['is_fraud'].mean():.2%}")
    print(claims["fraud_type"].value_counts())


if __name__ == "__main__":
    main()
