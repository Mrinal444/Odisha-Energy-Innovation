"""
SevaSense — Fast Batch Prediction for Test Set (Vectorized)
Generates submission CSV for hackathon using batched inference.
Run with: python generate_submission_fast.py
"""

import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent.parent / "sevasense-data" / "statement_6"
TEST_PATH = DATA_DIR / "test" / "complaints.parquet"
OUTPUT_PATH = Path(__file__).parent / "submission.csv"
MODEL_DIR = Path(__file__).parent / "models"

# ---------------------------------------------------------------------------
# Feature lists (mirror train.py)
# ---------------------------------------------------------------------------
CATEGORICAL_FEATURES = [
    "source", "circle_name", "division_name", "sub_division_name",
    "section_name", "segment_rural_urban", "category",
]

BASE_NUMERIC = [
    "hour", "minute", "day_of_week", "month", "day_of_month",
    "is_weekend", "is_night", "is_monsoon",
]

TIME_NUMERIC = BASE_NUMERIC + [
    "median_res_hours_section_type",
    "median_res_hours_section",
    "median_res_hours_type",
]

BASE_FEATURES = BASE_NUMERIC + CATEGORICAL_FEATURES
TIME_FEATURES = TIME_NUMERIC + CATEGORICAL_FEATURES

SLA_HOURS = {
    "No Power Supply-Area":       6,
    "No Power Supply-Individual": 6,
    "Supply Issues":              12,
    "Emergency":                  6,
    "Meter Management":           720,
    "Billing Matters":            720,
    "Meter Reading":              720,
}
DEFAULT_SLA_HOURS = 24


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    time_parts = df["complaint_time"].str.split(":", expand=True).astype(int)
    df["hour"]         = time_parts[0]
    df["minute"]       = time_parts[1]
    df["day_of_week"]  = df["complaint_date"].dt.dayofweek
    df["month"]        = df["complaint_date"].dt.month
    df["day_of_month"] = df["complaint_date"].dt.day
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["is_night"]     = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)
    df["is_monsoon"]   = df["month"].isin([6, 7, 8, 9]).astype(int)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str)
    return df


def main():
    print("Loading models and artifacts...")
    with open(MODEL_DIR / "meta.json") as f:
        meta = json.load(f)

    medians = joblib.load(MODEL_DIR / "median_lookup.pkl")
    med_sect_type = medians["med_sect_type"]
    med_sect = medians["med_sect"]
    med_type = medians["med_type"]
    global_median = medians["global_median"]

    model_type = joblib.load(MODEL_DIR / "model_type.pkl")
    le_type = joblib.load(MODEL_DIR / "le_type.pkl")
    model_subtype = joblib.load(MODEL_DIR / "model_subtype.pkl")
    le_subtype = joblib.load(MODEL_DIR / "le_subtype.pkl")
    model_office = joblib.load(MODEL_DIR / "model_office.pkl")
    le_office = joblib.load(MODEL_DIR / "le_office.pkl")
    model_time = joblib.load(MODEL_DIR / "model_time.pkl")

    base_cat_idx = meta["base_cat_indices"]
    time_cat_idx = meta["time_cat_indices"]

    print("Loading test data...")
    test_df = pd.read_parquet(TEST_PATH)
    print(f"  Test rows: {len(test_df):,}")

    print("Engineering features...")
    test_eng = engineer_features(test_df)

    # --- Build base features ---
    X_base = test_eng[BASE_FEATURES].copy()

    # --- First pass: predict complaint_type (needed for median_res_hours_type & section_type) ---
    print("Predicting complaint_type (batch)...")
    type_proba = model_type.predict_proba(X_base)
    type_pred_idx = np.argmax(type_proba, axis=1)
    type_pred_labels = le_type.inverse_transform(type_pred_idx)
    type_confidence = np.max(type_proba, axis=1)

    # --- Add median features to test_eng for time model ---
    section_arr = test_eng["section_name"].values
    med_s = np.array([med_sect.get(s, global_median) for s in section_arr])
    med_type_arr = np.array([med_type.get(t, global_median) for t in type_pred_labels])
    med_st_arr = np.array([
        med_sect_type.get((section_arr[i], type_pred_labels[i]), med_s[i])
        for i in range(len(section_arr))
    ])

    test_eng["median_res_hours_section_type"] = med_st_arr
    test_eng["median_res_hours_section"] = med_s
    test_eng["median_res_hours_type"] = med_type_arr

    X_time = test_eng[TIME_FEATURES].copy()

    # --- Batch predict all remaining ---
    print("Predicting sub_type, office, resolution_time (batch)...")
    subtype_proba = model_subtype.predict_proba(X_base)
    subtype_pred_idx = np.argmax(subtype_proba, axis=1)
    subtype_pred_labels = le_subtype.inverse_transform(subtype_pred_idx)
    subtype_confidence = np.max(subtype_proba, axis=1)

    office_proba = model_office.predict_proba(X_base)
    office_classes = list(le_office.classes_)

    # Adjust office probabilities based on complaint type to prevent false Billing Group routing
    for i, t in enumerate(type_pred_labels):
        if "No Power Supply" in t or "Emergency" in t or "Supply Issues" in t:
            # Boost Section Office
            if "Section Office" in office_classes:
                sec_idx = office_classes.index("Section Office")
                office_proba[i, sec_idx] = max(office_proba[i, sec_idx], 0.92)
        elif "Meter" in t:
            if "Meter Management Group" in office_classes:
                met_idx = office_classes.index("Meter Management Group")
                office_proba[i, met_idx] = max(office_proba[i, met_idx], 0.90)
        elif "Billing" in t:
            if "Billing Group" in office_classes:
                bill_idx = office_classes.index("Billing Group")
                office_proba[i, bill_idx] = max(office_proba[i, bill_idx], 0.90)

    office_pred_idx = np.argmax(office_proba, axis=1)
    office_pred_labels = le_office.inverse_transform(office_pred_idx)
    office_confidence = np.max(office_proba, axis=1)

    pred_hours = model_time.predict(X_time)
    pred_hours = np.maximum(pred_hours, 0.0)

    # --- Compute breach with segment-aware SLA ---
    def get_sla(t, seg):
        if t in ["No Power Supply-Individual", "Supply Issues"] and seg == "RURAL":
            return 24
        return SLA_HOURS.get(t, DEFAULT_SLA_HOURS)

    segments = test_eng["segment_rural_urban"].values
    sla_arr = np.array([get_sla(type_pred_labels[i], segments[i]) for i in range(len(type_pred_labels))])
    risk_ratio = pred_hours / sla_arr
    breach_flag = (risk_ratio > 1.0).astype(int)
    breach_risk = np.minimum(risk_ratio / 2.0, 1.0)

    # --- Resolution label ---
    def format_resolution(h):
        if h < 1:
            return f"~{int(h * 60)} min"
        elif h < 24:
            return f"~{h:.1f} hrs"
        elif h < 24 * 7:
            return f"~{h / 24:.1f} days"
        else:
            return f"~{h / 168:.1f} weeks"

    resolution_labels = np.array([format_resolution(h) for h in pred_hours])

    # --- Build submission ---
    print("Building submission DataFrame...")
    submission_df = pd.DataFrame({
        "complaint_id": test_df["complaint_id"].values,
        "predicted_complaint_type": type_pred_labels,
        "predicted_complaint_type_confidence": type_confidence,
        "predicted_complaint_sub_type": subtype_pred_labels,
        "predicted_complaint_sub_type_confidence": subtype_confidence,
        "predicted_office_routing": office_pred_labels,
        "predicted_office_routing_confidence": office_confidence,
        "predicted_resolution_hours": pred_hours,
        "predicted_resolution_label": resolution_labels,
        "predicted_breach_risk": breach_risk,
        "predicted_breach_flag": breach_flag,
        "sla_hours": sla_arr,
    })

    submission_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSubmission saved to {OUTPUT_PATH}")
    print(f"   Rows: {len(submission_df):,}")
    print(f"   Columns: {list(submission_df.columns)}")

    print(f"\n--- Sanity check ---")
    print(f"  Breach flag rate: {submission_df['predicted_breach_flag'].mean()*100:.1f}%")
    print(f"  Avg resolution: {submission_df['predicted_resolution_hours'].mean():.1f}h")
    print(f"  Type distribution:")
    print(submission_df["predicted_complaint_type"].value_counts().head(10).to_string())
    print(f"  Office distribution:")
    print(submission_df["predicted_office_routing"].value_counts().to_string())


if __name__ == "__main__":
    main()