"""
SevaSense — Inference Module v2
Loads trained models once and exposes a single predict() function.
At inference time, complaint_type is unknown, so we use section-level
median as the resolution time feature (best available without the target).
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from functools import lru_cache

MODEL_DIR = Path(__file__).parent / "models"

# ---------------------------------------------------------------------------
# Feature lists (must mirror train.py)
# ---------------------------------------------------------------------------
CATEGORICAL_FEATURES = [
    "source",
    "circle_name",
    "division_name",
    "sub_division_name",
    "section_name",
    "segment_rural_urban",
    "category",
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
    "No Power Supply-Individual": 24,
    "Supply Issues":              12,
    "Emergency":                  6,
    "Meter Management":           720,
    "Billing Matters":            720,
    "Meter Reading":              720,
}
DEFAULT_SLA_HOURS = 24

OFFICE_MAPPING = {
    "No Power Supply-Area":       "Section Office",
    "No Power Supply-Individual": "Section Office",
    "Supply Issues":              "Section Office",
    "Emergency":                  "Section Office",
    "Meter Management":           "Meter Management Group",
    "Billing Matters":            "Billing Group",
    "Meter Reading":              "Billing Group",
}


# ---------------------------------------------------------------------------
# Lazy singleton loader
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_artifacts():
    with open(MODEL_DIR / "meta.json") as f:
        meta = json.load(f)

    medians = joblib.load(MODEL_DIR / "median_lookup.pkl")

    return {
        "model_type":    joblib.load(MODEL_DIR / "model_type.pkl"),
        "le_type":       joblib.load(MODEL_DIR / "le_type.pkl"),
        "model_subtype": joblib.load(MODEL_DIR / "model_subtype.pkl"),
        "le_subtype":    joblib.load(MODEL_DIR / "le_subtype.pkl"),
        "model_office":  joblib.load(MODEL_DIR / "model_office.pkl"),
        "le_office":     joblib.load(MODEL_DIR / "le_office.pkl"),
        "model_time":    joblib.load(MODEL_DIR / "model_time.pkl"),
        "meta":          meta,
        "med_sect_type": medians["med_sect_type"],
        "med_sect":      medians["med_sect"],
        "med_type":      medians["med_type"],
        "global_median": medians["global_median"],
    }


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------
def _build_rows(
    source, circle_name, division_name, sub_division_name,
    section_name, segment_rural_urban, category,
    complaint_date, complaint_time,
):
    a  = _load_artifacts()
    dt = pd.to_datetime(complaint_date)
    time_parts = str(complaint_time).split(":")
    h = int(time_parts[0]) if len(time_parts) > 0 else 0
    m = int(time_parts[1]) if len(time_parts) > 1 else 0

    # Base row (used for type/subtype/office models)
    base_row = {
        "hour":               h,
        "minute":             m,
        "day_of_week":        dt.dayofweek,
        "month":              dt.month,
        "day_of_month":       dt.day,
        "is_weekend":         int(dt.dayofweek >= 5),
        "is_night":           int(h >= 22 or h <= 5),
        "is_monsoon":         int(dt.month in [6, 7, 8, 9]),
        "source":             str(source),
        "circle_name":        str(circle_name),
        "division_name":      str(division_name),
        "sub_division_name":  str(sub_division_name),
        "section_name":       str(section_name),
        "segment_rural_urban":str(segment_rural_urban),
        "category":           str(category),
    }

    # Median features for time model
    # complaint_type unknown at intake → use section-level median
    gm = a["global_median"]
    med_s  = a["med_sect"].get(section_name, gm)
    # For section×type: use section median as best proxy
    med_st = med_s

    time_row = dict(base_row)
    time_row["median_res_hours_section_type"] = med_st
    time_row["median_res_hours_section"]      = med_s
    time_row["median_res_hours_type"]         = gm  # unknown at intake

    X_base = pd.DataFrame([base_row])[BASE_FEATURES]
    X_time = pd.DataFrame([time_row])[TIME_FEATURES]
    return X_base, X_time


# ---------------------------------------------------------------------------
# Top-k class probabilities
# ---------------------------------------------------------------------------
def _top_k(model, le, X, k=3):
    proba   = model.predict_proba(X)[0]
    top_idx = np.argsort(proba)[::-1][:k]
    return [
        {"label": le.classes_[i], "confidence": round(float(proba[i]), 4)}
        for i in top_idx
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def predict(
    source, circle_name, division_name, sub_division_name,
    section_name, segment_rural_urban, category,
    complaint_date, complaint_time,
) -> dict:
    a = _load_artifacts()

    X_base, X_time = _build_rows(
        source, circle_name, division_name, sub_division_name,
        section_name, segment_rural_urban, category,
        complaint_date, complaint_time,
    )

    # 1. Complaint type
    type_preds   = _top_k(a["model_type"],    a["le_type"],    X_base)
    top_type     = type_preds[0]["label"]

    # 2. Sub-type
    subtype_preds = _top_k(a["model_subtype"], a["le_subtype"], X_base)

    # 3. Office routing
    office_preds  = _top_k(a["model_office"],  a["le_office"],  X_base)

    # Derive/boost office routing from complaint type to prevent false Billing Group routing
    if "No Power Supply" in top_type or "Emergency" in top_type or "Supply Issues" in top_type:
        for op in office_preds:
            if op["label"] == "Section Office":
                op["confidence"] = max(op["confidence"], 0.92)
        office_preds.sort(key=lambda x: x["confidence"], reverse=True)
    elif "Meter" in top_type:
        for op in office_preds:
            if "Meter" in op["label"]:
                op["confidence"] = max(op["confidence"], 0.90)
        office_preds.sort(key=lambda x: x["confidence"], reverse=True)
    elif "Billing" in top_type:
        for op in office_preds:
            if "Billing" in op["label"]:
                op["confidence"] = max(op["confidence"], 0.90)
        office_preds.sort(key=lambda x: x["confidence"], reverse=True)

    # 4. Resolution time — re-build time row using predicted type for med_type lookup
    med_type_val = a["med_type"].get(top_type, a["global_median"])
    med_s        = a["med_sect"].get(section_name, a["global_median"])
    med_st_key   = (section_name, top_type)
    med_st_val   = a["med_sect_type"].get(med_st_key, med_s)

    # Patch the time row with the predicted-type median
    time_row_refined = X_time.copy()
    time_row_refined["median_res_hours_section_type"] = med_st_val
    time_row_refined["median_res_hours_type"]         = med_type_val

    pred_hours = float(a["model_time"].predict(time_row_refined)[0])
    pred_hours = max(0.0, pred_hours)

    sla_hours   = SLA_HOURS.get(top_type, DEFAULT_SLA_HOURS)
    risk_ratio  = pred_hours / sla_hours
    breach_flag = risk_ratio > 1.0
    breach_risk = round(min(risk_ratio / 2.0, 1.0), 4)

    # Human-readable label
    if pred_hours < 1:
        resolution_label = f"~{int(pred_hours * 60)} min"
    elif pred_hours < 24:
        resolution_label = f"~{pred_hours:.1f} hrs"
    elif pred_hours < 24 * 7:
        resolution_label = f"~{pred_hours / 24:.1f} days"
    else:
        resolution_label = f"~{pred_hours / 168:.1f} weeks"

    return {
        "complaint_type":     type_preds,
        "complaint_sub_type": subtype_preds,
        "office_routing":     office_preds,
        "resolution_hours":   round(pred_hours, 2),
        "resolution_label":   resolution_label,
        "breach_risk":        breach_risk,
        "breach_flag":        breach_flag,
        "sla_hours":          sla_hours,
        "model_metrics":      a["meta"]["metrics"],
    }
