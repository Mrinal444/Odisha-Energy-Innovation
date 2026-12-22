"""
SevaSense — Model Training Pipeline v2
Fixes:
  - office_routing: auto_class_weights='Balanced' to fix Section Office domination
  - resolution_time: adds historical median per (section_name, complaint_type) feature
  - breach risk: now meaningful because time model is better
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent.parent / "sevasense-data" / "statement_6"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train" / "complaints.parquet"
VAL_PATH   = DATA_DIR / "val"   / "complaints.parquet"

# ---------------------------------------------------------------------------
# SLA lookup (hours)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Features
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

NUMERIC_FEATURES = [
    "hour",
    "minute",
    "day_of_week",
    "month",
    "day_of_month",
    "is_weekend",
    "is_night",
    "is_monsoon",
    # Added in v2:
    "median_res_hours_section_type",   # historical median per (section, type)
    "median_res_hours_section",        # historical median per section
    "median_res_hours_type",           # historical median per complaint_type
]

# Features used for type/subtype/office models (no median features — target not known at intake)
BASE_FEATURES = [f for f in NUMERIC_FEATURES if not f.startswith("median_")] + CATEGORICAL_FEATURES

# Features used for resolution time model (median features added)
TIME_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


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


def compute_resolution_hours(df: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(
        df["complaint_date"].dt.date.astype(str) + " " + df["complaint_time"]
    )
    end = pd.to_datetime(
        df["completion_by_date"].dt.date.astype(str) + " " + df["completion_time"]
    )
    return (end - start).dt.total_seconds() / 3600


def compute_breach_flag(resolution_hours: pd.Series, complaint_types: pd.Series) -> pd.Series:
    sla = complaint_types.map(SLA_HOURS).fillna(DEFAULT_SLA_HOURS)
    return (resolution_hours > sla).astype(int)


# ---------------------------------------------------------------------------
# Build median lookup tables from training data
# Returns: (df_with_medians, lookup_dict_for_saving)
# ---------------------------------------------------------------------------
def build_and_attach_medians(train_raw, train_eng, res_hours_train):
    """
    Computes three median lookup tables from train data and attaches them
    as new numeric columns. Returns the lookups for saving to disk.
    """
    # Only use rows that have resolution time
    mask = train_raw["completion_by_date"].notna()
    base = train_raw[mask].copy()
    base["_res_hours"] = res_hours_train.values
    base["section_name"]    = train_eng.loc[mask, "section_name"].values
    base["complaint_type"]  = train_raw.loc[mask, "complaint_type"].values

    # 1. Median per (section_name, complaint_type)
    med_sect_type = (
        base.groupby(["section_name", "complaint_type"])["_res_hours"]
        .median()
        .rename("median_res_hours_section_type")
    )

    # 2. Median per section_name
    med_sect = (
        base.groupby("section_name")["_res_hours"]
        .median()
        .rename("median_res_hours_section")
    )

    # 3. Median per complaint_type
    med_type = (
        base.groupby("complaint_type")["_res_hours"]
        .median()
        .rename("median_res_hours_type")
    )

    global_median = float(base["_res_hours"].median())

    # Save lookups
    lookup = {
        "global_median": global_median,
        "by_section_type": med_sect_type.reset_index().to_dict(orient="records"),
        "by_section":      med_sect.reset_index().to_dict(orient="records"),
        "by_type":         med_type.reset_index().to_dict(orient="records"),
    }

    return lookup, med_sect_type, med_sect, med_type, global_median


def attach_medians_to_df(df_eng, df_raw, med_sect_type, med_sect, med_type, global_median):
    """Attaches precomputed median columns to a feature-engineered dataframe."""
    df = df_eng.copy()
    section = df["section_name"]
    ctype   = df_raw["complaint_type"].values if "complaint_type" in df_raw.columns else None

    if ctype is not None:
        keys_st = list(zip(section, ctype))
        df["median_res_hours_section_type"] = [
            med_sect_type.get(k, global_median) for k in keys_st
        ]
        df["median_res_hours_type"] = [
            med_type.get(t, global_median) for t in ctype
        ]
    else:
        # At inference time complaint_type is unknown — use section median only
        df["median_res_hours_section_type"] = section.map(med_sect).fillna(global_median)
        df["median_res_hours_type"]         = global_median

    df["median_res_hours_section"] = section.map(med_sect).fillna(global_median)
    return df


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_data():
    print("Loading training data...")
    train = pd.read_parquet(TRAIN_PATH)
    val   = pd.read_parquet(VAL_PATH)
    print(f"  train: {len(train):,}  |  val: {len(val):,}")
    return train, val


# ---------------------------------------------------------------------------
# Train helpers
# ---------------------------------------------------------------------------
def train_classifier(X_train, y_train, X_val, y_val,
                     cat_features, name, iterations=200, depth=7,
                     balanced=False):
    print(f"\n--- Training {name} classifier ---")
    le   = LabelEncoder()
    y_tr = le.fit_transform(y_train)
    y_v  = le.transform(y_val)

    kwargs = {}
    if balanced:
        kwargs["auto_class_weights"] = "Balanced"

    model = CatBoostClassifier(
        iterations=iterations,
        depth=depth,
        learning_rate=0.1,
        cat_features=cat_features,
        eval_metric="Accuracy",
        early_stopping_rounds=50,
        random_seed=42,
        verbose=100,
        thread_count=-1,
        **kwargs,
    )
    model.fit(X_train, y_tr, eval_set=(X_val, y_v), use_best_model=True)

    preds = model.predict(X_val).flatten()
    acc   = accuracy_score(y_v, preds)
    print(f"\n{name} val accuracy: {acc:.4f}")
    print(classification_report(y_v, preds, target_names=le.classes_, zero_division=0))
    return model, le, acc


def train_regressor(X_train, y_train, X_val, y_val,
                    cat_features, name, iterations=300, depth=7):
    print(f"\n--- Training {name} regressor ---")
    model = CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=0.05,
        cat_features=cat_features,
        eval_metric="MAE",
        early_stopping_rounds=50,
        random_seed=42,
        verbose=100,
        thread_count=-1,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)
    preds = model.predict(X_val)
    mae   = mean_absolute_error(y_val, preds)
    print(f"\n{name} val MAE: {mae:.2f} hours")
    return model, mae


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    train_raw, val_raw = load_data()

    print("\nEngineering features...")
    train = engineer_features(train_raw)
    val   = engineer_features(val_raw)

    # Base feature matrices (for type/subtype/office — no median cols)
    base_cat_idx = [BASE_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    X_train_base = train[BASE_FEATURES]
    X_val_base   = val[BASE_FEATURES]

    # --- Resolution hours ---
    mask_tr = train_raw["completion_by_date"].notna()
    mask_v  = val_raw["completion_by_date"].notna()

    res_hours_train = compute_resolution_hours(train_raw[mask_tr]).reset_index(drop=True)
    res_hours_val   = compute_resolution_hours(val_raw[mask_v]).reset_index(drop=True)

    p99 = res_hours_train.quantile(0.99)
    res_hours_train = res_hours_train.clip(lower=0, upper=p99)
    res_hours_val   = res_hours_val.clip(lower=0, upper=p99)

    print(f"\nResolution hours — median={res_hours_train.median():.1f}h  p99={p99:.1f}h")

    # --- Build median lookups from train ---
    print("\nBuilding historical median lookup tables...")
    lookup, med_sect_type, med_sect, med_type, global_median = build_and_attach_medians(
        train_raw[mask_tr].reset_index(drop=True),
        train[mask_tr].reset_index(drop=True),
        res_hours_train,
    )
    print(f"  section×type combos: {len(med_sect_type)}")
    print(f"  sections: {len(med_sect)}  |  types: {len(med_type)}")
    print(f"  global median: {global_median:.1f}h")

    # Attach medians to train and val (for regression model)
    train_res = attach_medians_to_df(
        train[mask_tr].reset_index(drop=True),
        train_raw[mask_tr].reset_index(drop=True),
        med_sect_type, med_sect, med_type, global_median,
    )
    val_res = attach_medians_to_df(
        val[mask_v].reset_index(drop=True),
        val_raw[mask_v].reset_index(drop=True),
        med_sect_type, med_sect, med_type, global_median,
    )

    time_cat_idx = [TIME_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    X_train_time = train_res[TIME_FEATURES]
    X_val_time   = val_res[TIME_FEATURES]

    # -----------------------------------------------------------------------
    # 1. complaint_type
    # -----------------------------------------------------------------------
    model_type, le_type, acc_type = train_classifier(
        X_train_base, train_raw["complaint_type"],
        X_val_base,   val_raw["complaint_type"],
        base_cat_idx, "complaint_type", iterations=200,
    )

    # -----------------------------------------------------------------------
    # 2. complaint_sub_type
    # -----------------------------------------------------------------------
    model_subtype, le_subtype, acc_subtype = train_classifier(
        X_train_base, train_raw["complaint_sub_type"],
        X_val_base,   val_raw["complaint_sub_type"],
        base_cat_idx, "complaint_sub_type", iterations=200,
    )

    # -----------------------------------------------------------------------
    # 3. office routing — balanced weights to fix Section Office domination
    # -----------------------------------------------------------------------
    model_office, le_office, acc_office = train_classifier(
        X_train_base, train_raw["office_that_resolved_it"],
        X_val_base,   val_raw["office_that_resolved_it"],
        base_cat_idx, "office_routing", iterations=200, balanced=True,
    )

    # -----------------------------------------------------------------------
    # 4. Resolution time — with median features
    # -----------------------------------------------------------------------
    model_time, mae_time = train_regressor(
        X_train_time, res_hours_train.values,
        X_val_time,   res_hours_val.values,
        time_cat_idx, "resolution_time", iterations=300,
    )

    # -----------------------------------------------------------------------
    # Breach risk evaluation
    # -----------------------------------------------------------------------
    print("\n--- Evaluating breach risk on val ---")
    pred_hours_val = model_time.predict(X_val_time).clip(min=0)
    val_types_res  = val_raw[mask_v]["complaint_type"].reset_index(drop=True)
    actual_breach  = compute_breach_flag(res_hours_val, val_types_res)
    pred_breach    = compute_breach_flag(pd.Series(pred_hours_val), val_types_res)
    sla_map        = val_types_res.map(SLA_HOURS).fillna(DEFAULT_SLA_HOURS)
    risk_score     = pred_hours_val / sla_map.values

    try:
        prauc = roc_auc_score(actual_breach, risk_score)
        print(f"Breach risk ROC-AUC: {prauc:.4f}")
    except Exception as e:
        print(f"Could not compute ROC-AUC: {e}")

    breach_acc = accuracy_score(actual_breach, pred_breach)
    print(f"Breach flag accuracy: {breach_acc:.4f}")

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    print("\nSaving models...")
    joblib.dump(model_type,    MODEL_DIR / "model_type.pkl")
    joblib.dump(le_type,       MODEL_DIR / "le_type.pkl")
    joblib.dump(model_subtype, MODEL_DIR / "model_subtype.pkl")
    joblib.dump(le_subtype,    MODEL_DIR / "le_subtype.pkl")
    joblib.dump(model_office,  MODEL_DIR / "model_office.pkl")
    joblib.dump(le_office,     MODEL_DIR / "le_office.pkl")
    joblib.dump(model_time,    MODEL_DIR / "model_time.pkl")

    # Save median lookups
    joblib.dump({
        "med_sect_type":  med_sect_type,
        "med_sect":       med_sect,
        "med_type":       med_type,
        "global_median":  global_median,
    }, MODEL_DIR / "median_lookup.pkl")

    meta = {
        "features":          BASE_FEATURES,
        "time_features":     TIME_FEATURES,
        "cat_features":      CATEGORICAL_FEATURES,
        "numeric_features":  NUMERIC_FEATURES,
        "base_cat_indices":  base_cat_idx,
        "time_cat_indices":  time_cat_idx,
        "sla_hours":         SLA_HOURS,
        "default_sla_hours": DEFAULT_SLA_HOURS,
        "res_time_p99":      float(p99),
        "global_median":     global_median,
        "metrics": {
            "complaint_type_accuracy":    round(acc_type, 4),
            "complaint_subtype_accuracy": round(acc_subtype, 4),
            "office_accuracy":            round(acc_office, 4),
            "resolution_time_mae_hours":  round(mae_time, 4),
        },
        "trained_at": datetime.now().isoformat(),
    }
    with open(MODEL_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n=== Training complete ===")
    print(json.dumps(meta["metrics"], indent=2))


if __name__ == "__main__":
    main()
