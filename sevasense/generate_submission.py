"""
SevaSense — Batch Prediction for Test Set
Generates submission CSV for hackathon.
Run with: python generate_submission.py
"""

import sys
from pathlib import Path
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from predict import predict

DATA_DIR = Path(__file__).parent.parent / "sevasense-data" / "statement_6"
TEST_PATH = DATA_DIR / "test" / "complaints.parquet"
OUTPUT_PATH = Path(__file__).parent / "submission.csv"


def main():
    print("Loading test data...")
    test_df = pd.read_parquet(TEST_PATH)
    print(f"  Test rows: {len(test_df):,}")

    results = []

    print("Running predictions...")
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Predicting"):
        r = predict(
            source=row["source"],
            circle_name=row["circle_name"],
            division_name=row["division_name"],
            sub_division_name=row["sub_division_name"],
            section_name=row["section_name"],
            segment_rural_urban=row["segment_rural_urban"],
            category=row["category"],
            complaint_date=row["complaint_date"],
            complaint_time=row["complaint_time"],
        )

        results.append({
            "complaint_id": row["complaint_id"],
            "predicted_complaint_type": r["complaint_type"][0]["label"],
            "predicted_complaint_type_confidence": r["complaint_type"][0]["confidence"],
            "predicted_complaint_sub_type": r["complaint_sub_type"][0]["label"],
            "predicted_complaint_sub_type_confidence": r["complaint_sub_type"][0]["confidence"],
            "predicted_office_routing": r["office_routing"][0]["label"],
            "predicted_office_routing_confidence": r["office_routing"][0]["confidence"],
            "predicted_resolution_hours": r["resolution_hours"],
            "predicted_resolution_label": r["resolution_label"],
            "predicted_breach_risk": r["breach_risk"],
            "predicted_breach_flag": int(r["breach_flag"]),
            "sla_hours": r["sla_hours"],
        })

    submission_df = pd.DataFrame(results)
    submission_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\n✅ Submission saved to {OUTPUT_PATH}")
    print(f"   Rows: {len(submission_df):,}")
    print(f"   Columns: {list(submission_df.columns)}")

    # Quick sanity stats
    print(f"\n--- Sanity check ---")
    print(f"  Breach flag rate: {submission_df['predicted_breach_flag'].mean()*100:.1f}%")
    print(f"  Avg resolution: {submission_df['predicted_resolution_hours'].mean():.1f}h")
    print(f"  Type distribution:")
    print(submission_df["predicted_complaint_type"].value_counts().head(10).to_string())
    print(f"  Office distribution:")
    print(submission_df["predicted_office_routing"].value_counts().to_string())


if __name__ == "__main__":
    main()