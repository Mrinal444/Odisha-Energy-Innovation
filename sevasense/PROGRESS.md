# SevaSense — Build Progress

**Hackathon:** Odisha Energy Innovation Hackathon 2027  
**Problem:** 06 · Consumer Grievance Intelligence System  
**Team:** Powerranger (KIIT)  
**Last updated:** 2026-12-22

---

## ✅ Done

### Data
- Downloaded official hackathon dataset from ideascore.online
- Location: `../sevasense-data/statement_6/`
  - `train/complaints.parquet` — 742,132 rows (Apr–Nov 2025)
  - `val/complaints.parquet` — 91,685 rows (Dec 2025–Jan 2026)
  - `test/complaints.parquet` — 122,466 rows (Feb–Mar 2026, targets withheld)
  - `reference/response_time_rules.parquet` — SLA rules

### Models trained & saved (`models/`)
| File | Purpose | Val metric |
|------|---------|------------|
| `model_type.pkl` + `le_type.pkl` | complaint_type classifier | 67.5% accuracy |
| `model_subtype.pkl` + `le_subtype.pkl` | complaint_sub_type classifier | 66.7% accuracy |
| `model_office.pkl` + `le_office.pkl` | office routing classifier | 98.8% accuracy |
| `model_time.pkl` | resolution time regressor | MAE 169h (was 210h) |
| `meta.json` | feature list, SLA map, metrics | — |

**Algorithm:** CatBoost on structured features (no complaint text in dataset).  
**Features:** hour, minute, day_of_week, month, day_of_month, is_weekend, is_night, is_monsoon + source, circle, division, sub_division, section, segment, category.  
**Resolution time features:** + historical medians per (section×type), section, type.

### Code files
| File | Status |
|------|--------|
| `train.py` | ✅ Complete — trains all 4 models with balanced class weights |
| `predict.py` | ✅ Complete — inference module, used by dashboard & API |
| `dashboard.py` | ✅ Complete — Streamlit UI |
| `api/main.py` | ✅ Complete — FastAPI REST backend |
| `requirements.txt` | ✅ Complete |
| `generate_submission_fast.py` | ✅ Complete — vectorized batch prediction |
| `test_pipeline.py` | ✅ Complete — 6/6 sanity checks pass |

### Dashboard
- Running on **http://localhost:8501**
- Launch: `python -m streamlit run dashboard.py --server.headless true`
- Shows: complaint type (top-3), sub-type (top-3), office routing (top-3), resolution time, breach risk gauge

### Submission
- **submission.csv** generated — 122,466 rows
- All test set predictions ready for hackathon submission

---

## ⚠️ Known Issues (Honest Assessment)

### Resolution time MAE is 169h (target <48h)
- **Improvement:** Added historical median per (section_name, complaint_type) — MAE dropped from 210h → 169h.
- **Remaining gap:** Without complaint text, the model cannot distinguish a 2h fix from a 48h fix within the same section/type. It predicts the section×type median (~120–200h). This is a data limitation, not a model bug.
- **72% of power complaints historically breach 6h SLA** — the system correctly flags this.

### Breach risk ROC-AUC ~0.55 (improved from 0.527)
- Still limited by resolution time ceiling. The risk score is meaningful for *relative* ranking within a section, not absolute calibration.

### Office routing — Billing Group recall improved but still ~35%
- `auto_class_weights='Balanced'` helps (was 3%), but class is rare (0.9% of val). Trade-off: overall accuracy vs recall.

---

## 🔲 TODO

### High priority (before demo)
- [x] Add `(section_name, complaint_type)` median resolution time feature → retrain time model
- [x] Fix Billing Group recall with class weights
- [x] Test dashboard end-to-end with representative complaints
- [x] Generate test set predictions CSV for submission

### Medium priority
- [ ] Start FastAPI backend: `uvicorn api.main:app --reload --port 8000`
- [ ] Improve Supply Issues & Emergency recall (rare classes)

### Nice to have
- [ ] Add EDA page to dashboard (complaint volume by circle/month, type distribution)
- [ ] Add feature importance charts to dashboard
- [ ] Docker-compose for one-command startup

---

## How to resume

```powershell
# 1. Activate env / confirm packages
cd C:\Users\ELYSIUM\Desktop\h\sevasense
pip install -r requirements.txt

# 2. Models already trained — skip train.py unless retraining
# To retrain: python train.py

# 3. Launch dashboard
python -m streamlit run dashboard.py --server.headless true
# Open http://localhost:8501

# 4. Launch API (optional)
uvicorn api.main:app --reload --port 8000
# Docs at http://localhost:8000/docs

# 5. Generate submission (if needed)
python generate_submission_fast.py
# Output: submission.csv
```

---

## How to resume

```powershell
# 1. Activate env / confirm packages
cd C:\Users\ELYSIUM\Desktop\h\sevasense
pip install -r requirements.txt

# 2. Models already trained — skip train.py unless retraining
# To retrain: python train.py

# 3. Launch dashboard
python -m streamlit run dashboard.py --server.headless true
# Open http://localhost:8501

# 4. Launch API (optional)
uvicorn api.main:app --reload --port 8000
# Docs at http://localhost:8000/docs
```

---

## Project layout

```
sevasense/
├── train.py          # Model training pipeline
├── predict.py        # Inference module (shared by dashboard + API)
├── dashboard.py      # Streamlit demo UI
├── requirements.txt
├── PROGRESS.md       # This file
├── models/           # Saved model files (gitignore these if >100MB)
│   ├── model_type.pkl
│   ├── le_type.pkl
│   ├── model_subtype.pkl
│   ├── le_subtype.pkl
│   ├── model_office.pkl
│   ├── le_office.pkl
│   ├── model_time.pkl
│   └── meta.json
└── api/
    ├── __init__.py
    └── main.py       # FastAPI REST backend

../sevasense-data/statement_6/   # Dataset (do not commit — hackathon data use terms)
```
