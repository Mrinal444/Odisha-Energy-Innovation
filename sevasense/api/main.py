"""
SevaSense — FastAPI Backend
Run with:  uvicorn api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from datetime import date, time
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))
from predict import predict, _load_artifacts


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm: load all models into the lru_cache before first request
    _load_artifacts()
    yield


app = FastAPI(
    title="SevaSense API",
    description="Consumer Grievance Intelligence System — Odisha Energy Innovation Hackathon 2027",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ComplaintRequest(BaseModel):
    source: str = Field(..., example="Call Centre",
        description="Channel: Call Centre, IVRS, Mobile Application, Website, etc.")
    circle_name: str = Field(..., example="Electrical Circle - I ,Bhubaneswar")
    division_name: str = Field(..., example="BCDD-2 ,BHUBANESWAR")
    sub_division_name: str = Field(..., example="PERIPHERI")
    section_name: str = Field(..., example="CS PUR 2")
    segment_rural_urban: str = Field(..., example="URBAN")
    category: str = Field(..., example="DOM_OTH")
    complaint_date: str = Field(..., example="2026-02-15",
        description="Date the complaint was registered (YYYY-MM-DD)")
    complaint_time: str = Field(..., example="09:30:00",
        description="Time the complaint was registered (HH:MM:SS)")


class PredictionLabel(BaseModel):
    label: str
    confidence: float


class PredictionResponse(BaseModel):
    complaint_type: list[PredictionLabel]
    complaint_sub_type: list[PredictionLabel]
    office_routing: list[PredictionLabel]
    resolution_hours: float
    resolution_label: str
    breach_risk: float
    breach_flag: bool
    sla_hours: float
    model_metrics: dict


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": "SevaSense"}


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict_complaint(req: ComplaintRequest):
    try:
        result = predict(
            source=req.source,
            circle_name=req.circle_name,
            division_name=req.division_name,
            sub_division_name=req.sub_division_name,
            section_name=req.section_name,
            segment_rural_urban=req.segment_rural_urban,
            category=req.category,
            complaint_date=req.complaint_date,
            complaint_time=req.complaint_time,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/options", tags=["reference"])
def get_options():
    """
    Returns the known categorical values from training data,
    for populating dropdowns in a UI.
    """
    return {
        "source": [
            "Call Centre",
            "IVRS",
            "Mobile Application",
            "Fuse Call Centre",
            "Customer Care Centre",
            "Website",
            "Chat Bot",
            "Social Media",
            "E-Mail",
            "WhatsApp",
        ],
        "circle_name": [
            "Electrical Circle - I ,Bhubaneswar",
            "Electrical Circle - II ,Bhubaneswar",
            "Electrical Circle,Cuttack",
            "Electrical Circle,Paradeep",
            "Electrical Circle,Dhenkanal",
        ],
        "segment_rural_urban": ["URBAN", "RURAL"],
        "category": [
            "DOM_OTH",
            "LT_GENPRPS",
            "LT_PMP_AGR",
            "LT_ALD_AGR",
            "SIP<22KVA",
            "LT_SPBLPRS",
            "MIP<110KVA",
            "HT_IND_M",
            "HTGNPR<110",
            "BLKSUP_DOM",
            "DKJ",
            "HT_ALD_AGR",
            "HTSPPBLPRS",
            "HT_IP_AGRI",
            "HT_PWWSP",
            "LT_PWWSPMP",
            "LT_AGR_IND",
            "LT_PUB_LIT",
            "HTMLFT<110",
            "LTOWNC<110",
            "HT_ALAG_IN",
            "LT_EV",
            "HT_LRG_IND",
            "HTGNPR>110",
            "LTGNPR>110",
        ],
    }
