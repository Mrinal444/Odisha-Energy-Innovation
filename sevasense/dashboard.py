"""
SevaSense — Streamlit Dashboard (Full Webpage Intake & Prediction Flow)
Run with:  streamlit run dashboard.py
"""

import sys
import json
from pathlib import Path
from datetime import date, datetime

import streamlit as st
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from predict import predict

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SevaSense · Consumer Grievance Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — Clean Minimalist Theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Base Theme */
    [data-testid="stAppViewContainer"] { background: #f8fafc; }
    .main .block-container { padding: 2.5rem 3rem; max-width: 1250px; }

    /* Typography */
    h1, h2, h3, h4 { color: #0f172a !important; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; letter-spacing: -0.03em; }
    p, label, div { color: #475569; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }

    /* Cards */
    .intake-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 2.2rem 2.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02), 0 2px 4px -1px rgba(0, 0, 0, 0.02);
        margin-bottom: 1.5rem;
    }

    /* Primary Button — Modern Electric Indigo */
    button[kind="primary"] {
        background-color: #2563eb !important;
        border-color: #2563eb !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.5rem !important;
        box-shadow: 0 1px 2px 0 rgba(37, 99, 235, 0.2) !important;
        transition: all 0.2s ease !important;
    }
    button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
        border-color: #1d4ed8 !important;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.3) !important;
    }

    /* Bento Equal Height Cards */
    .bento-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.4rem 1.5rem;
        min-height: 390px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.02);
        display: flex;
        flex-direction: column;
        box-sizing: border-box;
    }

    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.02);
    }
    .metric-card .label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #64748b;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .metric-card .value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .metric-card .sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.3rem;
    }

    /* Section Subheadings */
    .form-section-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #2563eb;
        font-weight: 700;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Breach badges */
    .badge-breach {
        display: inline-block;
        background: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
        border-radius: 6px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-safe {
        display: inline-block;
        background: #f0fdf4;
        color: #059669;
        border: 1px solid #bbf7d0;
        border-radius: 6px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Dividers */
    .section-header {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #64748b;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 0.5rem;
        margin-bottom: 1.2rem;
        margin-top: 1.8rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data / Options
# ---------------------------------------------------------------------------
SOURCES = [
    "Call Centre", "IVRS", "Mobile Application", "Fuse Call Centre",
    "Customer Care Centre", "Website", "Chat Bot", "Social Media",
    "E-Mail", "WhatsApp",
]

CIRCLES = [
    "Electrical Circle - I ,Bhubaneswar",
    "Electrical Circle - II ,Bhubaneswar",
    "Electrical Circle,Cuttack",
    "Electrical Circle,Paradeep",
    "Electrical Circle,Dhenkanal",
]

LOCATION_TREE = {
    "Electrical Circle - I ,Bhubaneswar": {
        "BCDD-2 ,BHUBANESWAR": {
            "PERIPHERI":   ["CS PUR 2", "CS PUR 1", "CS KHANDAGIRI"],
            "UNIT-1 S/D":  ["UNIT-1 SEC", "SAHEED NGR SEC"],
            "CHANDRASEKHARPUR S/D": ["CSPUR SEC", "INFOCITY SEC"],
        },
        "BCED-1, BHUBANESWAR": {
            "OLD TOWN S/D": ["OLD TOWN SEC", "SAHIDNAGAR SEC"],
            "RASULGARH S/D": ["RASULGARH SEC", "BOMIKHAL SEC"],
        },
    },
    "Electrical Circle - II ,Bhubaneswar": {
        "SED,KHURDA": {
            "KHURDA S/D": ["KHURDA SEC", "JANKIA SEC"],
            "BHUBANESWAR S/D": ["PATIA SEC", "NAYAPALLI SEC"],
        },
        "SED,PURI": {
            "PURI S/D": ["PURI TOWN SEC", "PURI RURAL SEC"],
        },
    },
    "Electrical Circle,Cuttack": {
        "SED , SALIPUR": {
            "MAHANGA":        ["Mahanga Sec Off", "Salipur Sec"],
            "SALIPUR S/D":    ["SALIPUR SEC", "KENDRAPARA RD SEC"],
        },
        "SED,CUTTACK": {
            "CUTTACK CITY S/D": ["BADAMBADI SEC", "COLLEGE SQUARE SEC"],
            "CHOUDWAR S/D":     ["CHOUDWAR SEC", "ATHAGARH SEC"],
        },
    },
    "Electrical Circle,Paradeep": {
        "KED1,KENDRAPARA": {
            "KENDRAPARA S/D": ["KENDRAPARA 1", "KENDRAPARA 2"],
            "AUL S/D":        ["AUL SEC", "RAJKANIKA SEC"],
        },
        "SED,JAGATSINGHPUR": {
            "JAGATSINGHPUR S/D": ["JAGATSINGHPUR SEC"],
            "PARADEEP S/D":      ["PARADEEP SEC", "KUJANG SEC"],
        },
    },
    "Electrical Circle,Dhenkanal": {
        "SED,DHENKANAL": {
            "DHENKANAL S/D": ["DHENKANAL SEC", "HINDOL SEC"],
            "ANGUL S/D":     ["ANGUL SEC", "NALCO SEC"],
        },
        "SED,ANGUL": {
            "TALCHER S/D": ["TALCHER SEC", "CHHENDIPADA SEC"],
        },
    },
}

SEGMENTS = ["URBAN", "RURAL"]

CATEGORIES = [
    "DOM_OTH", "LT_GENPRPS", "LT_PMP_AGR", "LT_ALD_AGR", "SIP<22KVA",
    "LT_SPBLPRS", "MIP<110KVA", "HT_IND_M", "HTGNPR<110", "BLKSUP_DOM",
    "DKJ", "HT_ALD_AGR", "HTSPPBLPRS", "HT_IP_AGRI", "HT_PWWSP",
    "LT_PWWSPMP", "LT_AGR_IND", "LT_PUB_LIT", "HTMLFT<110", "LTOWNC<110",
    "HT_ALAG_IN", "LT_EV", "HT_LRG_IND", "HTGNPR>110", "LTGNPR>110",
]

CATEGORY_LABELS = {
    "DOM_OTH":     "DOM_OTH — Domestic / Other",
    "LT_GENPRPS":  "LT_GENPRPS — LT General Purpose",
    "LT_PMP_AGR":  "LT_PMP_AGR — LT Pump Agriculture",
    "LT_ALD_AGR":  "LT_ALD_AGR — LT Allied Agriculture",
    "SIP<22KVA":   "SIP<22KVA — Small Industrial",
    "LT_SPBLPRS":  "LT_SPBLPRS — LT Public Purpose",
    "MIP<110KVA":  "MIP<110KVA — Medium Industrial",
    "HT_IND_M":    "HT_IND_M — HT Industrial Medium",
    "HTGNPR<110":  "HTGNPR<110 — HT General Purpose",
    "BLKSUP_DOM":  "BLKSUP_DOM — Bulk Supply Domestic",
    "DKJ":         "DKJ — Deendayal Kisan Jyoti",
}

# ---------------------------------------------------------------------------
# Helpers for HTML-embedded Bento Cards
# ---------------------------------------------------------------------------

def _conf_bars_html(preds: list, color: str = "#2563eb") -> str:
    rows = []
    for p in preds:
        pct = int(p["confidence"] * 100)
        rows.append(
            f'<div style="margin-bottom:0.75rem;">'
            f'<div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:0.25rem;">'
            f'<span style="color:#334155; font-weight:500;">{p["label"]}</span>'
            f'<span style="color:#64748b; font-weight:600;">{pct}%</span>'
            f'</div>'
            f'<div style="background:#f1f5f9; border-radius:4px; height:7px; overflow:hidden;">'
            f'<div style="height:100%; border-radius:4px; width:{pct}%; background:linear-gradient(90deg,{color},{color}bb);"></div>'
            f'</div>'
            f'</div>'
        )
    return "".join(rows)


def _risk_gauge_html(risk: float) -> str:
    pct = int(risk * 100)
    return (
        f'<div style="background:linear-gradient(90deg, #d1fae5 0%, #fef3c7 50%, #fee2e2 100%); border-radius:4px; height:8px; position:relative; margin:1rem 0 0.4rem 0;">'
        f'<div style="position:absolute; top:-4px; width:3px; height:16px; background:#0f172a; border-radius:2px; left:{pct}%; transform:translateX(-50%);"></div>'
        f'</div>'
        f'<div style="display:flex; justify-content:space-between; font-size:0.7rem; color:#64748b; margin-bottom:1rem; font-weight:500;">'
        f'<span>Low Risk</span><span>Moderate</span><span>High Breach Risk</span></div>'
    )

# ---------------------------------------------------------------------------
# PAGE 1: Webpage Complaint Intake Form
# ---------------------------------------------------------------------------

def render_intake_page():
    st.markdown("""
    <div style="margin-bottom:2rem;">
      <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.4rem;">
        <span style="font-size:2.2rem; line-height:1;">⚡</span>
        <h1 style="margin:0; font-size:2.2rem; color:#0f172a; letter-spacing:-0.03em;">SevaSense</h1>
      </div>
      <p style="color:#64748b; font-size:1.05rem; margin:0;">
        Consumer Grievance Intake & Intelligence Portal · Odisha Energy Innovation Hackathon 2027
      </p>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown('<div class="form-section-title">📍 Location & Network Hierarchy</div>', unsafe_allow_html=True)
            circle = st.selectbox("Circle", list(LOCATION_TREE.keys()), index=0)

            divisions = list(LOCATION_TREE[circle].keys())
            division  = st.selectbox("Division", divisions, index=0)

            sub_divs    = list(LOCATION_TREE[circle][division].keys())
            sub_div     = st.selectbox("Sub-Division", sub_divs, index=0)

            sections    = LOCATION_TREE[circle][division][sub_div]
            section     = st.selectbox("Section", sections, index=0)

        with col2:
            st.markdown('<div class="form-section-title">👤 Consumer & Channel Details</div>', unsafe_allow_html=True)
            source = st.selectbox("Intake Channel", SOURCES, index=0)
            segment = st.selectbox("Segment", SEGMENTS, index=0)
            category = st.selectbox(
                "Consumer Category",
                CATEGORIES,
                format_func=lambda x: CATEGORY_LABELS.get(x, x),
                index=0,
            )

            st.markdown('<div class="form-section-title" style="margin-top:1.25rem;">🕒 Registration Timestamp</div>', unsafe_allow_html=True)
            time_col1, time_col2 = st.columns(2)
            with time_col1:
                complaint_date = st.date_input(
                    "Complaint Date",
                    value=date(2026, 2, 15),
                    min_value=date(2025, 1, 1),
                    max_value=date(2030, 12, 31),
                )
            with time_col2:
                complaint_time = st.time_input(
                    "Complaint Time",
                    value=datetime.strptime("09:30:00", "%H:%M:%S").time(),
                    step=300,
                )

        st.markdown('</div>', unsafe_allow_html=True)

        btn_col1, btn_col2, btn_col3 = st.columns([1, 2, 1])
        with btn_col2:
            if st.button("⚡ Analyse Complaint & Predict", use_container_width=True, type="primary"):
                with st.spinner("Processing intelligence pipeline…"):
                    try:
                        res = predict(
                            source=source,
                            circle_name=circle,
                            division_name=division,
                            sub_division_name=sub_div,
                            section_name=section,
                            segment_rural_urban=segment,
                            category=category,
                            complaint_date=complaint_date.strftime("%Y-%m-%d"),
                            complaint_time=complaint_time.strftime("%H:%M:%S"),
                        )
                        st.session_state["result"] = res
                        st.session_state["inputs"] = {
                            "source": source, "circle_name": circle, "division_name": division,
                            "sub_division_name": sub_div, "section_name": section,
                            "segment_rural_urban": segment, "category": category,
                            "complaint_date": complaint_date.strftime("%Y-%m-%d"),
                            "complaint_time": complaint_time.strftime("%H:%M:%S"),
                        }
                        st.session_state["page"] = "results"
                        st.rerun()
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

# ---------------------------------------------------------------------------
# PAGE 2: Prediction Summary & Intelligence View
# ---------------------------------------------------------------------------

def render_results_page():
    result = st.session_state["result"]
    inputs = st.session_state["inputs"]

    # Top Navigation Row
    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        st.markdown("""
        <div style="margin-bottom:1rem;">
          <h1 style="margin:0; font-size:2rem; color:#0f172a; letter-spacing:-0.03em;">⚡ Prediction Summary</h1>
          <p style="color:#64748b; font-size:0.95rem; margin-top:0.2rem;">
            Automated Triage, Office Routing, and SLA Breach Risk Assessment
          </p>
        </div>
        """, unsafe_allow_html=True)
    with top_col2:
        st.markdown("<div style='margin-top:0.4rem;'></div>", unsafe_allow_html=True)
        if st.button("← Back to Intake Form", use_container_width=True):
            st.session_state["page"] = "intake"
            st.rerun()

    top_type    = result["complaint_type"][0]["label"]
    top_office  = result["office_routing"][0]["label"]
    top_conf    = result["complaint_type"][0]["confidence"]
    res_label   = result["resolution_label"]
    breach_flag = result["breach_flag"]
    breach_risk = result["breach_risk"]
    sla_hours   = result["sla_hours"]

    # --- Top KPIs ---
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Complaint Type</div>
          <div class="value" style="font-size:1.15rem; margin-top:0.2rem;">{top_type}</div>
          <div class="sub">{int(top_conf*100)}% model confidence</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Assigned Route</div>
          <div class="value" style="font-size:1.15rem; margin-top:0.2rem;">{top_office}</div>
          <div class="sub">{int(result['office_routing'][0]['confidence']*100)}% routing confidence</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Expected Resolution</div>
          <div class="value">{res_label}</div>
          <div class="sub">Statutory SLA: {int(sla_hours)}h</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        badge = '<span class="badge-breach">⚠ BREACH RISK</span>' if breach_flag \
                else '<span class="badge-safe">✓ Within SLA</span>'
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Deadline Status</div>
          <div class="value" style="font-size:1.1rem; margin-bottom:0.35rem;">{badge}</div>
          <div class="sub">Risk score: {int(breach_risk*100)}%</div>
        </div>""", unsafe_allow_html=True)

    # --- Detailed Probabilities & SLA Risk Analysis (3-Column Bento Card Layout) ---
    st.markdown('<div class="section-header">Detailed Probabilities & SLA Risk Analysis</div>', unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3, gap="medium")

    type_bars_html = _conf_bars_html(result["complaint_type"], "#2563eb")
    subtype_bars_html = _conf_bars_html(result["complaint_sub_type"], "#4f46e5")
    office_bars_html = _conf_bars_html(result["office_routing"], "#059669")
    risk_gauge_html = _risk_gauge_html(breach_risk)

    with col_a:
        st.markdown(f"""
        <div class="metric-card" style="min-height:380px;">
          <div style="font-weight:600; color:#0f172a; margin-bottom:1rem; font-size:0.95rem;">🎯 Complaint Type & Sub-Type</div>
          <div style="font-size:0.75rem; text-transform:uppercase; color:#64748b; font-weight:600; margin-bottom:0.5rem;">Top Complaint Types</div>
          {type_bars_html}
          <div style="font-size:0.75rem; text-transform:uppercase; color:#64748b; font-weight:600; margin:1.2rem 0 0.5rem 0;">Sub-Type Breakdown</div>
          {subtype_bars_html}
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown(f"""
        <div class="metric-card" style="min-height:380px;">
          <div style="font-weight:600; color:#0f172a; margin-bottom:1rem; font-size:0.95rem;">🏢 Office Routing Candidates</div>
          <div style="font-size:0.75rem; text-transform:uppercase; color:#64748b; font-weight:600; margin-bottom:0.5rem;">Assigned Departments</div>
          {office_bars_html}
          <div style="margin-top:2.2rem; font-size:0.8rem; color:#64748b; line-height:1.5; background:#f8fafc; padding:0.85rem; border-radius:8px; border:1px solid #e2e8f0;">
            Routed based on regional section jurisdiction and historical resolution patterns with <strong>98.8% accuracy</strong>.
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_c:
        st.markdown(f"""
        <div class="metric-card" style="min-height:380px;">
          <div style="font-weight:600; color:#0f172a; margin-bottom:1rem; font-size:0.95rem;">⏱ SLA & Deadline Risk Analysis</div>
          <div style="font-size:0.75rem; text-transform:uppercase; color:#64748b; font-weight:600; margin-bottom:0.3rem;">Breach Risk Index</div>
          {risk_gauge_html}
          <div style="margin-top:1.2rem; padding:0.85rem; background:#f8fafc; border-radius:8px; border:1px solid #e2e8f0; font-size:0.8rem;">
            <div style="display:flex; justify-content:space-between; margin-bottom:0.4rem;">
              <span style="color:#64748b;">Est. Resolution:</span>
              <span style="color:#0f172a; font-weight:600;">{result['resolution_hours']:.1f} hrs</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:0.4rem;">
              <span style="color:#64748b;">Statutory SLA:</span>
              <span style="color:#0f172a; font-weight:600;">{int(sla_hours)} hrs</span>
            </div>
            <div style="display:flex; justify-content:space-between;">
              <span style="color:#64748b;">Breach Ratio:</span>
              <span style="color:{'#dc2626' if breach_flag else '#059669'}; font-weight:600;">{result['resolution_hours']/sla_hours:.2f}×</span>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # --- Origin Intake Summary ---
    st.markdown('<div class="section-header" style="margin-top:2rem;">Grievance Origin Metadata</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:1rem 1.4rem; font-size:0.85rem; color:#475569; display:flex; flex-wrap:wrap; gap:1.5rem;">
      <div><span style="color:#64748b;">Section:</span> <strong>{inputs['section_name']}</strong></div>
      <div><span style="color:#64748b;">Division:</span> <strong>{inputs['division_name']}</strong></div>
      <div><span style="color:#64748b;">Circle:</span> <strong>{inputs['circle_name']}</strong></div>
      <div><span style="color:#64748b;">Channel:</span> <strong>{inputs['source']}</strong></div>
      <div><span style="color:#64748b;">Category:</span> <strong>{inputs['category']}</strong></div>
      <div><span style="color:#64748b;">Registered:</span> <strong>{inputs['complaint_date']} {inputs['complaint_time']}</strong></div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Routing
# ---------------------------------------------------------------------------

def main():
    if "page" not in st.session_state:
        st.session_state["page"] = "intake"

    if st.session_state["page"] == "intake":
        render_intake_page()
    else:
        render_results_page()


if __name__ == "__main__":
    main()
