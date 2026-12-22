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
    .main .block-container { padding: 2.5rem 3rem; max-width: 1200px; }

    /* Typography */
    h1, h2, h3, h4 { color: #0f172a !important; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; letter-spacing: -0.03em; }
    p, label, div { color: #475569; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }

    /* Cards */
    .intake-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 2rem 2.2rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.03);
        margin-bottom: 1.5rem;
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

    /* Confidence bars */
    .conf-row {
        display: flex;
        align-items: center;
        margin-bottom: 0.6rem;
        gap: 1rem;
    }
    .conf-label { flex: 0 0 210px; font-size: 0.85rem; color: #334155; font-weight: 500; }
    .conf-bar-bg {
        flex: 1;
        background: #f1f5f9;
        border-radius: 6px;
        height: 8px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 6px;
        background: linear-gradient(90deg, #2563eb, #3b82f6);
    }
    .conf-pct { flex: 0 0 48px; font-size: 0.8rem; color: #64748b; text-align: right; font-weight: 600; }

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

    /* Risk gauge */
    .risk-track {
        background: linear-gradient(90deg, #d1fae5 0%, #fef3c7 50%, #fee2e2 100%);
        border-radius: 6px;
        height: 10px;
        position: relative;
        margin: 0.6rem 0;
    }
    .risk-needle {
        position: absolute;
        top: -4px;
        width: 4px;
        height: 18px;
        background: #0f172a;
        border-radius: 2px;
        transform: translateX(-50%);
    }

    /* Dividers */
    .section-header {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #64748b;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
        margin-top: 1.5rem;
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
# Helpers
# ---------------------------------------------------------------------------

def _conf_bars(preds: list, color: str = "#2563eb") -> str:
    rows = []
    for p in preds:
        pct = int(p["confidence"] * 100)
        rows.append(f"""
        <div class="conf-row">
          <span class="conf-label">{p['label']}</span>
          <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{pct}%; background: linear-gradient(90deg,{color},{color}bb);"></div>
          </div>
          <span class="conf-pct">{pct}%</span>
        </div>""")
    return "".join(rows)


def _risk_gauge(risk: float) -> str:
    pct = int(risk * 100)
    color = "#059669" if risk < 0.4 else "#d97706" if risk < 0.75 else "#dc2626"
    return f"""
    <div class="risk-track">
      <div class="risk-needle" style="left:{pct}%; background:{color};"></div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#64748b;margin-top:0.2rem;font-weight:500;">
      <span>Low Risk</span><span>Moderate</span><span>High Breach Risk</span>
    </div>"""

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

    # Form card container
    with st.container():
        st.markdown('<div class="intake-card">', unsafe_allow_html=True)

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
        <div style="margin-bottom:1.5rem;">
          <h1 style="margin:0; font-size:2rem; color:#0f172a; letter-spacing:-0.03em;">⚡ Prediction Summary</h1>
          <p style="color:#64748b; font-size:0.95rem; margin-top:0.25rem;">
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

    # --- Classification & Risk Breakdown (3-Column Bento Layout) ---
    st.markdown('<div class="section-header">Detailed Probabilities & SLA Risk Analysis</div>', unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3, gap="medium")

    with col_a:
        st.markdown("""
        <div class="metric-card" style="min-height: 320px;">
          <div style="font-weight:600; color:#0f172a; margin-bottom:0.8rem; font-size:0.9rem;">🎯 Complaint Type & Sub-Type</div>
        """, unsafe_allow_html=True)
        st.markdown(_conf_bars(result["complaint_type"], "#2563eb"), unsafe_allow_html=True)
        st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)
        st.markdown(_conf_bars(result["complaint_sub_type"], "#4f46e5"), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="metric-card" style="min-height: 320px;">
          <div style="font-weight:600; color:#0f172a; margin-bottom:0.8rem; font-size:0.9rem;">🏢 Office Routing Candidates</div>
        """, unsafe_allow_html=True)
        st.markdown(_conf_bars(result["office_routing"], "#059669"), unsafe_allow_html=True)
        st.markdown("""
          <div style="margin-top:1.5rem; font-size:0.8rem; color:#64748b; line-height:1.4;">
            Routed based on regional section jurisdiction and historical resolution patterns with <strong>98.8% accuracy</strong>.
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_c:
        st.markdown(f"""
        <div class="metric-card" style="min-height: 320px;">
          <div style="font-weight:600; color:#0f172a; margin-bottom:0.8rem; font-size:0.9rem;">⏱ SLA & Deadline Risk Analysis</div>
        """, unsafe_allow_html=True)
        st.markdown(_risk_gauge(breach_risk), unsafe_allow_html=True)
        st.markdown(f"""
          <div style="margin-top:1rem; padding:0.75rem; background:#f8fafc; border-radius:8px; border:1px solid #e2e8f0; font-size:0.8rem;">
            <div style="display:flex; justify-content:space-between; margin-bottom:0.3rem;">
              <span style="color:#64748b;">Est. Resolution:</span>
              <span style="color:#0f172a; font-weight:600;">{result['resolution_hours']:.1f} hrs</span>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:0.3rem;">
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
