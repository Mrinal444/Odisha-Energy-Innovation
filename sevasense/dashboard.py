"""
SevaSense — Streamlit Dashboard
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
    page_title="SevaSense",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Base */
    [data-testid="stAppViewContainer"] { background: #0d0f14; }
    [data-testid="stSidebar"] { background: #12151c; border-right: 1px solid #1e2330; }
    .main .block-container { padding: 1.5rem 2rem; max-width: 1400px; }

    /* Typography */
    h1, h2, h3, h4 { color: #f0f4ff !important; letter-spacing: -0.02em; }
    p, label, div { color: #a8b2cc; }

    /* Accent: electric amber */
    .accent { color: #f5a623; }
    .accent-bg { background: #f5a623; }

    /* Metric cards */
    .metric-card {
        background: #161b27;
        border: 1px solid #1e2a3a;
        border-radius: 10px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 0.6rem;
    }
    .metric-card .label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #5a6480;
        margin-bottom: 0.3rem;
    }
    .metric-card .value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f0f4ff;
        line-height: 1;
    }
    .metric-card .sub {
        font-size: 0.8rem;
        color: #5a6480;
        margin-top: 0.25rem;
    }

    /* Confidence bars */
    .conf-row {
        display: flex;
        align-items: center;
        margin-bottom: 0.45rem;
        gap: 0.75rem;
    }
    .conf-label { flex: 0 0 220px; font-size: 0.82rem; color: #c0c8df; }
    .conf-bar-bg {
        flex: 1;
        background: #1e2535;
        border-radius: 4px;
        height: 8px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 4px;
        background: linear-gradient(90deg, #f5a623, #f7c060);
    }
    .conf-pct { flex: 0 0 44px; font-size: 0.78rem; color: #5a6480; text-align: right; }

    /* Breach badge */
    .badge-breach {
        display: inline-block;
        background: #3d1a1a;
        color: #ff6b6b;
        border: 1px solid #7a2020;
        border-radius: 6px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-safe {
        display: inline-block;
        background: #0d2e1f;
        color: #3ddc84;
        border: 1px solid #1a5c38;
        border-radius: 6px;
        padding: 0.25rem 0.75rem;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Risk gauge track */
    .risk-track {
        background: linear-gradient(90deg, #1a4a2e 0%, #4a3a10 50%, #4a1a1a 100%);
        border-radius: 6px;
        height: 10px;
        position: relative;
        margin: 0.4rem 0;
    }
    .risk-needle {
        position: absolute;
        top: -4px;
        width: 4px;
        height: 18px;
        background: #f5a623;
        border-radius: 2px;
        transform: translateX(-50%);
    }

    /* Section headers */
    .section-header {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #3a4460;
        border-bottom: 1px solid #1e2535;
        padding-bottom: 0.4rem;
        margin-bottom: 0.9rem;
        margin-top: 1.4rem;
    }

    /* Input overrides */
    [data-testid="stSelectbox"] label,
    [data-testid="stDateInput"] label,
    [data-testid="stTimeInput"] label { color: #6a7490 !important; font-size: 0.8rem !important; }

    /* Streamlit metric override */
    [data-testid="metric-container"] {
        background: #161b27;
        border: 1px solid #1e2a3a;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #f0f4ff; }
    [data-testid="metric-container"] [data-testid="stMetricLabel"] { color: #5a6480; }

    /* Divider */
    hr { border-color: #1e2535; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Known options (mirrors api/main.py)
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

# Division / sub-division / section combos sampled from training data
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

def _conf_bars(preds: list, color: str = "#f5a623") -> str:
    rows = []
    for p in preds:
        pct = int(p["confidence"] * 100)
        rows.append(f"""
        <div class="conf-row">
          <span class="conf-label">{p['label']}</span>
          <div class="conf-bar-bg">
            <div class="conf-bar-fill" style="width:{pct}%; background: linear-gradient(90deg,{color},{color}cc);"></div>
          </div>
          <span class="conf-pct">{pct}%</span>
        </div>""")
    return "".join(rows)


def _risk_gauge(risk: float) -> str:
    pct = int(risk * 100)
    color = "#3ddc84" if risk < 0.4 else "#f5a623" if risk < 0.75 else "#ff6b6b"
    return f"""
    <div class="risk-track">
      <div class="risk-needle" style="left:{pct}%; background:{color};"></div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:0.68rem;color:#3a4460;margin-top:0.15rem;">
      <span>Low</span><span>Medium</span><span>High</span>
    </div>"""


def _models_loaded() -> bool:
    model_dir = Path(__file__).parent / "models"
    return (model_dir / "meta.json").exists()


# ---------------------------------------------------------------------------
# Sidebar — complaint intake form
# ---------------------------------------------------------------------------

def render_sidebar():
    st.sidebar.markdown("""
    <div style="margin-bottom:1.4rem;">
      <div style="font-size:1.3rem;font-weight:700;color:#f0f4ff;letter-spacing:-0.02em;">
        ⚡ SevaSense
      </div>
      <div style="font-size:0.75rem;color:#3a4460;margin-top:0.2rem;">
        Consumer Grievance Intelligence
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown('<div class="section-header">Complaint Intake</div>', unsafe_allow_html=True)

    source = st.sidebar.selectbox("Channel", SOURCES, index=0)

    circle = st.sidebar.selectbox("Circle", list(LOCATION_TREE.keys()), index=0)

    divisions = list(LOCATION_TREE[circle].keys())
    division  = st.sidebar.selectbox("Division", divisions, index=0)

    sub_divs    = list(LOCATION_TREE[circle][division].keys())
    sub_div     = st.sidebar.selectbox("Sub-Division", sub_divs, index=0)

    sections    = LOCATION_TREE[circle][division][sub_div]
    section     = st.sidebar.selectbox("Section", sections, index=0)

    segment     = st.sidebar.selectbox("Segment", SEGMENTS, index=0)
    category    = st.sidebar.selectbox(
        "Consumer Category",
        CATEGORIES,
        format_func=lambda x: CATEGORY_LABELS.get(x, x),
        index=0,
    )

    st.sidebar.markdown('<div class="section-header">Date & Time</div>', unsafe_allow_html=True)

    complaint_date = st.sidebar.date_input(
        "Complaint Date",
        value=date(2026, 2, 15),
        min_value=date(2026, 2, 1),
        max_value=date(2026, 3, 31),
    )
    complaint_time = st.sidebar.time_input(
        "Complaint Time",
        value=datetime.strptime("09:30:00", "%H:%M:%S").time(),
        step=300,
    )

    run = st.sidebar.button("⚡ Analyse Complaint", use_container_width=True, type="primary")

    return {
        "source":              source,
        "circle_name":         circle,
        "division_name":       division,
        "sub_division_name":   sub_div,
        "section_name":        section,
        "segment_rural_urban": segment,
        "category":            category,
        "complaint_date":      complaint_date.strftime("%Y-%m-%d"),
        "complaint_time":      complaint_time.strftime("%H:%M:%S"),
        "run":                 run,
    }


# ---------------------------------------------------------------------------
# Main panel — results
# ---------------------------------------------------------------------------

def render_results(result: dict, inputs: dict):
    top_type    = result["complaint_type"][0]["label"]
    top_office  = result["office_routing"][0]["label"]
    top_conf    = result["complaint_type"][0]["confidence"]
    res_label   = result["resolution_label"]
    breach_flag = result["breach_flag"]
    breach_risk = result["breach_risk"]
    sla_hours   = result["sla_hours"]

    # --- Top KPIs ---
    st.markdown('<div class="section-header">Prediction Summary</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Complaint Type</div>
          <div class="value" style="font-size:1.1rem;">{top_type}</div>
          <div class="sub">{int(top_conf*100)}% confidence</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Route To</div>
          <div class="value" style="font-size:1.1rem;">{top_office}</div>
          <div class="sub">{int(result['office_routing'][0]['confidence']*100)}% confidence</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Expected Resolution</div>
          <div class="value">{res_label}</div>
          <div class="sub">SLA: {int(sla_hours)}h</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        badge = '<span class="badge-breach">⚠ BREACH RISK</span>' if breach_flag \
                else '<span class="badge-safe">✓ Within SLA</span>'
        st.markdown(f"""
        <div class="metric-card">
          <div class="label">Deadline Status</div>
          <div class="value" style="font-size:1.1rem;margin-bottom:0.4rem;">{badge}</div>
          <div class="sub">Risk score: {int(breach_risk*100)}%</div>
        </div>""", unsafe_allow_html=True)

    # --- Risk gauge + detail columns ---
    st.markdown('<div class="section-header">Detail</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1])

    with left:
        st.markdown("**Complaint Classification**")
        st.markdown(_conf_bars(result["complaint_type"], "#f5a623"), unsafe_allow_html=True)
        st.markdown("**Sub-Type**")
        st.markdown(_conf_bars(result["complaint_sub_type"], "#7c8fff"), unsafe_allow_html=True)

    with right:
        st.markdown("**Office Routing**")
        st.markdown(_conf_bars(result["office_routing"], "#3ddc84"), unsafe_allow_html=True)

        st.markdown("**Deadline Risk**")
        st.markdown(_risk_gauge(breach_risk), unsafe_allow_html=True)
        st.markdown(f"""
        <div style="margin-top:0.75rem;padding:0.75rem 1rem;background:#161b27;
             border-radius:8px;border:1px solid #1e2535;font-size:0.82rem;">
          <span style="color:#5a6480;">Predicted:</span>
          <span style="color:#f0f4ff;font-weight:600;"> {result['resolution_hours']:.1f} hrs</span>
          &nbsp;&nbsp;
          <span style="color:#5a6480;">SLA:</span>
          <span style="color:#f0f4ff;font-weight:600;"> {int(sla_hours)} hrs</span>
          &nbsp;&nbsp;
          <span style="color:#5a6480;">Ratio:</span>
          <span style="color:{'#ff6b6b' if breach_flag else '#3ddc84'};font-weight:600;">
            {result['resolution_hours']/sla_hours:.2f}×
          </span>
        </div>""", unsafe_allow_html=True)

    # --- Model metrics footer ---
    st.markdown('<div class="section-header" style="margin-top:2rem;">Model Performance (Val Set)</div>',
                unsafe_allow_html=True)
    m = result["model_metrics"]
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Type Accuracy",    f"{m.get('complaint_type_accuracy', 0):.1%}")
    mc2.metric("Sub-Type Accuracy",f"{m.get('complaint_subtype_accuracy', 0):.1%}")
    mc3.metric("Routing Accuracy", f"{m.get('office_accuracy', 0):.1%}")
    mc4.metric("Resolution MAE",   f"{m.get('resolution_time_mae_hours', 0):.1f} hrs")


# ---------------------------------------------------------------------------
# Not-trained state
# ---------------------------------------------------------------------------

def render_untrained():
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;">
      <div style="font-size:3rem;margin-bottom:1rem;">⚡</div>
      <h2 style="color:#f0f4ff;">Models not trained yet</h2>
      <p style="color:#5a6480;max-width:420px;margin:0 auto 1.5rem;">
        Run the training pipeline first, then reload this dashboard.
      </p>
      <div style="background:#161b27;border:1px solid #1e2535;border-radius:10px;
           padding:1rem 1.5rem;display:inline-block;text-align:left;font-family:monospace;
           font-size:0.85rem;color:#f5a623;">
        cd sevasense<br>python train.py
      </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Idle / welcome state
# ---------------------------------------------------------------------------

def render_welcome():
    st.markdown("""
    <div style="padding:3rem 2rem 1rem;">
      <div style="display:flex;align-items:flex-end;gap:0.75rem;margin-bottom:0.5rem;">
        <span style="font-size:2.2rem;line-height:1;">⚡</span>
        <h1 style="margin:0;font-size:2rem;color:#f0f4ff;letter-spacing:-0.03em;">SevaSense</h1>
      </div>
      <p style="color:#5a6480;font-size:1rem;max-width:560px;">
        Consumer Grievance Intelligence System &mdash; Odisha Energy Innovation Hackathon 2027
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">What this system predicts</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    r2c1, r2c2 = st.columns(2)

    for col, icon, title, body in [
        (r1c1, "🗂", "Complaint Classification",
         "Identifies the type and sub-type of complaint from channel, location, category and time features."),
        (r1c2, "🏢", "Office Routing",
         "Predicts which office should handle the complaint — Section Office, Meter Management, or Billing."),
        (r2c1, "⏱", "Resolution Time",
         "Estimates how long resolution will take, in hours or days, based on historical patterns."),
        (r2c2, "🚨", "Deadline Risk",
         "Flags complaints likely to miss their SLA deadline so officers can prioritise before breach occurs."),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card" style="min-height:110px;">
              <div style="font-size:1.5rem;margin-bottom:0.5rem;">{icon}</div>
              <div style="font-size:0.9rem;font-weight:600;color:#f0f4ff;margin-bottom:0.3rem;">{title}</div>
              <div style="font-size:0.8rem;color:#5a6480;line-height:1.5;">{body}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:1.5rem;padding:0.9rem 1.2rem;background:#161b27;
         border:1px solid #1e2535;border-radius:10px;font-size:0.82rem;color:#5a6480;">
      ← Fill in the complaint details in the sidebar and click <strong style="color:#f5a623;">Analyse Complaint</strong>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    inputs = render_sidebar()

    if not _models_loaded():
        render_untrained()
        return

    if not inputs["run"]:
        if "last_result" not in st.session_state:
            render_welcome()
            return
        # Re-render last result without re-running prediction
        render_results(st.session_state["last_result"], st.session_state["last_inputs"])
        return

    with st.spinner("Running inference…"):
        try:
            result = predict(
                source=inputs["source"],
                circle_name=inputs["circle_name"],
                division_name=inputs["division_name"],
                sub_division_name=inputs["sub_division_name"],
                section_name=inputs["section_name"],
                segment_rural_urban=inputs["segment_rural_urban"],
                category=inputs["category"],
                complaint_date=inputs["complaint_date"],
                complaint_time=inputs["complaint_time"],
            )
            st.session_state["last_result"] = result
            st.session_state["last_inputs"] = inputs
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return

    render_results(result, inputs)


if __name__ == "__main__":
    main()
