"""End-to-end pipeline test — run with: python test_pipeline.py"""
from predict import predict

TESTS = [
    ("Urban power outage, Call Centre", dict(
        source="Call Centre",
        circle_name="Electrical Circle - I ,Bhubaneswar",
        division_name="BCDD-2 ,BHUBANESWAR",
        sub_division_name="PERIPHERI",
        section_name="CS PUR 2",
        segment_rural_urban="URBAN",
        category="DOM_OTH",
        complaint_date="2026-02-15",
        complaint_time="09:30:00",
    )),
    ("Rural meter fault, Mobile App", dict(
        source="Mobile Application",
        circle_name="Electrical Circle,Cuttack",
        division_name="SED , SALIPUR",
        sub_division_name="MAHANGA",
        section_name="Mahanga Sec Off",
        segment_rural_urban="RURAL",
        category="DOM_OTH",
        complaint_date="2026-02-20",
        complaint_time="14:00:00",
    )),
    ("Commercial billing, Website", dict(
        source="Website",
        circle_name="Electrical Circle - II ,Bhubaneswar",
        division_name="SED,KHURDA",
        sub_division_name="KHURDA S/D",
        section_name="KHURDA SEC",
        segment_rural_urban="URBAN",
        category="LT_GENPRPS",
        complaint_date="2026-03-01",
        complaint_time="11:00:00",
    )),
    ("Night emergency, IVRS rural", dict(
        source="IVRS",
        circle_name="Electrical Circle,Paradeep",
        division_name="KED1,KENDRAPARA",
        sub_division_name="KENDRAPARA S/D",
        section_name="KENDRAPARA 1",
        segment_rural_urban="RURAL",
        category="DOM_OTH",
        complaint_date="2026-02-10",
        complaint_time="23:45:00",
    )),
    ("HT Industrial weekend, WhatsApp", dict(
        source="WhatsApp",
        circle_name="Electrical Circle,Dhenkanal",
        division_name="SED,DHENKANAL",
        sub_division_name="DHENKANAL S/D",
        section_name="DHENKANAL SEC",
        segment_rural_urban="URBAN",
        category="HT_IND_M",
        complaint_date="2026-03-07",
        complaint_time="08:00:00",
    )),
    ("Unknown section (unseen at train time)", dict(
        source="Call Centre",
        circle_name="Electrical Circle - I ,Bhubaneswar",
        division_name="BCDD-2 ,BHUBANESWAR",
        sub_division_name="PERIPHERI",
        section_name="UNKNOWN_SECTION_XYZ",
        segment_rural_urban="URBAN",
        category="DOM_OTH",
        complaint_date="2026-02-15",
        complaint_time="09:30:00",
    )),
]

PASS = 0
FAIL = 0

for name, kwargs in TESTS:
    try:
        r = predict(**kwargs)

        top_type   = r["complaint_type"][0]
        top_sub    = r["complaint_sub_type"][0]
        top_office = r["office_routing"][0]

        # Sanity checks
        assert 0.0 <= top_type["confidence"] <= 1.0,   "type confidence out of range"
        assert 0.0 <= top_sub["confidence"] <= 1.0,    "subtype confidence out of range"
        assert 0.0 <= top_office["confidence"] <= 1.0, "office confidence out of range"
        assert r["resolution_hours"] >= 0,             "negative resolution hours"
        assert 0.0 <= r["breach_risk"] <= 1.0,         "breach risk out of range"
        assert isinstance(r["breach_flag"], bool),     "breach_flag not bool"
        assert r["sla_hours"] > 0,                     "sla_hours not positive"
        assert len(r["complaint_type"]) == 3,          "expected 3 type predictions"
        assert len(r["office_routing"]) == 3,          "expected 3 office predictions"

        # Check confidences sum to ~1 (top-3 won't sum exactly but top-1 must be highest)
        confs = [p["confidence"] for p in r["complaint_type"]]
        assert confs[0] >= confs[1] >= confs[2],       "type predictions not sorted by confidence"

        office_confs = [p["confidence"] for p in r["office_routing"]]
        assert office_confs[0] >= office_confs[1],     "office predictions not sorted"

        status = "PASS"
        PASS += 1
    except Exception as e:
        status = f"FAIL — {e}"
        FAIL += 1
        r = None

    print(f"[{status}] {name}")
    if r:
        print(f"         type:       {r['complaint_type'][0]['label']} ({r['complaint_type'][0]['confidence']*100:.0f}%)")
        print(f"         office:     {r['office_routing'][0]['label']} ({r['office_routing'][0]['confidence']*100:.0f}%)")
        print(f"         resolution: {r['resolution_label']}  (SLA: {int(r['sla_hours'])}h)")
        print(f"         breach:     {'YES' if r['breach_flag'] else 'NO'}  risk={r['breach_risk']*100:.0f}%")
    print()

print(f"Results: {PASS} passed, {FAIL} failed")
