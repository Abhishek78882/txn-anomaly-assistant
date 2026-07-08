"""
app.py — Phase 6 Streamlit demo for the Transaction Anomaly Detection &
Diagnostic Assistant.

This app only reads pre-computed JSON outputs (detection results, evidence
packs, diagnoses) and calls the Phase 5 diagnosis/Q&A functions, which
themselves only ever see evidence packs — never raw transactions. This file
adds no detection or evidence logic of its own; it is a display + Q&A layer.

Run:
  streamlit run app.py
"""

import json

import pandas as pd
import streamlit as st

from src.config import (
    DETECTION_SUMMARY_PATH,
    INJECTED_VS_DETECTED_PATH,
    DIAGNOSES_PATH,
)
from src.evidence import load_incidents
from src.llm_diagnosis import (
    GEMINI_API_KEY,
    get_evidence_pack,
    answer_question,
    diagnose_incident,
)

# ---------------------------------------------------------------------------
# Data loading (cached — these files are static within a session)
# ---------------------------------------------------------------------------

def _load_json(path: str):
    with open(path) as f:
        return json.load(f)


@st.cache_data
def cached_incidents():
    return load_incidents()


@st.cache_data
def cached_detection_summary():
    return _load_json(DETECTION_SUMMARY_PATH)


@st.cache_data
def cached_injected_vs_detected():
    return _load_json(INJECTED_VS_DETECTED_PATH)


@st.cache_data
def cached_diagnoses():
    try:
        return _load_json(DIAGNOSES_PATH)
    except FileNotFoundError:
        return []


# ---------------------------------------------------------------------------
# Small render helpers
# ---------------------------------------------------------------------------

BDA_METRICS = [
    ("txn_count", "Txn count"),
    ("approval_rate", "Approval rate"),
    ("decline_rate", "Decline rate"),
    ("fraud_rate_bps", "Fraud rate (bps)"),
    ("avg_ticket_size", "Avg ticket size"),
    ("technical_decline_rate", "Technical decline rate"),
    ("risk_decline_rate", "Risk decline rate"),
    ("account_decline_rate", "Account decline rate"),
]


def build_bda_table(bda: dict) -> pd.DataFrame:
    rows = []
    for key, label in BDA_METRICS:
        row = {"Metric": label}
        for period, col in (("before", "Before"), ("during", "During"), ("after", "After")):
            entry = bda.get(period)
            row[col] = entry.get(key) if isinstance(entry, dict) else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("Metric")


def period_caveats(bda: dict) -> list[str]:
    notes = []
    for period, label in (("before", "Before"), ("during", "During"), ("after", "After")):
        entry = bda.get(period)
        if isinstance(entry, dict):
            if entry.get("insufficient_data"):
                notes.append(f"{label} period: {entry.get('reason', 'insufficient data')}.")
            elif entry.get("error"):
                notes.append(f"{label} period: {entry.get('error')}.")
    if bda.get("clipped_periods"):
        notes.append(f"Clipped to available data range: {', '.join(bda['clipped_periods'])}.")
    return notes


def build_decline_code_table(dce: dict) -> pd.DataFrame:
    codes = dce.get("top_codes", [])
    if not codes:
        return pd.DataFrame()
    df = pd.DataFrame(codes)
    df["share"] = (df["share"] * 100).round(2)
    df = df.rename(columns={"code": "Code", "count": "Count", "share": "Share (%)", "family": "Family"})
    return df[["Code", "Count", "Share (%)", "Family"]]


def _flatten_stats(stats: dict) -> dict:
    return {k: v for k, v in stats.items() if k != "decline_code_mix" and not isinstance(v, dict)}


def render_control_comparison(cc: dict) -> None:
    st.write(cc.get("interpretation", "No interpretation available."))
    cc_type = cc.get("type")

    if cc_type in ("three_ds_failure_control", "card_testing_control"):
        rows = []
        affected = cc.get("affected", {})
        if affected:
            rows.append({"Group": affected.get("description", "Affected"), **_flatten_stats(affected.get("stats", {}))})
        for ctrl in cc.get("controls", []):
            rows.append({"Group": ctrl.get("description", "Control"), **_flatten_stats(ctrl.get("stats", {}))})
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Group"), use_container_width=True)

    elif cc_type == "outage_breadth_control":
        st.metric(
            "Affected segments",
            f"{cc.get('affected_segment_count')} / {cc.get('total_segment_count')} "
            f"({cc.get('affected_pct_of_all_segments')}%)",
        )

    elif cc_type == "benign_spike_control":
        during = cc.get("during", {})
        if during:
            st.dataframe(pd.DataFrame([_flatten_stats(during)]), use_container_width=True)


def build_segment_evidence_table(segment_evidence: list) -> pd.DataFrame:
    rows = []
    for s in segment_evidence:
        seg = s.get("segment", {})
        seg_label = f"{seg.get('mcc')} / {seg.get('country')} / {seg.get('channel')} / {seg.get('auth_type')}"
        window = s.get("window", {})
        rows.append({
            "Segment": seg_label,
            "Metric": s.get("metric"),
            "Observed": s.get("observed"),
            "Expected": s.get("expected"),
            "Deviation %": s.get("deviation_pct"),
            "Z-score": s.get("zscore"),
            "Window": f"{window.get('start', '')} to {window.get('end', '')}",
        })
    return pd.DataFrame(rows)


def build_primary_metric_table(pms: dict) -> pd.DataFrame:
    rows = []
    for metric, stats in pms.items():
        rows.append({
            "Metric": metric,
            "Observed": stats.get("observed"),
            "Expected": stats.get("expected"),
            "Abs delta": stats.get("absolute_delta"),
            "% delta": stats.get("percent_delta"),
        })
    return pd.DataFrame(rows).set_index("Metric")


PROMO_STATUS_LABELS = {
    "suppressed_or_low_severity": ("success", "Correctly suppressed (no false alarm)"),
    "false_alarm_risk": ("warning", "False alarm raised on the benign promo window"),
}

CAUSE_DISPLAY_ORDER = [
    "issuer_processor_outage",
    "card_testing_fraud_attack",
    "three_ds_failure",
    "benign_volume_spike",
    "other_minor_signals",
]


def _cause_sort_key(inc: dict) -> int:
    cause = inc.get("candidate_cause_flag", "")
    return CAUSE_DISPLAY_ORDER.index(cause) if cause in CAUSE_DISPLAY_ORDER else len(CAUSE_DISPLAY_ORDER)


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Transaction Anomaly Detection & Diagnostic Assistant", layout="wide")

st.title("Transaction Anomaly Detection & Diagnostic Assistant")
st.caption("Explainable anomaly detection + grounded GenAI diagnosis for issuer-side payment operations.")
st.caption("Workflow: detection produces incidents, evidence packs ground the facts, Gemini explains the selected evidence.")

# ---------------------------------------------------------------------------
# Load data (fail loudly but cleanly if Phases 1-5 haven't been run)
# ---------------------------------------------------------------------------

try:
    incidents = cached_incidents()
    detection_summary = cached_detection_summary()
    injected_vs_detected = cached_injected_vs_detected()
    diagnoses_by_id = {d["incident_id"]: d for d in cached_diagnoses()}
except FileNotFoundError as exc:
    st.error(
        f"Missing data file: {exc}. Run the Phase 1-4 pipelines first "
        "(`python -m src.data_gen`, `python -m src.detection`, `python -m src.evidence`)."
    )
    st.stop()

if not incidents:
    st.warning("No incidents found in data/incidents.json.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.header("Incident")
ordered_incidents = sorted(incidents, key=_cause_sort_key)
incident_options = {f"{inc['title']} ({inc['incident_id']})": inc["incident_id"] for inc in ordered_incidents}
selected_label = st.sidebar.selectbox("Select an incident", list(incident_options.keys()))
selected_incident_id = incident_options[selected_label]

st.sidebar.header("Options")
use_llm_toggle = st.sidebar.toggle(
    "Use live Gemini for Q&A if API key is available",
    value=bool(GEMINI_API_KEY),
    disabled=not bool(GEMINI_API_KEY),
)
if not GEMINI_API_KEY:
    st.sidebar.caption("No GEMINI_API_KEY detected — Q&A and diagnosis will use the rule-based fallback.")

show_raw_json = st.sidebar.toggle("Show raw evidence JSON", value=False)

st.sidebar.divider()
st.sidebar.info("Detector finds anomalies. LLM explains evidence only.")

# ---------------------------------------------------------------------------
# Overview section
# ---------------------------------------------------------------------------

st.header("Overview")

recall = detection_summary.get("ground_truth_recall", {})
promo_entry = next((r for r in injected_vs_detected if r.get("ground_truth_id") == "PROMO_001"), None)

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total incidents", detection_summary.get("total_incidents", "n/a"))
col2.metric("High severity incidents", detection_summary.get("incidents_by_severity", {}).get("high", 0))
col3.metric(
    "Non-promo recall",
    f"{recall.get('detected', 'n/a')}/{recall.get('total_gt_non_promo', 'n/a')} ({recall.get('recall_pct', 'n/a')}%)",
)
col4.metric(
    "Segment alerts / Incidents",
    f"{detection_summary.get('total_segment_anomalies', 'n/a')} / {detection_summary.get('total_incidents', 'n/a')}",
)
with col5:
    st.caption("Promo false-positive check")
    if promo_entry:
        kind, label = PROMO_STATUS_LABELS.get(promo_entry["status"], ("info", promo_entry["status"]))
        getattr(st, kind)(label)
    else:
        st.info("No promo ground-truth entry found.")

st.divider()

# ---------------------------------------------------------------------------
# Incident detail section
# ---------------------------------------------------------------------------

incident = next(inc for inc in incidents if inc["incident_id"] == selected_incident_id)

st.header("Incident Detail")
detail_col1, detail_col2 = st.columns(2)
with detail_col1:
    st.markdown(f"**Title:** {incident['title']}")
    st.markdown(f"**Severity:** {incident['severity']}")
    st.markdown(f"**Status:** {incident['status']}")
    st.markdown(f"**Candidate cause:** {incident['candidate_cause_flag']}")
with detail_col2:
    st.markdown(f"**Window:** {incident['window']['start']} to {incident['window']['end']}")
    st.markdown(f"**Affected segments:** {incident['affected_segment_count']}")
    st.markdown(f"**Ground truth match:** {incident.get('ground_truth_match') or 'none'}")

scope = incident.get("affected_scope", {})
st.markdown(
    f"**Affected scope:** countries={', '.join(scope.get('countries', []))} | "
    f"mccs={', '.join(scope.get('mccs', []))} | "
    f"channels={', '.join(scope.get('channels', []))} | "
    f"auth_types={', '.join(scope.get('auth_types', []))}"
)

st.divider()

# ---------------------------------------------------------------------------
# Diagnosis section
# ---------------------------------------------------------------------------

st.header("Diagnosis")

diagnosis = diagnoses_by_id.get(selected_incident_id)

if diagnosis is None:
    st.info(
        "No pre-computed diagnosis for this incident (the Phase 5 batch run covers I-001 to I-004). "
        "You can generate one now, grounded only in this incident's evidence pack."
    )
    if st.button("Generate diagnosis now"):
        with st.spinner("Diagnosing..."):
            diagnosis = diagnose_incident(selected_incident_id, use_llm=use_llm_toggle)
        st.session_state[f"diagnosis::{selected_incident_id}"] = diagnosis

diagnosis = st.session_state.get(f"diagnosis::{selected_incident_id}", diagnosis)

if diagnosis:
    source_label = "Gemini (live)" if diagnosis.get("source") == "gemini" else "Rule-based fallback"
    d_col1, d_col2, d_col3 = st.columns(3)
    d_col1.metric("Root cause", diagnosis.get("root_cause", "n/a"))
    d_col2.metric("Confidence", diagnosis.get("confidence", "n/a"))
    d_col3.metric("Source", source_label)
    if diagnosis.get("fallback_reason"):
        st.caption(f"Fallback reason: {diagnosis['fallback_reason']}")

    st.subheader("Executive summary")
    st.write(diagnosis.get("executive_summary", ""))

    ev_col, act_col = st.columns(2)
    with ev_col:
        st.subheader("Key evidence")
        for item in diagnosis.get("key_evidence", []):
            st.markdown(f"- {item}")
    with act_col:
        st.subheader("Recommended actions")
        for item in diagnosis.get("recommended_actions", []):
            st.markdown(f"- {item}")

    assum_col, lim_col = st.columns(2)
    with assum_col:
        st.subheader("Assumptions")
        assumptions = diagnosis.get("assumptions", [])
        if assumptions:
            for item in assumptions:
                st.markdown(f"- {item}")
        else:
            st.caption("None stated.")
    with lim_col:
        st.subheader("Limitations")
        for item in diagnosis.get("limitations", []):
            st.markdown(f"- {item}")

    verifier_warnings = diagnosis.get("verifier_warnings", [])
    if verifier_warnings:
        st.subheader("Verifier warnings")
        for w in verifier_warnings:
            st.warning(w)
    else:
        st.caption("Numeric verifier: no unsupported numeric claims detected.")

st.divider()

# ---------------------------------------------------------------------------
# Evidence section
# ---------------------------------------------------------------------------

st.header("Evidence")

try:
    evidence_pack = get_evidence_pack(selected_incident_id)
except ValueError as exc:
    evidence_pack = None
    st.error(str(exc))

if evidence_pack:
    st.subheader("Primary metric summary")
    pms = evidence_pack.get("primary_metric_summary", {})
    if pms:
        st.dataframe(build_primary_metric_table(pms), use_container_width=True)
    else:
        st.caption("No primary metrics recorded for this incident.")

    st.subheader("Before / During / After")
    bda = evidence_pack.get("before_during_after", {})
    if bda:
        st.dataframe(build_bda_table(bda), use_container_width=True)
        for note in period_caveats(bda):
            st.caption(note)

    st.subheader("Decline code evidence")
    dce = evidence_pack.get("decline_code_evidence", {})
    st.write(
        f"Total declines in window: {dce.get('total_decline_count', 0)} | "
        f"Dominant family: {dce.get('dominant_family') or 'none'}"
    )
    code_table = build_decline_code_table(dce)
    if not code_table.empty:
        st.dataframe(code_table, use_container_width=True)

    st.subheader("Control comparison")
    render_control_comparison(evidence_pack.get("control_comparison", {}))

    with st.expander("Top supporting segment evidence"):
        seg_table = build_segment_evidence_table(evidence_pack.get("segment_evidence", []))
        if not seg_table.empty:
            st.dataframe(seg_table, use_container_width=True)
        else:
            st.caption("No segment-level evidence recorded.")

    if evidence_pack.get("evidence_notes"):
        st.subheader("Evidence notes")
        for note in evidence_pack["evidence_notes"]:
            st.markdown(f"- {note}")

st.divider()

# ---------------------------------------------------------------------------
# Q&A section (chat)
# ---------------------------------------------------------------------------

st.header("Ask a follow-up question")
st.caption(f"Chat is scoped to {incident['title']} ({selected_incident_id}); switching incidents shows a separate history.")

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}

if st.button("Clear chat for this incident"):
    st.session_state.chat_histories[selected_incident_id] = []

chat_history = st.session_state.chat_histories.setdefault(selected_incident_id, [])

if not chat_history:
    with st.chat_message("assistant"):
        st.write("Ask me about this incident's root cause, evidence, controls, or recommended actions.")

for message in chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            if message.get("source"):
                st.caption(f"Source: {message['source']}")
            if message.get("verifier_warnings"):
                with st.expander("Verifier notes"):
                    for w in message["verifier_warnings"]:
                        st.write(w)

user_question = st.chat_input("Ask a follow-up question about this incident")
if user_question:
    chat_history.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Answering from the evidence pack..."):
            qa_result = answer_question(selected_incident_id, user_question, use_llm=use_llm_toggle)
        source_label = "Gemini" if qa_result.get("source") == "gemini" else "fallback"
        verifier_warnings = qa_result.get("verifier_warnings", [])

        st.write(qa_result["answer"])
        st.caption(f"Source: {source_label}")
        if verifier_warnings:
            with st.expander("Verifier notes"):
                for w in verifier_warnings:
                    st.write(w)

    chat_history.append({
        "role": "assistant",
        "content": qa_result["answer"],
        "source": source_label,
        "verifier_warnings": verifier_warnings,
    })

st.divider()

# ---------------------------------------------------------------------------
# Raw evidence section
# ---------------------------------------------------------------------------

if show_raw_json and evidence_pack:
    st.header("Raw Evidence Pack (JSON)")
    st.json(evidence_pack)
