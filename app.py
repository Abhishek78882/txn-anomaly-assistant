"""
app.py — Streamlit demo for the Transaction Anomaly Detection &
Diagnostic Assistant.

This app only reads pre-computed JSON outputs (detection results, evidence
packs, diagnoses) and calls the diagnosis/Q&A functions in src.llm_diagnosis,
which themselves only ever see evidence packs — never raw transactions. This
file adds no detection or evidence logic of its own; it is a display + Q&A
layer, organized into tabs: Overview, Diagnosis, Evidence, Analyst Copilot,
and Architecture.

Run:
  streamlit run app.py
"""

import json
from typing import Optional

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
# Small display helpers
# ---------------------------------------------------------------------------

def _humanize(value: str) -> str:
    return value.replace("_", " ").title() if value else "Unknown"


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
            st.dataframe(pd.DataFrame(rows).set_index("Group"), width="stretch")

    elif cc_type == "outage_breadth_control":
        st.metric(
            "Affected segments",
            f"{cc.get('affected_segment_count')} / {cc.get('total_segment_count')} "
            f"({cc.get('affected_pct_of_all_segments')}%)",
        )

    elif cc_type == "benign_spike_control":
        during = cc.get("during", {})
        if during:
            st.dataframe(pd.DataFrame([_flatten_stats(during)]), width="stretch")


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


def build_incident_overview_table(incidents: list) -> pd.DataFrame:
    rows = []
    for inc in incidents:
        rows.append({
            "Incident ID": inc["incident_id"],
            "Title": inc["title"],
            "Root cause": _humanize(inc.get("candidate_cause_flag", "")),
            "Severity": (inc.get("severity") or "").title(),
            "Status": _humanize(inc.get("status", "")),
            "Window": f"{inc['window']['start']} to {inc['window']['end']}",
        })
    return pd.DataFrame(rows)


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


SEVERITY_BADGE_COLOR = {"high": "red", "medium": "orange", "low": "gray", "investigate": "blue"}
SOURCE_BADGE_COLOR = {"gemini": "green", "fallback": "gray"}
SOURCE_DISPLAY = {"gemini": "Gemini", "fallback": "Fallback"}


# ---------------------------------------------------------------------------
# Analyst Copilot: quick questions per candidate cause + general-app guard
# ---------------------------------------------------------------------------

QUICK_QUESTIONS = {
    "issuer_processor_outage": [
        "Why is this likely an issuer processor outage?",
        "Which decline codes drove this incident?",
        "How broad was the impact?",
        "What should operations do next?",
    ],
    "card_testing_fraud_attack": [
        "Why is this likely card testing fraud?",
        "Which MCC was targeted?",
        "Did volume and fraud move together?",
        "What should fraud ops review next?",
    ],
    "three_ds_failure": [
        "Why is this likely a 3DS issue and not a general outage?",
        "Which control segments stayed stable?",
        "What evidence points to authentication failure?",
        "What should the issuer check next?",
    ],
    "benign_volume_spike": [
        "Why was this not treated as a high-severity incident?",
        "Did fraud move with the volume spike?",
        "What makes this look benign?",
    ],
}

DEFAULT_QUICK_QUESTIONS = [
    "What changed during this incident?",
    "Which metrics moved most?",
    "What evidence supports the diagnosis?",
    "What should the analyst check next?",
]

GENERAL_APP_GUARD_PHRASES = [
    "how does this app work",
    "how does the app work",
    "how does this tool work",
    "how do you detect anomalies",
    "explain the app",
    "explain this app",
    "what is this tool",
    "what is this app",
    "what does this app do",
]

GENERAL_APP_GUARD_REPLY = (
    "This copilot is scoped to the selected incident. For how the app works: Python detects "
    "anomalies, groups alerts, builds evidence packs, and Gemini explains the selected evidence. "
    "Open the Architecture tab for the full flow."
)


def _is_general_app_question(question: str) -> bool:
    q = question.lower()
    return any(phrase in q for phrase in GENERAL_APP_GUARD_PHRASES)


def _render_assistant_message(content: str, source: Optional[str], verifier_warnings: list) -> None:
    st.write(content)
    if source:
        st.caption(f"Source: {source}")
    if verifier_warnings:
        st.caption(
            "Numeric verifier: checks whether generated numeric claims are supported by the evidence pack."
        )
        with st.expander("Verifier notes"):
            for w in verifier_warnings:
                st.write(w)


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Transaction Anomaly Detection & Diagnostic Assistant", layout="wide")

st.title("Transaction Anomaly Detection & Diagnostic Assistant")
st.caption("Issuer-side payments monitoring POC with explainable anomaly detection and grounded GenAI diagnosis.")
st.caption("Code detects anomalies. Gemini explains evidence.")

# ---------------------------------------------------------------------------
# Load data (fail loudly but cleanly if the pipelines haven't been run)
# ---------------------------------------------------------------------------

try:
    incidents = cached_incidents()
    detection_summary = cached_detection_summary()
    injected_vs_detected = cached_injected_vs_detected()
    diagnoses_by_id = {d["incident_id"]: d for d in cached_diagnoses()}
except FileNotFoundError as exc:
    st.error(
        f"Missing data file: {exc}. Run the data/detection/evidence pipelines first "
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
    help="Gemini explains the selected evidence pack. It does not detect anomalies.",
)
if not GEMINI_API_KEY:
    st.sidebar.caption("No GEMINI_API_KEY detected — Q&A and diagnosis will use the rule-based fallback.")

# ---------------------------------------------------------------------------
# Shared lookups for the selected incident
# ---------------------------------------------------------------------------

incident = next(inc for inc in incidents if inc["incident_id"] == selected_incident_id)
diagnosis = diagnoses_by_id.get(selected_incident_id)
diagnosis = st.session_state.get(f"diagnosis::{selected_incident_id}", diagnosis)

try:
    evidence_pack = get_evidence_pack(selected_incident_id)
except ValueError:
    evidence_pack = None

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_diagnosis, tab_evidence, tab_copilot, tab_architecture = st.tabs(
    ["Overview", "Diagnosis", "Evidence", "Analyst Copilot", "Architecture"]
)

# --- Overview ---------------------------------------------------------------

with tab_overview:
    recall = detection_summary.get("ground_truth_recall", {})
    promo_entry = next((r for r in injected_vs_detected if r.get("ground_truth_id") == "PROMO_001"), None)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Total incidents",
        detection_summary.get("total_incidents", "n/a"),
        help="Grouped operational events created from many segment-level anomaly alerts.",
    )
    col2.metric(
        "High severity incidents",
        detection_summary.get("incidents_by_severity", {}).get("high", 0),
        help="Incidents that require immediate risk or operations review.",
    )
    col3.metric(
        "Injected anomalies detected",
        f"{recall.get('detected', 'n/a')}/{recall.get('total_gt_non_promo', 'n/a')} ({recall.get('recall_pct', 'n/a')}%)",
        help=(
            "Synthetic labelled incidents recovered by the detection layer. "
            "This is POC validation, not real production recall."
        ),
    )
    col4.metric(
        "Segment alerts grouped",
        f"{detection_summary.get('total_segment_anomalies', 'n/a')} → {detection_summary.get('total_incidents', 'n/a')}",
        help="Raw segment-level anomaly records grouped into fewer analyst-friendly incidents.",
    )
    with col5:
        st.caption("Promo false-positive check")
        if promo_entry:
            kind, label = PROMO_STATUS_LABELS.get(promo_entry["status"], ("info", promo_entry["status"]))
            getattr(st, kind)(label)
        else:
            st.info("No promo ground-truth entry found.")

    st.caption(
        f"{detection_summary.get('total_segment_anomalies', 'many')} segment-level alerts are grouped into "
        f"{detection_summary.get('total_incidents', 'a handful of')} incidents to reduce alert noise."
    )

    st.divider()
    st.subheader("Incidents")
    st.dataframe(build_incident_overview_table(ordered_incidents), width="stretch", hide_index=True)

# --- Diagnosis ---------------------------------------------------------------

with tab_diagnosis:
    if diagnosis is None:
        st.info(
            "No pre-computed diagnosis for this incident yet. You can generate one now, "
            "grounded only in this incident's evidence pack."
        )
        if st.button("Generate diagnosis now"):
            with st.spinner("Diagnosing..."):
                diagnosis = diagnose_incident(selected_incident_id, use_llm=use_llm_toggle)
            st.session_state[f"diagnosis::{selected_incident_id}"] = diagnosis

    if diagnosis:
        source_key = diagnosis.get("source", "fallback")
        source_label = SOURCE_DISPLAY.get(source_key, source_key)
        severity = (incident.get("severity") or "").lower()
        scope = incident.get("affected_scope", {})

        with st.container(border=True):
            st.subheader(incident["title"])
            c1, c2, c3 = st.columns(3)
            with c1:
                st.caption("Root cause")
                st.write(_humanize(diagnosis.get("root_cause", "unknown")))
            with c2:
                st.caption("Severity")
                st.badge(severity.title() or "Unknown", color=SEVERITY_BADGE_COLOR.get(severity, "gray"))
            with c3:
                st.caption("Diagnosis source")
                st.badge(
                    source_label,
                    color=SOURCE_BADGE_COLOR.get(source_key, "gray"),
                    help="Gemini explains the selected evidence pack. It does not detect anomalies.",
                )
            st.write(f"**Window:** {incident['window']['start']} to {incident['window']['end']}")
            st.write(
                f"**Affected scope:** countries={', '.join(scope.get('countries', []))} | "
                f"mccs={', '.join(scope.get('mccs', []))} | "
                f"channels={', '.join(scope.get('channels', []))} | "
                f"auth_types={', '.join(scope.get('auth_types', []))}"
            )
            st.caption(
                f"Status: {_humanize(incident.get('status', ''))} | "
                f"Affected segments: {incident.get('affected_segment_count', 'n/a')} | "
                f"Ground truth match: {incident.get('ground_truth_match') or 'none'}"
            )
            if diagnosis.get("fallback_reason"):
                st.caption(f"Fallback reason: {diagnosis['fallback_reason']}")

        st.divider()

        st.subheader("Executive Summary")
        st.write(diagnosis.get("executive_summary", ""))

        st.divider()

        ev_col, act_col = st.columns(2)
        with ev_col:
            st.subheader("Key Evidence")
            for item in diagnosis.get("key_evidence", []):
                st.markdown(f"- {item}")
        with act_col:
            st.subheader("Recommended Actions")
            for item in diagnosis.get("recommended_actions", []):
                st.markdown(f"- {item}")

        st.divider()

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

        st.divider()

        verifier_warnings = diagnosis.get("verifier_warnings", [])
        st.caption(
            "Numeric verifier: checks whether generated numeric claims are supported by the evidence pack.",
        )
        if verifier_warnings:
            st.subheader("Verifier Warnings")
            for w in verifier_warnings:
                st.warning(w)
        else:
            st.caption("No unsupported numeric claims detected.")

# --- Evidence ----------------------------------------------------------------

with tab_evidence:
    if not evidence_pack:
        st.error(f"No evidence pack found for {selected_incident_id}.")
    else:
        st.caption(
            "Evidence pack: a compact JSON summary of computed facts passed to Gemini. "
            "Raw transactions are not sent to the LLM."
        )

        st.subheader("Primary Metric Summary")
        pms = evidence_pack.get("primary_metric_summary", {})
        if pms:
            st.dataframe(build_primary_metric_table(pms), width="stretch")
        else:
            st.caption("No primary metrics recorded for this incident.")

        st.divider()

        st.subheader("Before / During / After")
        bda = evidence_pack.get("before_during_after", {})
        if bda:
            st.dataframe(build_bda_table(bda), width="stretch")
            for note in period_caveats(bda):
                st.caption(note)

        st.divider()

        st.subheader("Decline Code Evidence")
        dce = evidence_pack.get("decline_code_evidence", {})
        st.write(
            f"Total declines in window: {dce.get('total_decline_count', 0)} | "
            f"Dominant family: {dce.get('dominant_family') or 'none'}"
        )
        code_table = build_decline_code_table(dce)
        if not code_table.empty:
            st.dataframe(code_table, width="stretch")

        st.divider()

        st.subheader("Control Comparison")
        render_control_comparison(evidence_pack.get("control_comparison", {}))

        st.divider()

        with st.expander("Top supporting segment evidence"):
            seg_table = build_segment_evidence_table(evidence_pack.get("segment_evidence", []))
            if not seg_table.empty:
                st.dataframe(seg_table, width="stretch")
            else:
                st.caption("No segment-level evidence recorded.")

        if evidence_pack.get("evidence_notes"):
            st.subheader("Evidence Notes")
            for note in evidence_pack["evidence_notes"]:
                st.markdown(f"- {note}")

        st.divider()
        st.caption("Useful for auditability and debugging. Hidden by default for normal users.")
        with st.expander("Raw evidence JSON", expanded=False):
            st.json(evidence_pack)

# --- Analyst Copilot -----------------------------------------------------------

with tab_copilot:
    st.header("Ask the incident copilot")
    st.info(
        "This chat is intentionally scoped to the selected incident evidence pack. It does not answer "
        "general app documentation questions. For system design, use the Architecture tab or README."
    )

    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {}

    if st.button("Clear chat for this incident"):
        st.session_state.chat_histories[selected_incident_id] = []

    chat_history = st.session_state.chat_histories.setdefault(selected_incident_id, [])

    quick_questions = QUICK_QUESTIONS.get(incident.get("candidate_cause_flag", ""), DEFAULT_QUICK_QUESTIONS)
    st.caption("Quick questions")
    quick_cols = st.columns(len(quick_questions))
    pending_question = None
    for col, question_text in zip(quick_cols, quick_questions):
        if col.button(question_text, key=f"quick::{selected_incident_id}::{question_text}"):
            pending_question = question_text

    if not chat_history:
        with st.chat_message("assistant"):
            st.write("Ask me about this incident's root cause, evidence, controls, or recommended actions.")

    for message in chat_history:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _render_assistant_message(
                    message["content"], message.get("source"), message.get("verifier_warnings", [])
                )
            else:
                st.write(message["content"])

    chat_input_question = st.chat_input("Ask about this incident, e.g., Which decline codes drove this?")
    user_question = pending_question or chat_input_question

    if user_question:
        chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            if _is_general_app_question(user_question):
                answer, source_label, verifier_warnings = GENERAL_APP_GUARD_REPLY, None, []
            else:
                with st.spinner("Answering from the evidence pack..."):
                    qa_result = answer_question(selected_incident_id, user_question, use_llm=use_llm_toggle)
                answer = qa_result["answer"]
                source_label = "Gemini" if qa_result.get("source") == "gemini" else "fallback"
                verifier_warnings = qa_result.get("verifier_warnings", [])
            _render_assistant_message(answer, source_label, verifier_warnings)

        chat_history.append({
            "role": "assistant",
            "content": answer,
            "source": source_label,
            "verifier_warnings": verifier_warnings,
        })

# --- Architecture --------------------------------------------------------------

with tab_architecture:
    st.subheader("Code detects. Gemini explains.")
    st.write("Synthetic Data → Detection → Incident Grouping → Evidence Pack → Gemini Diagnosis → Grounded Q&A")

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Python**")
        st.caption("Data generation, detection, grouping, evidence, and numeric verification.")
    with col_b:
        st.markdown("**Gemini**")
        st.caption("Diagnosis and follow-up answers using the selected evidence only.")

    st.divider()

    st.markdown("**Hallucination controls**")
    st.markdown(
        "- LLM never sees raw transactions.\n"
        "- LLM receives structured evidence packs.\n"
        "- Root causes are constrained.\n"
        "- Numeric claims are checked.\n"
        "- Fallback works if Gemini fails.\n"
        "- If evidence is insufficient, the assistant should say so."
    )

    st.caption("Full design rationale: see architecture.md and writeup.md in the repository.")
