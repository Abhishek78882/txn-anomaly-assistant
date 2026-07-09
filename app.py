"""
app.py — Streamlit demo for the Transaction Anomaly Detection &
Diagnostic Assistant.

This app is a display + chat layer only: it reads pre-computed JSON outputs
(detection results, evidence packs, diagnoses) and calls the pipeline/Q&A
functions in src.detection, src.evidence, and src.llm_diagnosis, which
themselves either compute deterministically or only ever see evidence packs
— never raw transactions passed to an LLM. No detection thresholds, scoring
math, or evidence-pack schema live here.

Flow: a landing screen offers either the built-in demo or an "Upload Demo
Dataset" flow (a prepared CSV in the known hourly-aggregate schema only,
validated and run through the existing pipeline into upload-specific output
paths, never overwriting the default demo files). Both paths lead to the
same dashboard: Overview, Diagnosis, Evidence, Ask Jerry, and Architecture
tabs.

Run:
  streamlit run app.py
"""

import json
import os
from typing import Optional

import pandas as pd
import streamlit as st

from src.config import (
    DATA_QUALITY_SUMMARY_PATH,
    DETECTION_SUMMARY_PATH,
    INJECTED_VS_DETECTED_PATH,
    DIAGNOSES_PATH,
    INCIDENTS_PATH,
    TRANSACTIONS_PATH,
    EVIDENCE_PACKS_PATH,
    UPLOAD_DIR,
    UPLOAD_TRANSACTIONS_PATH,
    UPLOAD_ANOMALIES_PATH,
    UPLOAD_INCIDENTS_PATH,
    UPLOAD_INJECTED_VS_DETECTED_PATH,
    UPLOAD_DETECTION_SUMMARY_PATH,
    UPLOAD_EVIDENCE_PACKS_PATH,
    DEMO_UPLOAD_CSV_PATH,
)
from src.data_gen import validate as validate_transactions_df
from src.detection import run_detection_pipeline
from src.evidence import load_incidents, build_all_evidence_packs
from src.analytics_tools import load_transactions, invalidate_cache, SEGMENT_COLS
from src.llm_diagnosis import (
    GEMINI_API_KEY,
    get_evidence_pack,
    answer_question,
    diagnose_incident,
)

# ---------------------------------------------------------------------------
# Default dataset paths (never written to by the upload flow)
# ---------------------------------------------------------------------------

DEFAULT_PATHS = {
    "incidents": INCIDENTS_PATH,
    "detection_summary": DETECTION_SUMMARY_PATH,
    "injected_vs_detected": INJECTED_VS_DETECTED_PATH,
    "diagnoses": DIAGNOSES_PATH,
    "evidence_packs": EVIDENCE_PACKS_PATH,
    "transactions": TRANSACTIONS_PATH,
}

UPLOAD_PATHS = {
    "incidents": UPLOAD_INCIDENTS_PATH,
    "detection_summary": UPLOAD_DETECTION_SUMMARY_PATH,
    "injected_vs_detected": UPLOAD_INJECTED_VS_DETECTED_PATH,
    "diagnoses": None,  # uploaded incidents never have a pre-computed diagnosis
    "evidence_packs": UPLOAD_EVIDENCE_PACKS_PATH,
    "transactions": UPLOAD_TRANSACTIONS_PATH,
}

EXPECTED_UPLOAD_COLUMNS = [
    "timestamp", "mcc", "mcc_name", "country", "channel", "card_present_flag",
    "auth_type", "txn_count", "approved_count", "declined_count", "approval_rate",
    "decline_rate", "decline_reason_distribution", "fraud_count", "fraud_rate_bps",
    "txn_amount", "avg_ticket_size",
]


def active_paths() -> dict:
    if st.session_state.get("active_dataset") == "uploaded":
        return UPLOAD_PATHS
    return DEFAULT_PATHS


# ---------------------------------------------------------------------------
# Data loading (cached — st.cache_data keys on the path argument itself, so
# switching between the default dataset and an uploaded one automatically
# reads fresh data instead of serving a stale cached result)
# ---------------------------------------------------------------------------

def _load_json(path: str):
    with open(path) as f:
        return json.load(f)


@st.cache_data
def cached_incidents(path: str):
    return load_incidents(path)


@st.cache_data
def cached_detection_summary(path: str):
    return _load_json(path)


@st.cache_data
def cached_injected_vs_detected(path: str):
    return _load_json(path)


@st.cache_data
def cached_diagnoses(path: Optional[str]):
    if not path:
        return []
    try:
        return _load_json(path)
    except FileNotFoundError:
        return []


@st.cache_data
def cached_data_quality_summary(path: str):
    try:
        return _load_json(path)
    except FileNotFoundError:
        return {}


@st.cache_data
def cached_sample_csv_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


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
            "Window": f"{inc['window']['start']} to {inc['window']['end']}",
            "Status": _humanize(inc.get("status", "")),
        })
    return pd.DataFrame(rows)


def _recall_display(detection_summary: dict) -> str:
    recall = detection_summary.get("ground_truth_recall", {})
    total_gt = recall.get("total_gt_non_promo", 0)
    if not total_gt:
        return "n/a"
    return f"{recall.get('detected', 'n/a')}/{total_gt} ({recall.get('recall_pct', 'n/a')}%)"


CAUSE_DISPLAY_ORDER = [
    "issuer_processor_outage",
    "card_testing_fraud_attack",
    "three_ds_failure",
    "benign_volume_spike",
    "other_minor_signals",
]

SHORT_CAUSE_LABEL = {
    "issuer_processor_outage": "Processor Outage",
    "card_testing_fraud_attack": "Card Testing Fraud",
    "three_ds_failure": "3DS Failure",
    "benign_volume_spike": "Promo Spike",
    "other_minor_signals": "Needs Review",
}


def _cause_sort_key(inc: dict) -> int:
    cause = inc.get("candidate_cause_flag", "")
    return CAUSE_DISPLAY_ORDER.index(cause) if cause in CAUSE_DISPLAY_ORDER else len(CAUSE_DISPLAY_ORDER)


def build_short_incident_label(inc: dict) -> str:
    cause = inc.get("candidate_cause_flag", "")
    short_cause = SHORT_CAUSE_LABEL.get(cause, _humanize(cause))
    severity = (inc.get("severity") or "").title() or "Unknown"
    return f"{inc['incident_id']} | {short_cause} | {severity}"


SEVERITY_BADGE_COLOR = {"high": "red", "medium": "orange", "low": "gray", "investigate": "blue"}
SOURCE_BADGE_COLOR = {"gemini": "green", "fallback": "gray", "precomputed": "gray"}


# ---------------------------------------------------------------------------
# Ask Jerry: quick questions per candidate cause, intro, general-app guard
# ---------------------------------------------------------------------------

QUICK_QUESTIONS = {
    "issuer_processor_outage": [
        "Why is this an outage?",
        "Which decline codes drove it?",
        "How broad was the impact?",
        "What should ops check?",
    ],
    "card_testing_fraud_attack": [
        "Why card testing?",
        "Which MCC was targeted?",
        "Did volume and fraud move?",
        "What should fraud ops review?",
    ],
    "three_ds_failure": [
        "Why 3DS, not outage?",
        "Which controls stayed stable?",
        "What points to auth failure?",
        "What should issuer check?",
    ],
    "benign_volume_spike": [
        "Why not high severity?",
        "Did fraud increase?",
        "Why does this look benign?",
    ],
}

DEFAULT_QUICK_QUESTIONS = [
    "What changed?",
    "Which metrics moved?",
    "What supports this?",
    "What should analyst check?",
]

CHIP_UNIT_CHARS = 6  # rough chars-per-width-unit used to size suggestion chips


def _chip_column_ratios(labels: list, total_units: int = 30) -> list:
    """Narrow, text-proportional column widths plus a trailing spacer, so
    st.columns doesn't stretch short chip labels across the full tab width."""
    ratios = [max(2, len(label) // CHIP_UNIT_CHARS + 1) for label in labels]
    spacer = max(total_units - sum(ratios), 2)
    return ratios + [spacer]

JERRY_INTRO = (
    "Hi, I'm Jerry. I can help you understand this selected incident using only its evidence pack. "
    "Ask me what changed, why it happened, or what the operations team should check next."
)

GENERAL_APP_GUARD_PHRASES = [
    "how does this app work",
    "how does the app work",
    "how does this tool work",
    "how does this platform work",
    "how do you detect anomalies",
    "explain the app",
    "explain this app",
    "what is this tool",
    "what is this app",
    "what does this app do",
    "what are these tabs",
]

GENERAL_APP_GUARD_REPLY = (
    "Jerry is scoped to the selected incident. At a high level, Python loads transaction "
    "aggregates, detects anomalies, groups related alerts, builds evidence packs, and Jerry "
    "explains the selected evidence. Open the Architecture tab for the full design."
)


def _is_general_app_question(question: str) -> bool:
    q = question.lower()
    return any(phrase in q for phrase in GENERAL_APP_GUARD_PHRASES)


def _render_assistant_message(content: str, source: Optional[str], verifier_warnings: list) -> None:
    st.write(content)
    if source:
        st.caption(f"Source: {source}")
    if verifier_warnings:
        with st.expander(f"Grounding check ({len(verifier_warnings)})", expanded=True):
            st.caption("Checks whether generated numeric claims are supported by, and consistent with, the evidence pack.")
            for w in verifier_warnings:
                st.write(w)


def _reset_session_dataset_state() -> None:
    """Clear chat/diagnosis session state tied to incident IDs. Both the
    default and an uploaded dataset reuse the same I-001, I-002, ... IDs, so
    this must run on every dataset switch to avoid a stale chat or an
    on-demand diagnosis from one dataset leaking into the other."""
    st.session_state.chat_histories = {}
    for key in list(st.session_state.keys()):
        if key.startswith("diagnosis::"):
            del st.session_state[key]


# ---------------------------------------------------------------------------
# Upload Demo Dataset — schema coercion, validation, pipeline execution
# ---------------------------------------------------------------------------

def _coerce_uploaded_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    int_cols = ("txn_count", "approved_count", "declined_count", "fraud_count")
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    float_cols = ("approval_rate", "decline_rate", "fraud_rate_bps", "txn_amount", "avg_ticket_size")
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "card_present_flag" in df.columns and df["card_present_flag"].dtype != bool:
        df["card_present_flag"] = (
            df["card_present_flag"].astype(str).str.strip().str.lower().map(
                {"true": True, "false": False, "1": True, "0": False}
            )
        )
    for col in ("mcc", "mcc_name", "country", "channel", "auth_type", "decline_reason_distribution"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def _validate_upload_schema(df: pd.DataFrame) -> list[str]:
    errors = []
    missing = [c for c in EXPECTED_UPLOAD_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}.")
        return errors

    if df["timestamp"].isna().any():
        errors.append("Some 'timestamp' values could not be parsed as dates.")
    if df["card_present_flag"].isna().any():
        errors.append("Some 'card_present_flag' values could not be interpreted as true/false.")
    numeric_cols = (
        "txn_count", "approved_count", "declined_count", "fraud_count",
        "approval_rate", "decline_rate", "fraud_rate_bps", "txn_amount", "avg_ticket_size",
    )
    for col in numeric_cols:
        if df[col].isna().any():
            errors.append(f"Column '{col}' has missing or non-numeric values.")
    return errors


PROCESSING_ANALYSIS_STEPS = [
    "Validating hourly issuer transaction schema",
    "Building same-hour-of-week baselines for each segment",
    "Checking approval-rate, decline-rate, fraud-rate, and volume shifts",
    "Applying volume, magnitude, and persistence guards to reduce false positives",
    "Grouping segment-level alerts into analyst-friendly incidents",
    "Building evidence packs for Jerry to explain",
]


def _run_upload_pipeline(raw_df: pd.DataFrame) -> dict:
    """
    Validate an uploaded/sample dataframe and, if valid, run the existing
    detection -> incident-grouping -> evidence-pack pipeline over it,
    writing outputs only to the upload-specific data/upload_demo/ paths.
    Raises ValueError with a clear message on validation failure; never
    touches the default demo's committed files.
    """
    df = _coerce_uploaded_df(raw_df)

    schema_errors = _validate_upload_schema(df)
    if schema_errors:
        raise ValueError("Schema validation failed: " + " ".join(schema_errors))

    for col in ("txn_count", "approved_count", "declined_count", "fraud_count"):
        df[col] = df[col].astype("int64")

    checks = validate_transactions_df(df)
    if not checks.get("all_pass"):
        failed = [name for name, ok in checks.items() if name != "all_pass" and not ok]
        raise ValueError("Data quality checks failed: " + ", ".join(failed))

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    df.to_parquet(UPLOAD_TRANSACTIONS_PATH, index=False)

    invalidate_cache()
    loaded_df = load_transactions(UPLOAD_TRANSACTIONS_PATH)

    result = run_detection_pipeline(loaded_df, ground_truth=None)

    with open(UPLOAD_ANOMALIES_PATH, "w") as f:
        json.dump(result["anomalies"], f, indent=2, default=str)
    with open(UPLOAD_INCIDENTS_PATH, "w") as f:
        json.dump(result["incidents"], f, indent=2, default=str)
    with open(UPLOAD_INJECTED_VS_DETECTED_PATH, "w") as f:
        json.dump(result["injected_vs_detected"], f, indent=2)
    with open(UPLOAD_DETECTION_SUMMARY_PATH, "w") as f:
        json.dump(result["detection_summary"], f, indent=2)

    packs, _warnings = build_all_evidence_packs(
        transactions_path=UPLOAD_TRANSACTIONS_PATH,
        incidents_path=UPLOAD_INCIDENTS_PATH,
        anomalies_path=UPLOAD_ANOMALIES_PATH,
        ivd_path=UPLOAD_INJECTED_VS_DETECTED_PATH,
    )
    with open(UPLOAD_EVIDENCE_PACKS_PATH, "w") as f:
        json.dump(packs, f, indent=2, default=str)

    return {
        "label": "Uploaded demo dataset processed",
        "steps": [
            "File validated", "Rows loaded", "Segments monitored", "Detection complete",
            "Segment alerts grouped", "Evidence packs generated", "Jerry ready",
        ],
        "counts": {
            "Rows loaded": len(loaded_df),
            "Segments monitored": int(loaded_df.groupby(SEGMENT_COLS).ngroups),
            "Segment-level anomaly alerts": len(result["anomalies"]),
            "Incidents grouped": len(result["incidents"]),
            "High severity incidents": result["detection_summary"].get("incidents_by_severity", {}).get("high", 0),
            "Evidence packs generated": len(packs),
        },
    }


def _built_in_pipeline_status() -> dict:
    dq = cached_data_quality_summary(DATA_QUALITY_SUMMARY_PATH)
    summary = cached_detection_summary(DETECTION_SUMMARY_PATH)
    evidence_packs = _load_json(EVIDENCE_PACKS_PATH)
    return {
        "label": "Built-in demo dataset loaded",
        "steps": [
            "Built-in dataset loaded", "Detection outputs loaded", "Evidence packs ready", "Jerry ready",
        ],
        "counts": {
            "Rows loaded": dq.get("row_count", "n/a"),
            "Segments monitored": dq.get("segment_count", "n/a"),
            "Segment-level anomaly alerts": summary.get("total_segment_anomalies", "n/a"),
            "Incidents grouped": summary.get("total_incidents", "n/a"),
            "High severity incidents": summary.get("incidents_by_severity", {}).get("high", 0),
            "Evidence packs generated": len(evidence_packs),
        },
    }


def render_pipeline_status(status: dict) -> None:
    with st.container(border=True):
        st.caption(status["label"])
        step_cols = st.columns(len(status["steps"]))
        for col, step in zip(step_cols, status["steps"]):
            col.write(f"✓ {step}")
        st.divider()
        count_cols = st.columns(len(status["counts"]))
        for col, (label, value) in zip(count_cols, status["counts"].items()):
            col.metric(label, value)


# ---------------------------------------------------------------------------
# Screen 1: Landing
# ---------------------------------------------------------------------------

def render_landing() -> None:
    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.title("Transaction Anomaly Detection & Diagnostic Assistant")
        st.subheader("Issuer-side risk operations POC")
        st.caption("Code detects anomalies. Jerry explains evidence.")
        st.write(
            "Built for card issuer teams monitoring approval drops, decline spikes, "
            "fraud concentration, and 3DS issues."
        )
        st.write("")

        cta_col1, cta_col2 = st.columns(2)
        with cta_col1:
            with st.container(border=True):
                st.markdown("**Start with built-in demo**")
                st.caption("Open the prepared issuer-risk demo environment.")
                if st.button("Start with built-in demo", type="primary", width="stretch"):
                    _reset_session_dataset_state()
                    st.session_state.active_dataset = "default"
                    st.session_state.pipeline_status = _built_in_pipeline_status()
                    st.session_state.stage = "dashboard"
                    st.rerun()
        with cta_col2:
            with st.container(border=True):
                st.markdown("**Upload demo dataset**")
                st.caption("Upload the prepared synthetic issuer dataset and run the detection pipeline.")
                if st.button("Upload demo dataset", type="secondary", width="stretch"):
                    st.session_state.stage = "upload"
                    st.rerun()

    st.write("")
    flow_cols = st.columns(5)
    flow_items = (
        "Upload / Load Data", "Detect Anomalies", "Group Incidents", "Build Evidence", "Ask Jerry"
    )
    for col, step in zip(flow_cols, flow_items):
        with col:
            with st.container(border=True):
                st.caption(step)


# ---------------------------------------------------------------------------
# Screen 2: Upload Dataset
# ---------------------------------------------------------------------------

def render_upload_screen() -> None:
    st.header("Upload demo dataset")
    st.caption(
        "Upload the prepared synthetic hourly issuer dataset in the project schema. "
        "This demo does not accept arbitrary raw transaction exports."
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    with st.expander("Expected columns"):
        st.code(", ".join(EXPECTED_UPLOAD_COLUMNS), language=None)

    sample_available = os.path.exists(DEMO_UPLOAD_CSV_PATH)
    use_sample = False
    if sample_available:
        sample_col1, sample_col2 = st.columns(2)
        with sample_col1:
            use_sample = st.button("Use the prepared quick demo CSV included with the repo")
        with sample_col2:
            st.download_button(
                "Download quick demo CSV",
                data=cached_sample_csv_bytes(DEMO_UPLOAD_CSV_PATH),
                file_name="demo_upload_transactions_quick.csv",
                mime="text/csv",
            )

    st.caption("Use the prepared quick demo CSV for a faster live run.")
    run_clicked = st.button("Validate and run detection", type="primary")

    if run_clicked or use_sample:
        if use_sample:
            raw_df = pd.read_csv(DEMO_UPLOAD_CSV_PATH)
        elif uploaded_file is not None:
            raw_df = pd.read_csv(uploaded_file)
        else:
            st.warning("Upload a CSV file first, or use the prepared demo CSV.")
            raw_df = None

        if raw_df is not None:
            try:
                with st.container(border=True):
                    st.write("**Running issuer transaction analysis…**")
                    for step in PROCESSING_ANALYSIS_STEPS:
                        st.caption(f"• {step}")
                    with st.spinner("Running issuer transaction analysis…"):
                        status = _run_upload_pipeline(raw_df)
                _reset_session_dataset_state()
                st.session_state.active_dataset = "uploaded"
                st.session_state.pipeline_status = status
                st.session_state.stage = "dashboard"
                st.rerun()
            except Exception as exc:
                st.error(f"Upload processing failed: {exc}")
                st.caption("The built-in demo is still available below.")

    st.divider()
    if st.button("Use built-in demo instead", type="secondary"):
        _reset_session_dataset_state()
        st.session_state.active_dataset = "default"
        st.session_state.pipeline_status = _built_in_pipeline_status()
        st.session_state.stage = "dashboard"
        st.rerun()
    if st.button("Back to start", type="secondary"):
        st.session_state.stage = "landing"
        st.rerun()


# ---------------------------------------------------------------------------
# Page setup / stage routing
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Transaction Anomaly Detection & Diagnostic Assistant", layout="wide")

if "stage" not in st.session_state:
    st.session_state.stage = "landing"

if st.session_state.stage == "landing":
    render_landing()
    st.stop()

if st.session_state.stage == "upload":
    render_upload_screen()
    st.stop()

st.subheader("Transaction Anomaly Detection & Diagnostic Assistant")
st.caption("Code detects anomalies. Jerry explains evidence.")
st.caption("Demo flow: Select incident → Review diagnosis → Validate evidence → Ask Jerry")

# ---------------------------------------------------------------------------
# Load data for the active dataset (fail loudly but cleanly if missing)
# ---------------------------------------------------------------------------

paths = active_paths()

try:
    incidents = cached_incidents(paths["incidents"])
    detection_summary = cached_detection_summary(paths["detection_summary"])
    injected_vs_detected = cached_injected_vs_detected(paths["injected_vs_detected"])
    diagnoses_by_id = {d["incident_id"]: d for d in cached_diagnoses(paths["diagnoses"])}
except FileNotFoundError as exc:
    st.error(
        f"Missing data file: {exc}. Run the data/detection/evidence pipelines first "
        "(`python -m src.data_gen`, `python -m src.detection`, `python -m src.evidence`)."
    )
    st.stop()

if not incidents:
    st.warning("No incidents found for the active dataset.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.header("Selected Incident")
ordered_incidents = sorted(incidents, key=_cause_sort_key)
incident_options = {build_short_incident_label(inc): inc["incident_id"] for inc in ordered_incidents}
selected_label = st.sidebar.selectbox(
    "Incident", list(incident_options.keys()), label_visibility="collapsed"
)
selected_incident_id = incident_options[selected_label]
st.sidebar.caption("This selection updates Diagnosis, Evidence, and Ask Jerry. Overview remains global.")

with st.sidebar.expander("Advanced"):
    use_llm_toggle = st.toggle(
        "Use live Gemini for Q&A if API key is available",
        value=bool(GEMINI_API_KEY),
        disabled=not bool(GEMINI_API_KEY),
        help="Gemini explains the selected evidence pack. It does not detect anomalies.",
    )
    if not GEMINI_API_KEY:
        st.caption("No GEMINI_API_KEY detected — using rule-based fallback.")

st.sidebar.divider()
if st.session_state.get("active_dataset") == "uploaded":
    if st.sidebar.button("Reset to built-in demo", type="secondary"):
        _reset_session_dataset_state()
        st.session_state.active_dataset = "default"
        st.session_state.pipeline_status = _built_in_pipeline_status()
        st.rerun()
if st.sidebar.button("Reset to start", type="secondary"):
    _reset_session_dataset_state()
    st.session_state.stage = "landing"
    st.session_state.active_dataset = None
    st.session_state.pipeline_status = None
    st.rerun()

# ---------------------------------------------------------------------------
# Shared lookups for the selected incident
# ---------------------------------------------------------------------------

incident = next(inc for inc in incidents if inc["incident_id"] == selected_incident_id)

precomputed_diagnosis = diagnoses_by_id.get(selected_incident_id)
fresh_diagnosis = st.session_state.get(f"diagnosis::{selected_incident_id}")
diagnosis = fresh_diagnosis or precomputed_diagnosis
diagnosis_is_precomputed = diagnosis is not None and fresh_diagnosis is None

try:
    evidence_pack = get_evidence_pack(selected_incident_id, paths["evidence_packs"])
except ValueError:
    evidence_pack = None

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_diagnosis, tab_evidence, tab_copilot, tab_architecture = st.tabs(
    ["Overview", "Diagnosis", "Evidence", "Ask Jerry", "Architecture"]
)

# --- Overview ---------------------------------------------------------------

with tab_overview:
    st.header("Global monitoring overview")
    st.caption(
        "This view summarizes detected incidents across the active dataset. The sidebar "
        "selection updates Diagnosis, Evidence, and Ask Jerry."
    )

    pipeline_status = st.session_state.get("pipeline_status")
    if pipeline_status:
        render_pipeline_status(pipeline_status)
        st.divider()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Total incidents",
        detection_summary.get("total_incidents", "n/a"),
        help="Grouped operational events created from segment-level alerts.",
    )
    col2.metric(
        "High severity incidents",
        detection_summary.get("incidents_by_severity", {}).get("high", 0),
        help="Incidents requiring immediate risk or operations review.",
    )
    col3.metric(
        "Injected anomalies detected",
        _recall_display(detection_summary),
        help=(
            "Available for the built-in labelled demo only. Uploaded files may show n/a "
            "unless ground truth is provided."
        ),
    )
    col4.metric(
        "Segment alerts grouped",
        f"{detection_summary.get('total_segment_anomalies', 'n/a')} → {detection_summary.get('total_incidents', 'n/a')}",
        help="Raw segment-level anomaly records grouped into fewer analyst-friendly incidents.",
    )
    col5.metric(
        "Gemini status",
        "Live" if GEMINI_API_KEY else "Fallback",
        help="Jerry/Gemini explains selected evidence. It does not detect anomalies.",
    )

    st.divider()
    st.subheader("Incidents")
    st.dataframe(build_incident_overview_table(ordered_incidents), width="stretch", hide_index=True)

# --- Diagnosis ---------------------------------------------------------------

with tab_diagnosis:
    st.header("Reviewing selected incident")

    if diagnosis is None:
        st.info(
            "No pre-computed diagnosis for this incident yet. You can generate one now, "
            "grounded only in this incident's evidence pack."
        )
        if st.button("Generate diagnosis now"):
            try:
                with st.spinner("Diagnosing..."):
                    fresh_diagnosis = diagnose_incident(
                        selected_incident_id, use_llm=use_llm_toggle, evidence_pack_path=paths["evidence_packs"]
                    )
                st.session_state[f"diagnosis::{selected_incident_id}"] = fresh_diagnosis
                # Rerun immediately so the shared diagnosis/diagnosis_is_precomputed
                # lookup above (computed from session_state before the tabs render)
                # picks up the fresh result on a clean pass. Without this, the info
                # box and button above would stay on screen alongside the newly
                # generated diagnosis until some unrelated interaction reran the
                # script, since Streamlit doesn't retroactively remove elements
                # already rendered earlier in the same run.
                st.rerun()
            except Exception as exc:
                st.error(f"Diagnosis generation failed: {exc}")

    if diagnosis:
        if diagnosis_is_precomputed:
            source_label, source_key = "Precomputed", "precomputed"
        else:
            source_key = diagnosis.get("source", "fallback")
            source_label = "Gemini live" if source_key == "gemini" else "Fallback"
        severity = (incident.get("severity") or "").lower()
        scope = incident.get("affected_scope", {})

        with st.container(border=True):
            st.caption(build_short_incident_label(incident))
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
        if verifier_warnings:
            with st.expander(f"Grounding check ({len(verifier_warnings)})", expanded=True):
                st.caption("Checks whether generated numeric claims are supported by, and consistent with, the evidence pack.")
                for w in verifier_warnings:
                    st.write(w)
        else:
            st.caption("Grounding check: no unsupported or inconsistent numeric claims detected.")

# --- Evidence ----------------------------------------------------------------

with tab_evidence:
    st.header("Evidence used for this diagnosis")
    st.caption(
        "These are computed aggregates. Jerry can explain these facts but does not inspect "
        "raw transactions."
    )

    if not evidence_pack:
        st.error(f"No evidence pack found for {selected_incident_id}.")
    else:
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

# --- Ask Jerry -----------------------------------------------------------------

with tab_copilot:
    st.header("Ask Jerry")
    st.caption(f"Scoped to {build_short_incident_label(incident)} — evidence-only, no general app questions.")

    if "chat_histories" not in st.session_state:
        st.session_state.chat_histories = {}
    chat_history = st.session_state.chat_histories.setdefault(selected_incident_id, [])

    quick_questions = QUICK_QUESTIONS.get(incident.get("candidate_cause_flag", ""), DEFAULT_QUICK_QUESTIONS)

    # A container reserves the "top" slot for the whole transcript (intro, quick
    # questions, history, and — on a new turn — the freshly appended user +
    # assistant messages, including the thinking spinner while it's computed).
    # The input form is declared AFTER this container, so it always renders
    # below it. Re-opening this same container later to append a new turn
    # keeps it inside the reserved top slot — above the input — in
    # chronological order, never below the input until the next rerun.
    #
    # A form + text_input is used instead of st.chat_input deliberately: inside
    # a tab, chat_input has no special "pin to page bottom" behavior (that only
    # applies at the script's root), so it is just another inline element like
    # any other. A form gives the same guarantee explicitly and unambiguously,
    # rather than relying on that pinning behavior not being needed here.
    transcript = st.container()

    with transcript:
        with st.chat_message("assistant"):
            st.write(JERRY_INTRO)

        pending_question = None
        if not chat_history:
            st.caption("Suggested questions")
            quick_cols = st.columns(_chip_column_ratios(quick_questions), gap="small")
            for col, question_text in zip(quick_cols, quick_questions):
                if col.button(
                    question_text, key=f"quick::{selected_incident_id}::{question_text}", type="tertiary"
                ):
                    pending_question = question_text

        for message in chat_history:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    _render_assistant_message(
                        message["content"], message.get("source"), message.get("verifier_warnings", [])
                    )
                else:
                    st.write(message["content"])

    with st.form(key=f"ask_jerry_form::{selected_incident_id}", clear_on_submit=True, border=False):
        input_col, send_col = st.columns([5, 1])
        with input_col:
            typed_question = st.text_input(
                "Ask Jerry about this incident",
                label_visibility="collapsed",
                placeholder="Ask Jerry about this incident…",
            )
        with send_col:
            submitted = st.form_submit_button("Send", width="stretch")

    user_question = pending_question or (typed_question.strip() if submitted and typed_question else None)

    if user_question:
        chat_history.append({"role": "user", "content": user_question})

        with transcript:
            with st.chat_message("user"):
                st.write(user_question)
            with st.chat_message("assistant"):
                if _is_general_app_question(user_question):
                    answer, source_label, verifier_warnings = GENERAL_APP_GUARD_REPLY, None, []
                else:
                    with st.spinner("Jerry is checking the evidence..."):
                        qa_result = answer_question(
                            selected_incident_id,
                            user_question,
                            use_llm=use_llm_toggle,
                            evidence_pack_path=paths["evidence_packs"],
                        )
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

    if st.button("Clear chat for this incident", type="secondary"):
        st.session_state.chat_histories[selected_incident_id] = []
        st.rerun()

# --- Architecture --------------------------------------------------------------

with tab_architecture:
    st.subheader("Code detects. Jerry explains.")
    st.write("Data → Detection → Incident Grouping → Evidence Pack → Gemini Diagnosis → Ask Jerry")

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Python**")
        st.caption("Data loading/generation, validation, anomaly detection, grouping, evidence pack generation, numeric verification.")
    with col_b:
        st.markdown("**Jerry / Gemini**")
        st.caption("Plain-language diagnosis and follow-up answers using selected evidence only.")

    st.divider()

    st.markdown("**Hallucination controls**")
    st.markdown(
        "- LLM never sees raw transactions.\n"
        "- LLM receives structured evidence packs.\n"
        "- Root causes are constrained.\n"
        "- Numeric claims are checked.\n"
        "- Fallback exists if Gemini fails.\n"
        "- If evidence is insufficient, the assistant should say so."
    )

    st.caption("Full design rationale: see architecture.md and writeup.md in the repository.")
