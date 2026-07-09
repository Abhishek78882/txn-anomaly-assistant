"""
evidence.py — Phase 4 evidence pack builder.

For each analyst-facing incident in incidents.json, assembles a compact,
structured, numeric evidence pack: the only input the later Gemini
diagnosis layer is allowed to read. No raw transaction rows are included.
No LLM code lives here — this module only computes aggregates.

Outputs:
  data/evidence_packs.json

Run:
  python -m src.evidence
"""

import json
import os
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    ANOMALIES_PATH,
    INCIDENTS_PATH,
    INJECTED_VS_DETECTED_PATH,
    EVIDENCE_PACKS_PATH,
    DECLINE_CODES,
)
from src.analytics_tools import (
    load_transactions,
    summarize_segment,
    parse_decline_distribution,
    SEGMENT_COLS,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_SEGMENT_EVIDENCE = 10

ALLOWED_ROOT_CAUSES = [
    "issuer_processor_outage",
    "card_testing_fraud_attack",
    "three_ds_failure",
    "benign_volume_spike",
    "unknown",
]

# Decline-code families for narrative interpretation. Built from config's
# detection-time groupings plus code 68 (response too late), which is part
# of the domain primer's technical family but doesn't appear in this
# synthetic dataset.
FAMILY_CODES = {
    "technical":    sorted(set(DECLINE_CODES["technical"]) | {"68"}),
    "risk_fraud":   sorted(set(DECLINE_CODES["risk"])),
    "account_card": sorted(set(DECLINE_CODES["account"])),
}

LLM_GROUNDING_RULES = [
    "Use only the figures and facts contained in this evidence pack.",
    "Do not invent metrics, decline codes, dates, countries, MCCs, or recommended actions not present here.",
    "If the evidence is insufficient to support a conclusion, say so explicitly rather than guessing.",
    "Clearly separate factual, evidence-backed statements from any inference or assumption.",
    "The root cause you name must be one of the values in allowed_root_causes.",
]

DATA_LIMITATIONS_BASE = [
    "All data is synthetic; base rates and injected anomaly parameters are POC assumptions, not real issuer figures.",
    "fraud_rate_bps in this POC is a count-based proxy (fraud_count / txn_count * 10,000), not the value-based, "
    "chargeback-confirmed measure used in production.",
    "The detected incident window can be narrower than the originally injected window because the persistence "
    "and magnitude gates trim weaker edge hours.",
    "other_minor_signals are retained in the data for transparency but are not prioritized for demo diagnosis.",
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _load_json(path: str) -> list:
    with open(path) as f:
        return json.load(f)


def load_incidents(path: Optional[str] = None) -> list[dict]:
    return _load_json(path or INCIDENTS_PATH)


def load_anomaly_index(path: Optional[str] = None) -> dict:
    anomalies = _load_json(path or ANOMALIES_PATH)
    return {a["anomaly_id"]: a for a in anomalies}


def load_ivd_by_incident(path: Optional[str] = None) -> dict:
    ivd = _load_json(path or INJECTED_VS_DETECTED_PATH)
    return {r["matched_incident_id"]: r for r in ivd if r.get("matched_incident_id")}


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------

def _scope_mask(df: pd.DataFrame, scope: dict) -> pd.Series:
    """Boolean mask selecting all segments named in an incident's affected_scope."""
    mask = pd.Series(True, index=df.index)
    if scope.get("countries"):
        mask &= df["country"].isin(scope["countries"])
    if scope.get("mccs"):
        mask &= df["mcc"].isin(scope["mccs"])
    if scope.get("channels"):
        mask &= df["channel"].isin(scope["channels"])
    if scope.get("auth_types"):
        mask &= df["auth_type"].isin(scope["auth_types"])
    return mask


def _single_mask(
    df: pd.DataFrame,
    country: Optional[str] = None,
    mcc: Optional[str] = None,
    channel: Optional[str] = None,
    auth_type: Optional[str] = None,
    exclude_mcc: Optional[str] = None,
) -> pd.Series:
    """Boolean mask for a specific control-group slice (single-value equality)."""
    mask = pd.Series(True, index=df.index)
    if country is not None:
        mask &= df["country"] == country
    if mcc is not None:
        mask &= df["mcc"] == mcc
    if channel is not None:
        mask &= df["channel"] == channel
    if auth_type is not None:
        mask &= df["auth_type"] == auth_type
    if exclude_mcc is not None:
        mask &= df["mcc"] != exclude_mcc
    return mask


def _summarize(df: pd.DataFrame, mask: pd.Series, start, end) -> dict:
    """Time-slice a masked segment and hand off to analytics_tools.summarize_segment."""
    sub = df[mask]
    sub = sub[(sub["timestamp"] >= start) & (sub["timestamp"] <= end)]
    if len(sub) == 0:
        return {"error": "no data for given filters and window"}
    return summarize_segment(sub, None, None, None)


def _family_of(code: str) -> str:
    for fam, codes in FAMILY_CODES.items():
        if code in codes:
            return fam
    return "other"


# ---------------------------------------------------------------------------
# before / during / after
# ---------------------------------------------------------------------------

def _period_bounds(window_start: pd.Timestamp, window_end: pd.Timestamp, df_min: pd.Timestamp, df_max: pd.Timestamp) -> dict:
    """
    Compute before/during/after windows of equal duration to the incident window.
    Before/after are clipped to the available dataset range rather than going
    negative or past the last observation; clipping is flagged for transparency.
    """
    duration_hours = int(round((window_end - window_start) / pd.Timedelta(hours=1))) + 1

    before_end   = window_start - pd.Timedelta(hours=1)
    before_start = before_end - pd.Timedelta(hours=duration_hours - 1)
    after_start  = window_end + pd.Timedelta(hours=1)
    after_end    = after_start + pd.Timedelta(hours=duration_hours - 1)

    clipped = []
    if before_start < df_min:
        before_start = df_min
        clipped.append("before")
    if after_end > df_max:
        after_end = df_max
        clipped.append("after")

    return {
        "duration_hours": duration_hours,
        "before": (before_start, before_end) if before_start <= before_end else None,
        "during": (window_start, window_end),
        "after":  (after_start, after_end) if after_start <= after_end else None,
        "clipped": clipped,
    }


def build_before_during_after(df: pd.DataFrame, scope_mask: pd.Series, bounds: dict) -> dict:
    out = {"duration_hours": bounds["duration_hours"], "clipped_periods": bounds["clipped"]}
    for period in ("before", "during", "after"):
        rng = bounds[period]
        if rng is None:
            out[period] = {
                "insufficient_data": True,
                "reason": "period falls outside the available dataset range",
            }
            continue
        start, end = rng
        stats = _summarize(df, scope_mask, start, end)
        stats["window"] = {"start": str(start), "end": str(end)}
        out[period] = stats
    return out


# ---------------------------------------------------------------------------
# primary_metric_summary
# ---------------------------------------------------------------------------

def build_primary_metric_summary(incident: dict) -> dict:
    stats    = incident.get("summary_stats", {})
    observed = stats.get("observed", {})
    expected = stats.get("expected", {})
    deviation = stats.get("deviation", {})

    out = {}
    for metric in incident.get("metrics_involved", []):
        dev = deviation.get(metric, {})
        out[metric] = {
            "observed":         observed.get(metric),
            "expected":         expected.get(metric),
            "absolute_delta":   dev.get("abs"),
            "percent_delta":    dev.get("pct"),
        }
    return out


# ---------------------------------------------------------------------------
# decline_code_evidence
# ---------------------------------------------------------------------------

def build_decline_code_evidence(df: pd.DataFrame, scope_mask: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    sub = df[scope_mask]
    sub = sub[(sub["timestamp"] >= start) & (sub["timestamp"] <= end)]

    totals: dict = defaultdict(int)
    for val in sub["decline_reason_distribution"]:
        for code, cnt in parse_decline_distribution(val).items():
            totals[code] += int(cnt)

    total_decline_count = sum(totals.values())
    if total_decline_count == 0:
        return {
            "total_decline_count": 0,
            "top_codes": [],
            "family_shares": {},
            "dominant_family": None,
            "family_definitions": FAMILY_CODES,
        }

    top5 = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:5]
    top_codes = [
        {"code": c, "count": int(n), "share": round(n / total_decline_count, 4), "family": _family_of(c)}
        for c, n in top5
    ]

    family_totals: dict = defaultdict(int)
    for code, n in totals.items():
        family_totals[_family_of(code)] += n
    family_shares = {fam: round(n / total_decline_count, 4) for fam, n in family_totals.items()}
    dominant_family = max(family_shares, key=family_shares.get) if family_shares else None

    return {
        "total_decline_count": int(total_decline_count),
        "top_codes": top_codes,
        "family_shares": family_shares,
        "dominant_family": dominant_family,
        "family_definitions": FAMILY_CODES,
    }


# ---------------------------------------------------------------------------
# segment_evidence
# ---------------------------------------------------------------------------

def build_segment_evidence(incident: dict, anomaly_index: dict, max_n: int = MAX_SEGMENT_EVIDENCE) -> list[dict]:
    ids = incident.get("supporting_anomaly_ids", [])
    records = [anomaly_index[i] for i in ids if i in anomaly_index]
    records.sort(key=lambda a: abs(a.get("zscore", 0.0)), reverse=True)
    top = records[:max_n]
    total = len(records)

    out = []
    for rank, a in enumerate(top, start=1):
        out.append({
            "segment":       a["segment"],
            "metric":        a["metric"],
            "observed":      a["observed"],
            "expected":      a["expected"],
            "deviation_pct": a.get("deviation_pct"),
            "zscore":        a["zscore"],
            "window":        a["window"],
            "why_included":  f"Rank {rank} of {total} supporting segment anomalies by |z-score|.",
        })
    return out


# ---------------------------------------------------------------------------
# control_comparison
# ---------------------------------------------------------------------------

def build_control_comparison(
    df: pd.DataFrame,
    incident: dict,
    scope_mask: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    total_segment_count: int,
) -> dict:
    cause = incident["candidate_cause_flag"]
    scope = incident["affected_scope"]

    if cause == "three_ds_failure":
        country = scope["countries"][0] if scope.get("countries") else None
        affected_stats = _summarize(df, scope_mask, start, end)
        control_a = _summarize(df, _single_mask(df, country=country, channel="ecom", auth_type="non-3DS"), start, end)
        control_b = _summarize(df, _single_mask(df, country=country, channel="pos"), start, end)
        return {
            "type": "three_ds_failure_control",
            "affected": {"description": f"{country} ecom 3DS (all MCCs)", "stats": affected_stats},
            "controls": [
                {"description": f"{country} ecom non-3DS (all MCCs)", "stats": control_a},
                {"description": f"{country} POS (all MCCs)", "stats": control_b},
            ],
            "interpretation": (
                f"If approval_rate is materially lower for {country} ecom 3DS than for the non-3DS "
                "and POS controls over the same window, the failure is isolated to the 3DS/authentication "
                "cohort rather than the issuer core or the country as a whole."
            ),
        }

    if cause == "card_testing_fraud_attack":
        mcc       = scope["mccs"][0] if scope.get("mccs") else None
        channel   = scope["channels"][0] if scope.get("channels") else None
        auth_type = scope["auth_types"][0] if scope.get("auth_types") else None
        affected_stats = _summarize(df, scope_mask, start, end)

        control_mask = _single_mask(df, channel=channel, auth_type=auth_type, exclude_mcc=mcc)
        if scope.get("countries"):
            control_mask &= df["country"].isin(scope["countries"])
        control_stats = _summarize(df, control_mask, start, end)

        return {
            "type": "card_testing_control",
            "affected": {"description": f"MCC {mcc} {channel} {auth_type}", "stats": affected_stats},
            "controls": [
                {"description": f"All other MCCs, {channel} {auth_type}, same countries", "stats": control_stats},
            ],
            "interpretation": (
                f"Fraud rate, risk-decline rate, and volume rising sharply on MCC {mcc} while other MCCs on "
                "the same channel and auth type stay near baseline points to a concentrated attack on that "
                "MCC rather than a platform-wide issue."
            ),
        }

    if cause == "issuer_processor_outage":
        affected = incident["affected_segment_count"]
        pct = round(affected / total_segment_count * 100, 1) if total_segment_count else None
        return {
            "type": "outage_breadth_control",
            "affected_segment_count": affected,
            "total_segment_count": total_segment_count,
            "affected_pct_of_all_segments": pct,
            "affected_scope": scope,
            "interpretation": (
                f"{affected} of {total_segment_count} segments ({pct}%) show a simultaneous technical-decline "
                "spike across multiple countries, MCCs, and both channels in the same hours. Breadth this wide "
                "points to shared infrastructure rather than a localized cause."
            ),
        }

    if cause == "benign_volume_spike":
        during_stats = _summarize(df, scope_mask, start, end)
        return {
            "type": "benign_spike_control",
            "during": during_stats,
            "interpretation": (
                "Transaction volume rose sharply during the window while approval_rate and fraud_rate_bps "
                "stayed within normal range, consistent with a benign promotional spike rather than fraud "
                "or an outage."
            ),
        }

    return {
        "type": "none",
        "interpretation": "No targeted control comparison computed for unclassified/minor signals.",
    }


# ---------------------------------------------------------------------------
# evidence_notes / data_limitations
# ---------------------------------------------------------------------------

def _pct_change_note(before: dict, during: dict, metric: str, label: str) -> Optional[str]:
    """
    Percent change here compares the during-window RAW TOTAL to the immediately preceding
    before-window total of equal length — a different basis from primary_metric_summary's
    percent_delta, which compares the observed value to a same-hour-of-week historical
    baseline. The two bases can legitimately produce different percentages for the same
    metric; the note says so explicitly so a reader (or the LLM) never mistakes them for
    the same figure or for one contradicting the other.
    """
    b = before.get(metric) if isinstance(before, dict) else None
    d = during.get(metric) if isinstance(during, dict) else None
    if not isinstance(b, (int, float)) or not isinstance(d, (int, float)) or b == 0:
        return None
    pct = (d - b) / abs(b) * 100
    direction = "increased" if pct > 0 else "decreased"
    return (
        f"{label} {direction} {abs(pct):.1f}% comparing the during-window total to the immediately "
        "preceding before-window total of equal length. This before/after comparison is a different "
        "basis from primary_metric_summary's percent_delta (observed value vs the same-hour-of-week "
        "historical baseline) — the two can legitimately differ and are not a contradiction."
    )


def build_evidence_notes(incident: dict, bda: dict, decline_evidence: dict, ivd_entry: Optional[dict]) -> list[str]:
    notes = []
    cause = incident["candidate_cause_flag"]

    if decline_evidence.get("dominant_family"):
        fam = decline_evidence["dominant_family"]
        share = decline_evidence["family_shares"].get(fam, 0.0)
        notes.append(f"{fam} decline codes dominate the incident window ({share * 100:.1f}% of declines).")

    before, during = bda.get("before"), bda.get("during")
    if isinstance(before, dict) and isinstance(during, dict):
        for metric, label in (
            ("txn_count", "Transaction volume"),
            ("approval_rate", "Approval rate"),
            ("fraud_rate_bps", "Fraud rate (bps)"),
        ):
            note = _pct_change_note(before, during, metric, label)
            if note:
                notes.append(note)

    if ivd_entry:
        gt_window = ivd_entry.get("window", {})
        inc_window = incident.get("window", {})
        if gt_window.get("start") != inc_window.get("start") or gt_window.get("end") != inc_window.get("end"):
            notes.append(
                "Detected window is narrower than the injected window because persistence and magnitude "
                "gates trim weaker edge hours."
            )

    cause_notes = {
        "card_testing_fraud_attack": (
            "Fraud and risk-decline signals rose together with transaction volume, consistent with a "
            "card-testing pattern rather than an outage."
        ),
        "benign_volume_spike": (
            "Volume increased without approval-rate or fraud-rate deterioration, consistent with a benign "
            "promotional spike."
        ),
        "issuer_processor_outage": (
            "Technical decline codes spiked simultaneously across nearly all segments, consistent with a "
            "shared infrastructure failure rather than a localized cause."
        ),
        "three_ds_failure": (
            "Approval-rate deterioration is isolated to the ecom 3DS cohort in the affected country; "
            "non-3DS and POS traffic in the same country stayed comparatively stable."
        ),
        "other_minor_signals": (
            "These signals were not concentrated enough in time or segment to match a known root-cause "
            "pattern; retained for transparency, not prioritized for demo diagnosis."
        ),
    }
    if cause in cause_notes:
        notes.append(cause_notes[cause])

    return notes


def build_data_limitations(bda: dict, ivd_entry: Optional[dict]) -> list[str]:
    limitations = list(DATA_LIMITATIONS_BASE)
    if bda.get("clipped_periods"):
        periods = ", ".join(bda["clipped_periods"])
        limitations.append(
            f"The {periods} comparison period was clipped to the available dataset range and covers less "
            "history than the incident window's own duration."
        )

    if ivd_entry:
        gt_start = pd.Timestamp(ivd_entry["window"]["start"])
        gt_end   = pd.Timestamp(ivd_entry["window"]["end"])
        overlapping = []
        for period in ("before", "after"):
            entry = bda.get(period)
            if isinstance(entry, dict) and "window" in entry:
                p_start = pd.Timestamp(entry["window"]["start"])
                p_end   = pd.Timestamp(entry["window"]["end"])
                if p_start <= gt_end and p_end >= gt_start:
                    overlapping.append(period)
        if overlapping:
            periods = " and ".join(overlapping)
            limitations.append(
                f"The '{periods}' comparison window overlaps the originally injected incident window "
                f"({gt_start} to {gt_end}), so it is not a fully clean baseline — the detected window was "
                "narrower than the injected one, and the trimmed edge hours fall into this comparison period."
            )

    return limitations


# ---------------------------------------------------------------------------
# Evidence pack assembly
# ---------------------------------------------------------------------------

def build_evidence_pack(
    incident: dict,
    df: pd.DataFrame,
    anomaly_index: dict,
    ivd_by_incident: dict,
    total_segment_count: int,
    df_min: pd.Timestamp,
    df_max: pd.Timestamp,
) -> dict:
    incident_id = incident["incident_id"]
    window_start = pd.Timestamp(incident["window"]["start"])
    window_end   = pd.Timestamp(incident["window"]["end"])
    scope = incident["affected_scope"]
    scope_mask = _scope_mask(df, scope)

    bounds = _period_bounds(window_start, window_end, df_min, df_max)
    bda = build_before_during_after(df, scope_mask, bounds)
    decline_evidence = build_decline_code_evidence(df, scope_mask, window_start, window_end)
    segment_evidence = build_segment_evidence(incident, anomaly_index)
    control_comparison = build_control_comparison(
        df, incident, scope_mask, window_start, window_end, total_segment_count
    )
    primary_metric_summary = build_primary_metric_summary(incident)

    ivd_entry = ivd_by_incident.get(incident_id)
    notes = build_evidence_notes(incident, bda, decline_evidence, ivd_entry)
    limitations = build_data_limitations(bda, ivd_entry)

    return {
        "evidence_pack_id":       f"EP-{incident_id}",
        "incident_id":            incident_id,
        "title":                  incident["title"],
        "candidate_cause_flag":   incident["candidate_cause_flag"],
        "severity":               incident["severity"],
        "status":                 incident["status"],
        "ground_truth_match":     incident.get("ground_truth_match"),
        "window":                 incident["window"],
        "affected_scope":         scope,
        "affected_segment_count": incident["affected_segment_count"],
        "metrics_involved":       incident["metrics_involved"],
        "primary_metric_summary": primary_metric_summary,
        "before_during_after":    bda,
        "decline_code_evidence":  decline_evidence,
        "segment_evidence":       segment_evidence,
        "control_comparison":     control_comparison,
        "supporting_anomaly_ids": incident["supporting_anomaly_ids"],
        "allowed_root_causes":    ALLOWED_ROOT_CAUSES,
        "evidence_notes":         notes,
        "data_limitations":       limitations,
        "llm_grounding_rules":    LLM_GROUNDING_RULES,
    }


def build_all_evidence_packs(
    transactions_path: Optional[str] = None,
    incidents_path: Optional[str] = None,
    anomalies_path: Optional[str] = None,
    ivd_path: Optional[str] = None,
) -> tuple[list[dict], list[str]]:
    """
    All path arguments are optional and default to the standard data/*.json
    files (unchanged CLI behavior). Pass overrides to build evidence packs
    for an alternate dataset (e.g. an uploaded one) without touching the
    default files.
    """
    incidents = load_incidents(incidents_path)
    anomaly_index = load_anomaly_index(anomalies_path)
    ivd_by_incident = load_ivd_by_incident(ivd_path)

    df = load_transactions(transactions_path)
    total_segment_count = int(df.groupby(SEGMENT_COLS).ngroups)
    df_min, df_max = df["timestamp"].min(), df["timestamp"].max()

    packs = []
    warnings = []
    for incident in incidents:
        pack = build_evidence_pack(
            incident, df, anomaly_index, ivd_by_incident, total_segment_count, df_min, df_max
        )
        packs.append(pack)

        if pack["decline_code_evidence"]["total_decline_count"] == 0:
            warnings.append(f"{pack['evidence_pack_id']}: no decline codes found in the incident window.")
        for period in ("before", "during", "after"):
            entry = pack["before_during_after"].get(period)
            if isinstance(entry, dict):
                if entry.get("error"):
                    warnings.append(f"{pack['evidence_pack_id']}: no data for '{period}' period.")
                elif entry.get("insufficient_data"):
                    warnings.append(f"{pack['evidence_pack_id']}: '{period}' period is outside the available data range.")

    return packs, warnings


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Phase 4 — building evidence packs...")
    packs, warnings = build_all_evidence_packs()

    print(f"  Writing {EVIDENCE_PACKS_PATH} ({len(packs)} evidence packs) ...")
    with open(EVIDENCE_PACKS_PATH, "w") as f:
        json.dump(packs, f, indent=2, default=str)

    print()
    print("=" * 68)
    print("PHASE 4 SUMMARY")
    print("=" * 68)
    print(f"  Evidence packs created : {len(packs)}")
    print(f"  Incident IDs covered   : {', '.join(p['incident_id'] for p in packs)}")
    print(f"  Evidence pack IDs      : {', '.join(p['evidence_pack_id'] for p in packs)}")
    if warnings:
        print(f"  Warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")
    else:
        print("  Warnings                : none")
    print("=" * 68)


if __name__ == "__main__":
    main()
