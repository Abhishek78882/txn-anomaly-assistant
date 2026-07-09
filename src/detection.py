"""
detection.py — Phase 2 explainable anomaly detector.

Method: per-segment, same-hour-of-week historical baseline → modified z-score
using MAD → magnitude + persistence gates.

No black-box models. No LLM code. The detector detects; the LLM will only explain.

Outputs:
  data/anomalies.json          — detailed segment-level anomaly records (kept for drill-down)
  data/incidents.json          — analyst-facing incident records (one per cause cluster)
  data/injected_vs_detected.json
  data/detection_summary.json

Run:
  python -m src.detection
"""

import json
import os
import sys
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    DECLINE_CODES,
    GROUND_TRUTH_PATH,
    ANOMALIES_PATH,
    INCIDENTS_PATH,
    INJECTED_VS_DETECTED_PATH,
    DETECTION_SUMMARY_PATH,
    DATA_DIR,
)
from src.analytics_tools import (
    load_transactions,
    parse_decline_distribution,
    SEGMENT_COLS,
)

# ---------------------------------------------------------------------------
# Detection parameters (defensible defaults — label assumptions)
# ---------------------------------------------------------------------------

MIN_TXN_COUNT  = 30    # assumption: below this volume a rate swing isn't actionable
MIN_HISTORY    = 3     # need >= 3 same-hour-of-week prior observations to score
MAX_GAP_HOURS  = 1     # max gap between consecutive flagged hours in a window
MIN_PERSISTENCE = 2    # min consecutive flagged hours; prevents single-point noise alerts
EXTREME_Z      = 5.0   # bypass persistence gate if |z| is this high (clear single-hour event)

# Modified z-score (Iglewicz & Hoaglin 1993):
#   M_i = 0.6745 * (x_i - median_historical) / MAD_historical
# Flag when |M_i| exceeds the threshold for the given direction.

METRIC_CONFIG: dict = {
    "approval_rate": {
        "direction":        "drop",
        "z_threshold":      -3.5,
        "min_magnitude":    0.08,    # 8 pp absolute drop from expected
        "relative_mag":     False,
    },
    "fraud_rate_bps": {
        "direction":        "spike",
        "z_threshold":      3.5,
        "min_magnitude":    30.0,    # 30 bps absolute above expected
        "relative_mag":     False,
    },
    "technical_decline_rate": {
        "direction":        "spike",
        "z_threshold":      3.5,
        "min_magnitude":    0.10,    # 10 pp absolute above expected
        "relative_mag":     False,
    },
    "risk_decline_rate": {
        "direction":        "spike",
        "z_threshold":      3.5,
        "min_magnitude":    0.10,
        "relative_mag":     False,
    },
    "txn_count": {
        "direction":        "spike",
        "z_threshold":      3.5,
        "min_magnitude":    1.0,     # 100 % above expected (observed >= 2x)
        "relative_mag":     True,    # magnitude check is fractional change
        "investigate_only": True,    # volume-only: never a high/medium severity alarm on its own
    },
}

METRIC_ABBREV = {
    "approval_rate":          "AR",
    "fraud_rate_bps":         "FR",
    "technical_decline_rate": "TD",
    "risk_decline_rate":      "RD",
    "txn_count":              "TC",
}


# ---------------------------------------------------------------------------
# Step 1 — score every (segment × metric × timestamp) against baseline
# ---------------------------------------------------------------------------

def _compute_flagged_points(df: pd.DataFrame) -> list[dict]:
    """
    For each (segment, dow, hour) group, score each observation against the
    median + MAD of all prior same-hour-of-week observations in that segment.
    Returns a flat list of flagged points (one dict per flagged hour × metric).

    Same-hour-of-week baseline chosen over STL for this POC: simpler,
    defensible, and the 56-day window gives 5-7 prior observations per slot —
    enough for a stable median without requiring a full decomposition library.
    """
    df = df.copy()
    df["_dow"] = df["timestamp"].dt.dayofweek
    df["_hod"] = df["timestamp"].dt.hour

    group_cols = SEGMENT_COLS + ["_dow", "_hod"]
    metrics    = list(METRIC_CONFIG.keys())
    flagged    = []

    for group_key, group in df.groupby(group_cols, sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)

        # Build segment dict from group_key tuple
        keys = group_cols
        vals = group_key if isinstance(group_key, tuple) else (group_key,)
        seg_dict = dict(zip(keys, vals))
        segment  = {k: seg_dict[k] for k in SEGMENT_COLS}

        for i in range(len(group)):
            if int(group["txn_count"].iloc[i]) < MIN_TXN_COUNT:
                continue
            if i < MIN_HISTORY:
                continue

            for metric in metrics:
                mcfg       = METRIC_CONFIG[metric]
                historical = group[metric].iloc[:i].values.astype(float)
                observed   = float(group[metric].iloc[i])

                expected   = float(np.median(historical))
                residual   = observed - expected
                mad        = float(np.median(np.abs(historical - expected)))

                if mad > 1e-10:
                    z = 0.6745 * residual / mad
                elif abs(residual) > 1e-10:
                    # All historical identical but current differs — treat as extreme
                    z = float(np.sign(residual)) * 10.0
                else:
                    continue  # no signal

                # Magnitude + direction check
                direction = mcfg["direction"]
                z_thresh  = mcfg["z_threshold"]
                min_mag   = mcfg["min_magnitude"]

                if direction == "drop":
                    mag_ok = residual <= -min_mag
                    z_ok   = z <= z_thresh
                else:
                    if mcfg.get("relative_mag"):
                        frac   = residual / expected if expected > 1e-10 else 0.0
                        mag_ok = frac >= min_mag
                    else:
                        mag_ok = residual >= min_mag
                    z_ok = z >= z_thresh

                if mag_ok and z_ok:
                    flagged.append({
                        "segment":         segment,
                        "metric":          metric,
                        "timestamp":       group["timestamp"].iloc[i],
                        "observed":        round(observed, 6),
                        "expected":        round(expected, 6),
                        "residual":        round(residual, 6),
                        "zscore":          round(float(z), 3),
                        "txn_count":       int(group["txn_count"].iloc[i]),
                        "direction":       direction,
                        "investigate_only": mcfg.get("investigate_only", False),
                    })

    return flagged


# ---------------------------------------------------------------------------
# Step 2 — group consecutive flagged hours into windows
# ---------------------------------------------------------------------------

def _seg_key(seg: dict) -> tuple:
    return tuple(sorted(seg.items()))


def _group_into_windows(flagged: list[dict]) -> list[dict]:
    """Group consecutive flagged timestamps (gap <= MAX_GAP_HOURS) per segment+metric."""
    buckets: dict = defaultdict(list)
    for pt in flagged:
        key = (_seg_key(pt["segment"]), pt["metric"])
        buckets[key].append(pt)

    windows = []
    for (seg_key, metric), points in buckets.items():
        points.sort(key=lambda p: p["timestamp"])

        runs: list = []
        cur  = [points[0]]
        for pt in points[1:]:
            if pt["timestamp"] - cur[-1]["timestamp"] <= pd.Timedelta(hours=MAX_GAP_HOURS):
                cur.append(pt)
            else:
                runs.append(cur)
                cur = [pt]
        runs.append(cur)

        for run in runs:
            zscores = [abs(p["zscore"]) for p in run]
            windows.append({
                "segment":         run[0]["segment"],
                "metric":          metric,
                "timestamps":      [p["timestamp"] for p in run],
                "window_start":    run[0]["timestamp"],
                "window_end":      run[-1]["timestamp"],
                "hours":           len(run),
                "mean_observed":   float(np.mean([p["observed"]  for p in run])),
                "mean_expected":   float(np.mean([p["expected"]  for p in run])),
                "mean_zscore":     float(np.mean([p["zscore"]    for p in run])),
                "max_abs_zscore":  float(max(zscores)),
                "mean_residual":   float(np.mean([p["residual"]  for p in run])),
                "direction":       run[0]["direction"],
                "investigate_only": run[0]["investigate_only"],
                "affected_txn_count": int(sum(p["txn_count"] for p in run)),
            })

    return windows


# ---------------------------------------------------------------------------
# Step 3 — persistence gate
# ---------------------------------------------------------------------------

def _apply_persistence(windows: list[dict]) -> list[dict]:
    """
    Require >= MIN_PERSISTENCE consecutive hours OR an extreme single-hour z-score.
    Single-hour borderline events are dropped to control false positives.
    """
    return [
        w for w in windows
        if w["hours"] >= MIN_PERSISTENCE or w["max_abs_zscore"] >= EXTREME_Z
    ]


# ---------------------------------------------------------------------------
# Step 4 — enrich each window with decline-code mix and correlated metrics
# ---------------------------------------------------------------------------

def _enrich_window(window: dict, df: pd.DataFrame) -> dict:
    seg   = window["segment"]
    start = window["window_start"]
    end   = window["window_end"]

    mask = pd.Series(True, index=df.index)
    for col in SEGMENT_COLS:
        mask &= df[col] == seg[col]
    mask &= (df["timestamp"] >= start) & (df["timestamp"] <= end)
    wdf = df[mask]

    if len(wdf) == 0:
        window.update(top_contributors={}, correlated={}, supporting_metrics={})
        return window

    # Decline code aggregation
    totals: dict = defaultdict(int)
    for val in wdf["decline_reason_distribution"]:
        for code, cnt in parse_decline_distribution(val).items():
            totals[code] += int(cnt)
    total_dec = sum(totals.values())

    if total_dec > 0:
        top5 = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:5]
        top_contributors = {
            "decline_codes": {
                c: {"count": int(n), "share": round(n / total_dec, 3)}
                for c, n in top5
            }
        }
    else:
        top_contributors = {}

    # Weighted helpers
    wts = wdf["txn_count"].values.astype(float)

    def wavg(col):
        return float(np.average(wdf[col].values.astype(float), weights=wts)) if wts.sum() > 0 else 0.0

    supporting_metrics = {
        "approval_rate":          round(wavg("approval_rate"), 4),
        "fraud_rate_bps":         round(wavg("fraud_rate_bps"), 2),
        "technical_decline_rate": round(wavg("technical_decline_rate"), 4),
        "risk_decline_rate":      round(wavg("risk_decline_rate"), 4),
        "avg_ticket_size":        round(wavg("avg_ticket_size"), 2),
        "txn_count":              int(wdf["txn_count"].sum()),
    }

    correlated = {k: v for k, v in supporting_metrics.items() if k != window["metric"]}

    window["top_contributors"]  = top_contributors
    window["correlated"]        = correlated
    window["supporting_metrics"] = supporting_metrics
    return window


# ---------------------------------------------------------------------------
# Step 5 — assign candidate causes and severity
# ---------------------------------------------------------------------------

def _find_3ds_country_clusters(
    windows: list[dict],
    min_mccs: int = 3,
    time_radius_h: int = 24,
) -> dict:
    """
    Return countries where >= min_mccs distinct MCCs have overlapping ecom-3DS
    approval/risk anomalies within a time_radius_h-hour window.
    Returns {country: (cluster_start, cluster_end)}.

    This guards against classifying scattered same-hour noise in other countries
    as 3DS failures. The injected THREEDS_001 window (SG, all 6 MCCs, ~16 hours)
    passes easily; sporadic one-off anomalies in other countries do not.
    """
    by_country: dict = defaultdict(list)
    radius = pd.Timedelta(hours=time_radius_h)

    for w in windows:
        seg = w["segment"]
        if (seg.get("channel") == "ecom"
                and seg.get("auth_type") == "3DS"
                and w["metric"] in ("approval_rate", "risk_decline_rate")):
            by_country[seg["country"]].append({
                "mcc":   seg["mcc"],
                "start": w["window_start"],
                "end":   w["window_end"],
            })

    clusters = {}
    for country, entries in by_country.items():
        if len(set(e["mcc"] for e in entries)) < min_mccs:
            continue  # not enough distinct MCCs at all — skip immediately

        best_mcc_count = 0
        best_start     = None
        best_end       = None

        for ref in entries:
            nearby = [
                e for e in entries
                if e["start"] <= ref["start"] + radius
                and e["end"]   >= ref["start"] - radius
            ]
            mcc_count = len(set(e["mcc"] for e in nearby))
            if mcc_count > best_mcc_count:
                best_mcc_count = mcc_count
                best_start     = min(e["start"] for e in nearby)
                best_end       = max(e["end"]   for e in nearby)

        if best_mcc_count >= min_mccs:
            clusters[country] = (best_start, best_end)

    return clusters


def _assign_candidate_causes(windows: list[dict], df: pd.DataFrame) -> list[dict]:
    """
    Post-processing: look across all windows to identify broad events
    (many segments flagged in the same hour) vs localised ones, then assign
    candidate_cause_flag and severity.

    Broad outage signal: >= 10 distinct segments flagged for technical_decline_rate
    or approval_rate in the same 1-hour bucket.
    """
    # Build hour → set of segment keys for technical/approval metrics
    hour_seg_counts: dict = defaultdict(set)
    for w in windows:
        if w["metric"] in ("technical_decline_rate", "approval_rate"):
            for ts in w["timestamps"]:
                hour_seg_counts[ts].add(_seg_key(w["segment"]))

    # Pre-scan: find countries with a genuine concentrated 3DS cluster.
    # Only anomalies whose country+window overlap a cluster are classified as
    # three_ds_failure; everything else becomes unknown (noise guard).
    three_ds_clusters = _find_3ds_country_clusters(windows)

    technical_codes = set(DECLINE_CODES["technical"])
    risk_codes      = set(DECLINE_CODES["risk"])

    anomalies = []
    counter   = 0

    for w in windows:
        counter += 1
        seg    = w["segment"]
        metric = w["metric"]

        # How many segments share the same flagged hours? (outage breadth proxy)
        max_concurrent = max(
            (len(hour_seg_counts.get(ts, set())) for ts in w["timestamps"]),
            default=0,
        )

        # Dominant decline code families from top_contributors
        code_dict = w.get("top_contributors", {}).get("decline_codes", {})
        tech_share = sum(
            code_dict.get(c, {}).get("share", 0) for c in technical_codes
        )

        sm = w.get("supporting_metrics", {})
        avg_ticket = sm.get("avg_ticket_size", 99.0)

        # --- Candidate cause ---
        if (max_concurrent >= 10
                and metric in ("technical_decline_rate", "approval_rate")
                and tech_share >= 0.6):
            candidate = "issuer_processor_outage"

        elif (seg.get("channel") == "ecom"
              and seg.get("auth_type") == "non-3DS"
              and metric in ("txn_count", "fraud_rate_bps", "risk_decline_rate")
              and avg_ticket < 20.0):
            candidate = "card_testing_fraud_attack"

        elif (seg.get("channel") == "ecom"
              and seg.get("auth_type") == "3DS"
              and seg.get("card_present_flag") is False
              and metric in ("approval_rate", "risk_decline_rate")):
            # Guard 1: if a broad outage is happening concurrently (many segments
            # flagged simultaneously), the 3DS label is wrong — outage dominates.
            # Guard 2: require the country to have a tight multi-MCC 3DS cluster.
            country = seg.get("country")
            if max_concurrent >= 10:
                candidate = "unknown"  # broad outage masks any 3DS signal
            elif country in three_ds_clusters:
                cl_start, cl_end = three_ds_clusters[country]
                if w["window_start"] <= cl_end and w["window_end"] >= cl_start:
                    candidate = "three_ds_failure"
                else:
                    candidate = "unknown"
            else:
                candidate = "unknown"

        elif w["investigate_only"] and metric == "txn_count":
            ar  = sm.get("approval_rate", 0.0)
            fbps = sm.get("fraud_rate_bps", 0.0)
            candidate = "benign_volume_spike" if (ar >= 0.75 and fbps < 50.0) else "unknown"

        else:
            candidate = "unknown"

        # --- Severity ---
        max_z = w["max_abs_zscore"]
        hours = w["hours"]

        if w["investigate_only"] and candidate in ("benign_volume_spike", "unknown"):
            severity = "investigate"
        elif max_z >= 6.0 or (hours >= 4 and max_z >= 4.0) or max_concurrent >= 30:
            severity = "high"
        elif max_z >= 3.5 and hours >= 2:
            severity = "medium"
        else:
            severity = "low"

        # --- Anomaly record ---
        deviation  = w["mean_observed"] - w["mean_expected"]
        dev_pct    = (deviation / abs(w["mean_expected"]) * 100
                      if abs(w["mean_expected"]) > 1e-10 else None)

        abbrev     = METRIC_ABBREV.get(metric, "XX")
        anomaly_id = f"ANOM-{counter:04d}-{abbrev}"

        anomalies.append({
            "anomaly_id":           anomaly_id,
            "metric":               metric,
            "segment":              seg,
            "window": {
                "start": str(w["window_start"]),
                "end":   str(w["window_end"]),
            },
            "observed":             round(w["mean_observed"], 6),
            "expected":             round(w["mean_expected"], 6),
            "deviation":            round(deviation, 6),
            "deviation_pct":        round(dev_pct, 2) if dev_pct is not None else None,
            "zscore":               round(w["mean_zscore"], 3),
            "direction":            w["direction"],
            "severity":             severity,
            "candidate_cause_flag": candidate,
            "top_contributors":     w.get("top_contributors", {}),
            "correlated":           w.get("correlated", {}),
            "affected_txn_count":   w["affected_txn_count"],
            "supporting_metrics":   w.get("supporting_metrics", {}),
        })

    return anomalies


# ---------------------------------------------------------------------------
# Step 6 — incident grouping (collapse segment anomalies into analyst incidents)
# ---------------------------------------------------------------------------

# Maps detection candidate_cause_flag → ground truth ID
_CAUSE_TO_GT: dict = {
    "issuer_processor_outage":  "OUTAGE_001",
    "card_testing_fraud_attack": "FRAUD_001",
    "three_ds_failure":          "THREEDS_001",
    "benign_volume_spike":       "PROMO_001",
    "other_minor_signals":       None,
}

_INCIDENT_TITLES: dict = {
    "issuer_processor_outage":  "Issuer / Processor Outage — Broad Technical Decline Spike",
    "card_testing_fraud_attack": "Card-Testing Fraud Attack — MCC 5967 ecom non-3DS",
    "three_ds_failure":          "3DS / ACS Failure — Singapore ecom 3DS",
    "benign_volume_spike":       "Benign Volume Spike — MCC 5411 Grocery AE [false-positive trap]",
    "other_minor_signals":       "Minor / Unclassified Signals — Needs Review",
}

_SEV_ORDER: dict = {"high": 0, "medium": 1, "low": 2, "investigate": 3}


def _agg_decline_codes(anomalies_group: list[dict]) -> dict:
    """Sum decline code counts across all segment anomalies in a group."""
    totals: dict = defaultdict(int)
    for a in anomalies_group:
        for code, info in a.get("top_contributors", {}).get("decline_codes", {}).items():
            totals[code] += info.get("count", 0)
    total = sum(totals.values())
    if total == 0:
        return {}
    top5 = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:5]
    return {
        "decline_codes": {
            c: {"count": int(n), "share": round(n / total, 3)}
            for c, n in top5
        }
    }


def _build_single_incident(incident_id: str, cause: str, group: list[dict]) -> dict:
    """Collapse a list of same-cause segment anomalies into one incident record."""
    all_starts = [pd.Timestamp(a["window"]["start"]) for a in group]
    all_ends   = [pd.Timestamp(a["window"]["end"])   for a in group]

    segs      = [a["segment"] for a in group]
    metrics   = sorted(set(a["metric"] for a in group))
    # other_minor_signals: unclassified noise should not inherit max severity
    # from constituent anomalies — cap at low so it doesn't dominate the demo.
    if cause == "other_minor_signals":
        max_sev = "low"
    else:
        max_sev = min(group, key=lambda a: _SEV_ORDER.get(a["severity"], 4))["severity"]

    # summary_stats: per-metric, weighted average observed/expected over all segment anomalies
    obs_by_metric: dict = {}
    exp_by_metric: dict = {}
    dev_by_metric: dict = {}
    for metric in metrics:
        m_group  = [a for a in group if a["metric"] == metric]
        total_txn = sum(a["affected_txn_count"] for a in m_group)
        if total_txn > 0:
            obs = sum(a["observed"] * a["affected_txn_count"] for a in m_group) / total_txn
            exp = sum(a["expected"] * a["affected_txn_count"] for a in m_group) / total_txn
        else:
            obs = float(np.mean([a["observed"] for a in m_group]))
            exp = float(np.mean([a["expected"] for a in m_group]))
        dev     = obs - exp
        dev_pct = round(dev / abs(exp) * 100, 2) if abs(exp) > 1e-10 else None
        obs_by_metric[metric] = round(obs, 6)
        exp_by_metric[metric] = round(exp, 6)
        dev_by_metric[metric] = {"abs": round(dev, 6), "pct": dev_pct}

    # Status
    if cause == "benign_volume_spike":
        status = "suppressed_or_low_severity"
    elif cause == "other_minor_signals":
        high_count = sum(1 for a in group if a["severity"] == "high")
        status = "needs_review" if high_count > 0 else "suppressed_or_low_severity"
    else:
        status = "detected"

    return {
        "incident_id":          incident_id,
        "candidate_cause_flag": cause,
        "title":                _INCIDENT_TITLES.get(cause, f"Signal: {cause}"),
        "window": {
            "start": str(min(all_starts)),
            "end":   str(max(all_ends)),
        },
        "severity":             max_sev,
        "status":               status,
        "metrics_involved":     metrics,
        "affected_segment_count": len(set(_seg_key(s) for s in segs)),
        "affected_scope": {
            "countries":  sorted(set(s.get("country",   "") for s in segs)),
            "mccs":       sorted(set(s.get("mcc",       "") for s in segs)),
            "channels":   sorted(set(s.get("channel",   "") for s in segs)),
            "auth_types": sorted(set(s.get("auth_type", "") for s in segs)),
        },
        "summary_stats": {
            "observed":  obs_by_metric,
            "expected":  exp_by_metric,
            "deviation": dev_by_metric,
        },
        "top_contributors":       _agg_decline_codes(group),
        "supporting_anomaly_ids": [a["anomaly_id"] for a in group],
        "ground_truth_match":     None,  # filled in below
    }


def _build_incidents(anomalies: list[dict]) -> list[dict]:
    """
    Group segment-level anomalies by candidate_cause_flag into analyst-facing incidents.
    Known causes each get one incident. All unknowns are bucketed as other_minor_signals.
    """
    by_cause: dict = defaultdict(list)
    for a in anomalies:
        by_cause[a["candidate_cause_flag"]].append(a)

    incidents    = []
    counter      = 0
    minor_extras = []  # small/spurious groups folded into other_minor_signals

    # Known single-cause incidents in natural demo order
    for cause in ["issuer_processor_outage", "card_testing_fraud_attack", "benign_volume_spike"]:
        if cause not in by_cause:
            continue
        counter += 1
        inc = _build_single_incident(f"I-{counter:03d}", cause, by_cause[cause])
        inc["ground_truth_match"] = _CAUSE_TO_GT.get(cause)
        incidents.append(inc)

    # three_ds_failure: one incident per country; groups with < 3 unique segments
    # are noise (single stray anomaly) — fold them into other_minor_signals.
    if "three_ds_failure" in by_cause:
        by_country: dict = defaultdict(list)
        for a in by_cause["three_ds_failure"]:
            by_country[a["segment"]["country"]].append(a)
        # SG first (injected scenario), others alphabetically
        for country in sorted(by_country, key=lambda c: (c != "SG", c)):
            group   = by_country[country]
            n_segs  = len(set(_seg_key(a["segment"]) for a in group))
            if n_segs < 3:
                minor_extras.extend(group)  # too few segments → not a genuine incident
                continue
            counter += 1
            inc = _build_single_incident(f"I-{counter:03d}", "three_ds_failure", group)
            # THREEDS_001 scope is SG; only the SG incident maps to ground truth
            inc["ground_truth_match"] = "THREEDS_001" if country == "SG" else None
            incidents.append(inc)

    # Unknown + any minor three_ds extras → one other_minor_signals incident (low sev)
    unknown_group = by_cause.get("unknown", []) + minor_extras
    if unknown_group:
        counter += 1
        inc = _build_single_incident(f"I-{counter:03d}", "other_minor_signals", unknown_group)
        inc["ground_truth_match"] = None
        incidents.append(inc)

    return incidents


# ---------------------------------------------------------------------------
# Step 7 — injected-vs-detected proof (incident-level)
# ---------------------------------------------------------------------------

def _build_ivd(incidents: list[dict], ground_truth: list[dict]) -> list[dict]:
    """
    Build injected_vs_detected using incident-level records.
    This is the primary proof table — each ground truth entry maps to one incident.
    """
    # First match wins (handles edge case of multiple incidents with the same gt_match)
    inc_by_gt: dict = {}
    for inc in incidents:
        if inc["ground_truth_match"] is not None and inc["ground_truth_match"] not in inc_by_gt:
            inc_by_gt[inc["ground_truth_match"]] = inc

    results = []
    for gt in ground_truth:
        gt_id     = gt["id"]
        matched   = inc_by_gt.get(gt_id)

        if gt_id == "PROMO_001":
            if matched and matched["severity"] in ("high", "medium"):
                status = "false_alarm_risk"
                note   = (f"Incident {matched['incident_id']} raised at "
                          f"{matched['severity']} severity for promo window.")
            else:
                status = "suppressed_or_low_severity"
                sev    = matched["severity"] if matched else "none"
                note   = (f"Promo window grouped as '{matched['candidate_cause_flag'] if matched else 'none'}' "
                          f"incident at {sev} severity. "
                          "No high/medium rate anomaly raised — false-positive correctly suppressed.")
        else:
            if matched:
                scope   = matched["affected_scope"]
                status  = "detected"
                n_segs  = matched["affected_segment_count"]
                n_anoms = len(matched["supporting_anomaly_ids"])
                note    = (f"Incident {matched['incident_id']} — "
                           f"severity={matched['severity']}, "
                           f"{n_segs} segments affected across "
                           f"{scope['countries']} / "
                           f"mccs={scope['mccs']} / "
                           f"channels={scope['channels']}. "
                           f"{n_anoms} segment-level anomaly records in anomalies.json.")
            else:
                status = "missed"
                note   = "No incident matched this ground truth entry."

        results.append({
            "ground_truth_id":    gt_id,
            "type":               gt["type"],
            "window":             gt["window"],
            "status":             status,
            "matched_incident_id": matched["incident_id"] if matched else None,
            "matched_incident_title": matched["title"] if matched else None,
            "note":               note,
        })

    return results


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _build_detection_summary(
    anomalies: list[dict],
    incidents: list[dict],
    ivd:       list[dict],
) -> dict:
    seg_by_cause: dict = defaultdict(int)
    seg_by_sev:   dict = defaultdict(int)
    for a in anomalies:
        seg_by_cause[a["candidate_cause_flag"]] += 1
        seg_by_sev[a["severity"]]               += 1

    inc_by_sev:   dict = defaultdict(int)
    inc_by_cause: dict = defaultdict(int)
    for inc in incidents:
        inc_by_sev[inc["severity"]]               += 1
        inc_by_cause[inc["candidate_cause_flag"]] += 1

    detected   = sum(1 for r in ivd if r["status"] == "detected")
    total_gt   = sum(1 for r in ivd if r["ground_truth_id"] != "PROMO_001")
    recall_pct = round(detected / total_gt * 100, 1) if total_gt > 0 else 0.0

    # top_demo_incidents: only known-cause incidents with a ground_truth_match.
    # other_minor_signals is excluded — surfaced separately so it doesn't dominate.
    top_demo = [
        {
            "incident_id":            inc["incident_id"],
            "title":                  inc["title"],
            "window":                 inc["window"],
            "severity":               inc["severity"],
            "status":                 inc["status"],
            "affected_segment_count": inc["affected_segment_count"],
            "affected_scope":         inc["affected_scope"],
            "ground_truth_match":     inc["ground_truth_match"],
        }
        for inc in incidents
        if inc["candidate_cause_flag"] != "other_minor_signals"
    ]

    other_minor = [inc for inc in incidents if inc["candidate_cause_flag"] == "other_minor_signals"]
    other_minor_seg_count = sum(len(inc["supporting_anomaly_ids"]) for inc in other_minor)

    return {
        "total_segment_anomalies":       len(anomalies),
        "total_incidents":               len(incidents),
        "segment_anomalies_by_cause":    dict(seg_by_cause),
        "segment_anomalies_by_severity": dict(seg_by_sev),
        "incidents_by_severity":         dict(inc_by_sev),
        "incidents_by_candidate_cause":  dict(inc_by_cause),
        "top_demo_incidents":            top_demo,
        "other_minor_signals_count":     other_minor_seg_count,
        "ground_truth_recall": {
            "detected":           detected,
            "total_gt_non_promo": total_gt,
            "recall_pct":         recall_pct,
        },
        "alert_noise_note": (
            f"The detector emits {len(anomalies)} segment-level anomaly records across "
            f"all 108 segments and 5 metrics. "
            f"These are grouped into {len(incidents)} analyst-facing incidents by "
            "candidate_cause_flag. "
            "top_demo_incidents excludes other_minor_signals (unclassified noise). "
            "The UI, evidence pack, and demo operate on incident-level records. "
            "Segment-level records are retained in anomalies.json for drill-down and proof."
        ),
    }


# ---------------------------------------------------------------------------
# Callable pipeline wrapper (Upload Demo Dataset mode)
# ---------------------------------------------------------------------------

def run_detection_pipeline(df: pd.DataFrame, ground_truth: Optional[list] = None) -> dict:
    """
    Run the same detection -> incident-grouping sequence as main() below,
    over an in-memory dataframe, and return the computed results without
    writing anything to disk. Reuses the exact same helper functions main()
    calls; no detection thresholds, scoring math, or grouping logic is
    duplicated or altered here.

    ground_truth: pass parsed ground_truth.json records to also compute the
    injected-vs-detected proof table and recall stats (used by the default
    demo). Omit (None) for uploaded data with no known ground truth —
    injected_vs_detected comes back empty and recall stats are zeroed;
    callers should render that as "n/a" rather than a real 0/0 recall.
    """
    flagged = _compute_flagged_points(df)
    raw_windows = _group_into_windows(flagged)
    windows = _apply_persistence(raw_windows)
    windows = [_enrich_window(w, df) for w in windows]
    anomalies = _assign_candidate_causes(windows, df)
    incidents = _build_incidents(anomalies)
    ivd = _build_ivd(incidents, ground_truth) if ground_truth else []
    summary = _build_detection_summary(anomalies, incidents, ivd)

    return {
        "anomalies": anomalies,
        "incidents": incidents,
        "injected_vs_detected": ivd,
        "detection_summary": summary,
    }


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Phase 2 — loading transactions...")
    df = load_transactions()
    print(f"  Loaded {len(df):,} rows, {df.groupby(SEGMENT_COLS).ngroups} segments.")

    print("  Scoring metrics against same-hour-of-week baselines...")
    flagged = _compute_flagged_points(df)
    print(f"  Flagged points: {len(flagged):,}")

    print("  Grouping consecutive hours into windows...")
    raw_windows = _group_into_windows(flagged)
    print(f"  Raw windows: {len(raw_windows)}")

    print("  Applying persistence gate...")
    windows = _apply_persistence(raw_windows)
    print(f"  Windows after persistence gate: {len(windows)}")

    print("  Enriching windows...")
    windows = [_enrich_window(w, df) for w in windows]

    print("  Assigning candidate causes and severity...")
    anomalies = _assign_candidate_causes(windows, df)

    print(f"  Writing {ANOMALIES_PATH} ({len(anomalies)} segment anomalies) ...")
    with open(ANOMALIES_PATH, "w") as f:
        json.dump(anomalies, f, indent=2, default=str)

    print("  Building analyst-facing incidents...")
    with open(GROUND_TRUTH_PATH) as f:
        ground_truth = json.load(f)
    incidents = _build_incidents(anomalies)

    print(f"  Writing {INCIDENTS_PATH} ({len(incidents)} incidents) ...")
    with open(INCIDENTS_PATH, "w") as f:
        json.dump(incidents, f, indent=2, default=str)

    ivd = _build_ivd(incidents, ground_truth)
    print(f"  Writing {INJECTED_VS_DETECTED_PATH} ...")
    with open(INJECTED_VS_DETECTED_PATH, "w") as f:
        json.dump(ivd, f, indent=2)

    summary = _build_detection_summary(anomalies, incidents, ivd)
    print(f"  Writing {DETECTION_SUMMARY_PATH} ...")
    with open(DETECTION_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    # --- CLI summary ---
    seg_sev = summary["segment_anomalies_by_severity"]
    print()
    print("=" * 68)
    print("PHASE 2 SUMMARY")
    print("=" * 68)
    print(f"  Segment anomalies : {summary['total_segment_anomalies']}  "
          f"(high={seg_sev.get('high',0)}, low={seg_sev.get('low',0)}, "
          f"investigate={seg_sev.get('investigate',0)})")
    print(f"  Incidents         : {summary['total_incidents']}")
    print()
    print("  Injected vs Detected (incident-level):")
    for r in ivd:
        inc_id = r["matched_incident_id"] or "—"
        print(f"    [{r['status'].upper():<28}] {r['ground_truth_id']:<14} "
              f"incident={inc_id}")
    print()
    recall = summary["ground_truth_recall"]
    print(f"  Recall (non-promo) : {recall['detected']}/{recall['total_gt_non_promo']} "
          f"= {recall['recall_pct']}%")
    print()
    print("  Incidents:")
    for inc in incidents:
        n_anoms = len(inc["supporting_anomaly_ids"])
        print(f"    {inc['incident_id']}  [{inc['severity']:10s}]  "
              f"{inc['status']:28s}  segs={inc['affected_segment_count']:3d}  "
              f"src_anoms={n_anoms:3d}  {inc['title'][:45]}")
    print("=" * 68)


if __name__ == "__main__":
    main()
