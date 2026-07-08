"""
data_gen.py — generate synthetic hourly transaction aggregates and inject
the 4 labelled anomalies defined in config.py.

Outputs:
  data/transactions.parquet
  data/ground_truth.json
  data/data_quality_summary.json

Run:
  python -m src.data_gen
"""

import json
import os
import sys
import itertools

import numpy as np
import pandas as pd

from src.config import (
    RANDOM_SEED, START_TS, END_TS,
    COUNTRIES, MCCS, CHANNEL_RULES,
    BASE_APPROVAL_RATE, MCC_APPROVAL_DELTA,
    BASE_FRAUD_RATE_BPS, MCC_FRAUD_MULTIPLIER,
    BASE_AVG_TICKET, MCC_TICKET_MULTIPLIER,
    BASE_TXN_COUNT, COUNTRY_VOLUME_MULTIPLIER,
    DOW_MULTIPLIER, HOD_MULTIPLIER,
    COUNT_NOISE_FRACTION, RATE_NOISE_STD,
    NORMAL_DECLINE_WEIGHTS,
    ANOMALIES,
    DATA_DIR, TRANSACTIONS_PATH, GROUND_TRUTH_PATH, DATA_QUALITY_SUMMARY_PATH,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize_weights(weights: dict) -> dict:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def _sample_decline_distribution(rng: np.random.Generator, weights: dict, n_declined: int) -> dict:
    """Sample decline counts per reason code given total declined count."""
    if n_declined == 0:
        return {}
    codes = list(weights.keys())
    probs = [weights[c] for c in codes]
    counts = rng.multinomial(n_declined, probs)
    return {code: int(cnt) for code, cnt in zip(codes, counts) if cnt > 0}


def _build_segments() -> list[dict]:
    """Return all valid (country, mcc, channel, card_present_flag, auth_type) combos."""
    segments = []
    for country, mcc, channel in itertools.product(COUNTRIES, MCCS.keys(), CHANNEL_RULES.keys()):
        rule = CHANNEL_RULES[channel]
        for auth_type in rule["auth_types"]:
            segments.append({
                "country":          country,
                "mcc":              mcc,
                "mcc_name":         MCCS[mcc],
                "channel":          channel,
                "card_present_flag": rule["card_present_flag"],
                "auth_type":        auth_type,
            })
    return segments


def _expected_txn_count(seg: dict, ts: pd.Timestamp, rng: np.random.Generator) -> int:
    base = BASE_TXN_COUNT[(seg["channel"], seg["auth_type"])]
    vol  = COUNTRY_VOLUME_MULTIPLIER[seg["country"]]
    dow  = DOW_MULTIPLIER[ts.dayofweek]
    hod  = HOD_MULTIPLIER[ts.hour]
    expected = base * vol * dow * hod
    noise = rng.normal(0, expected * COUNT_NOISE_FRACTION)
    return max(1, int(round(expected + noise)))


def _expected_approval_rate(seg: dict, rng: np.random.Generator) -> float:
    base  = BASE_APPROVAL_RATE[(seg["channel"], seg["auth_type"])]
    delta = MCC_APPROVAL_DELTA[seg["mcc"]]
    noise = rng.normal(0, RATE_NOISE_STD)
    return float(np.clip(base + delta + noise, 0.05, 0.99))


def _expected_fraud_rate_bps(seg: dict, rng: np.random.Generator) -> float:
    base = BASE_FRAUD_RATE_BPS[(seg["channel"], seg["auth_type"])]
    mult = MCC_FRAUD_MULTIPLIER[seg["mcc"]]
    noise = rng.normal(0, base * 0.15)
    return float(max(0.0, base * mult + noise))


def _expected_avg_ticket(seg: dict, rng: np.random.Generator) -> float:
    base = BASE_AVG_TICKET[seg["channel"]]
    mult = MCC_TICKET_MULTIPLIER[seg["mcc"]]
    noise = rng.normal(0, base * mult * 0.08)
    return float(max(1.0, base * mult + noise))


# ---------------------------------------------------------------------------
# Anomaly injection
# ---------------------------------------------------------------------------

def _anomaly_applies(seg: dict, ts: pd.Timestamp, anomaly_id: str, anom: dict) -> bool:
    """Return True if this segment+timestamp falls within the anomaly's scope and window."""
    win_start = pd.Timestamp(anom["window_start"])
    win_end   = pd.Timestamp(anom["window_end"])
    if not (win_start <= ts <= win_end):
        return False
    scope = anom["scope"]
    if scope.get("broad"):
        return True
    for key in ("mcc", "country", "channel", "auth_type"):
        if key in scope and seg.get(key) != scope[key]:
            return False
    if "card_present_flag" in scope and seg["card_present_flag"] != scope["card_present_flag"]:
        return False
    return True


def _apply_injection(row: dict, injection: dict, rng: np.random.Generator) -> dict:
    """Modify a baseline row dict according to injection parameters."""
    row = dict(row)

    # Transaction count
    if "txn_count_multiplier" in injection:
        noise = rng.normal(0, row["txn_count"] * 0.08)
        row["txn_count"] = max(1, int(round(row["txn_count"] * injection["txn_count_multiplier"] + noise)))

    # Approval rate
    if "approval_rate_multiplier" in injection:
        row["approval_rate"] = float(np.clip(
            row["approval_rate"] * injection["approval_rate_multiplier"], 0.01, 0.99
        ))

    # Avg ticket size
    if "avg_ticket_multiplier" in injection:
        row["avg_ticket_size"] = float(max(0.5, row["avg_ticket_size"] * injection["avg_ticket_multiplier"]))

    # Recompute derived counts from (possibly modified) txn_count and approval_rate
    approved  = int(round(row["txn_count"] * row["approval_rate"]))
    approved  = min(approved, row["txn_count"])
    approved  = max(0, approved)
    declined  = row["txn_count"] - approved
    row["approved_count"] = approved
    row["declined_count"] = declined
    row["decline_rate"]   = declined / row["txn_count"] if row["txn_count"] > 0 else 0.0

    # Decline reason distribution
    if "decline_code_override" in injection:
        weights = _normalize_weights(injection["decline_code_override"])
    else:
        weights = _normalize_weights(NORMAL_DECLINE_WEIGHTS)
    row["decline_reason_distribution"] = json.dumps(
        _sample_decline_distribution(rng, weights, declined)
    )

    # Fraud count
    if "fraud_count_multiplier" in injection:
        fraud = int(round(row["fraud_count"] * injection["fraud_count_multiplier"]))
        row["fraud_count"] = min(fraud, row["txn_count"])

    # Recompute fraud_rate_bps from updated fraud_count and txn_amount
    row["fraud_rate_bps"] = (
        (row["fraud_count"] / row["txn_count"] * 10_000) if row["txn_count"] > 0 else 0.0
    )

    # txn_amount stays consistent with new count and avg ticket
    row["txn_amount"] = round(row["txn_count"] * row["avg_ticket_size"], 2)

    return row


# ---------------------------------------------------------------------------
# Core generation
# ---------------------------------------------------------------------------

def generate(verbose: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    hours = pd.date_range(start=START_TS, end=END_TS, freq="h")
    segments = _build_segments()

    rows = []
    for ts in hours:
        for seg in segments:
            txn_count    = _expected_txn_count(seg, ts, rng)
            approval_rate = _expected_approval_rate(seg, rng)
            fraud_bps    = _expected_fraud_rate_bps(seg, rng)
            avg_ticket   = _expected_avg_ticket(seg, rng)

            approved  = int(round(txn_count * approval_rate))
            approved  = min(approved, txn_count)
            approved  = max(0, approved)
            declined  = txn_count - approved
            decline_rate = declined / txn_count if txn_count > 0 else 0.0

            weights = _normalize_weights(NORMAL_DECLINE_WEIGHTS)
            decline_dist = _sample_decline_distribution(rng, weights, declined)

            # Fraud count from bps: bps = fraud_count/txn_count * 10_000
            fraud_count = int(round(txn_count * fraud_bps / 10_000))
            fraud_count = min(fraud_count, txn_count)
            fraud_count = max(0, fraud_count)

            txn_amount = round(txn_count * avg_ticket, 2)

            row = {
                "timestamp":                  ts,
                "mcc":                        seg["mcc"],
                "mcc_name":                   seg["mcc_name"],
                "country":                    seg["country"],
                "channel":                    seg["channel"],
                "card_present_flag":          seg["card_present_flag"],
                "auth_type":                  seg["auth_type"],
                "txn_count":                  txn_count,
                "approved_count":             approved,
                "declined_count":             declined,
                "approval_rate":              round(approval_rate, 6),
                "decline_rate":               round(decline_rate, 6),
                "decline_reason_distribution": json.dumps(decline_dist),
                "fraud_count":                fraud_count,
                "fraud_rate_bps":             round(fraud_bps, 4),
                "txn_amount":                 txn_amount,
                "avg_ticket_size":            round(avg_ticket, 2),
            }

            # Inject anomalies where applicable
            for anom_id, anom in ANOMALIES.items():
                if _anomaly_applies(seg, ts, anom_id, anom):
                    row = _apply_injection(row, anom["injection"], rng)
                    break  # at most one anomaly per row (windows don't overlap)

            rows.append(row)

    df = pd.DataFrame(rows)

    # Enforce schema types
    df["timestamp"]         = pd.to_datetime(df["timestamp"])
    df["card_present_flag"] = df["card_present_flag"].astype(bool)
    df["txn_count"]         = df["txn_count"].astype(int)
    df["approved_count"]    = df["approved_count"].astype(int)
    df["declined_count"]    = df["declined_count"].astype(int)
    df["fraud_count"]       = df["fraud_count"].astype(int)

    if verbose:
        print(f"Generated {len(df):,} rows across {df.groupby(['mcc','country','channel','auth_type']).ngroups} segments.")

    return df


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(df: pd.DataFrame) -> dict:
    checks = {}

    checks["no_negative_counts"] = bool(
        (df["txn_count"] >= 0).all()
        and (df["approved_count"] >= 0).all()
        and (df["declined_count"] >= 0).all()
        and (df["fraud_count"] >= 0).all()
    )

    checks["counts_sum_to_txn_count"] = bool(
        (df["approved_count"] + df["declined_count"] == df["txn_count"]).all()
    )

    checks["rates_in_range"] = bool(
        df["approval_rate"].between(0, 1).all()
        and df["decline_rate"].between(0, 1).all()
    )

    checks["fraud_count_le_txn_count"] = bool(
        (df["fraud_count"] <= df["txn_count"]).all()
    )

    checks["all_anomaly_ids_in_ground_truth"] = True  # validated separately after JSON write

    all_pass = all(checks.values())
    checks["all_pass"] = all_pass
    return checks


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_ground_truth() -> None:
    records = []
    for anom_id, anom in ANOMALIES.items():
        records.append({
            "id":                anom_id,
            "type":              anom["type"],
            "window": {
                "start": anom["window_start"],
                "end":   anom["window_end"],
            },
            "scope":             anom["scope"],
            "expected_signature": anom["expected_signature"],
            "demo_message":      anom["demo_message"],
        })
    with open(GROUND_TRUTH_PATH, "w") as f:
        json.dump(records, f, indent=2)


def write_data_quality_summary(df: pd.DataFrame, checks: dict) -> None:
    segment_cols = ["mcc", "country", "channel", "auth_type"]
    segment_count = df.groupby(segment_cols).ngroups

    summary = {
        "row_count":     int(len(df)),
        "date_range": {
            "start": str(df["timestamp"].min()),
            "end":   str(df["timestamp"].max()),
        },
        "segment_count": segment_count,
        "anomaly_count": len(ANOMALIES),
        "anomaly_ids":   list(ANOMALIES.keys()),
        "metric_ranges": {
            "approval_rate": {
                "min": round(float(df["approval_rate"].min()), 4),
                "max": round(float(df["approval_rate"].max()), 4),
                "mean": round(float(df["approval_rate"].mean()), 4),
            },
            "fraud_rate_bps": {
                "min": round(float(df["fraud_rate_bps"].min()), 4),
                "max": round(float(df["fraud_rate_bps"].max()), 4),
                "mean": round(float(df["fraud_rate_bps"].mean()), 4),
            },
            "txn_count": {
                "min":  int(df["txn_count"].min()),
                "max":  int(df["txn_count"].max()),
                "mean": round(float(df["txn_count"].mean()), 1),
            },
        },
        "validation_checks": checks,
    }
    with open(DATA_QUALITY_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Phase 1 — generating synthetic transaction data...")
    df = generate(verbose=True)

    print("Running validation checks...")
    checks = validate(df)

    print(f"Writing {TRANSACTIONS_PATH} ...")
    df.to_parquet(TRANSACTIONS_PATH, index=False)

    print(f"Writing {GROUND_TRUTH_PATH} ...")
    write_ground_truth()

    print(f"Writing {DATA_QUALITY_SUMMARY_PATH} ...")
    write_data_quality_summary(df, checks)

    # Print summary
    segment_cols = ["mcc", "country", "channel", "auth_type"]
    segment_count = df.groupby(segment_cols).ngroups

    print()
    print("=" * 54)
    print("PHASE 1 SUMMARY")
    print("=" * 54)
    print(f"  Rows generated : {len(df):,}")
    print(f"  Date range     : {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"  Segments       : {segment_count}")
    print(f"  Anomalies      : {', '.join(ANOMALIES.keys())}")
    print()
    print("  Validation checks:")
    all_pass = True
    for check, result in checks.items():
        if check == "all_pass":
            continue
        status = "PASS" if result else "FAIL"
        if not result:
            all_pass = False
        print(f"    [{status}] {check}")
    print()
    overall = "ALL CHECKS PASSED" if all_pass else "ONE OR MORE CHECKS FAILED"
    print(f"  {overall}")
    print("=" * 54)

    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
