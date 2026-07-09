"""
analytics_tools.py — pure dataframe query functions.
Returns small JSON-serializable dicts. No LLM code. No side effects beyond
the module-level cache.
Reused by detection.py (Phase 2), evidence.py (Phase 4), and LLM Q&A (Phase 5).
"""

import json
from typing import Optional

import numpy as np
import pandas as pd

from src.config import DECLINE_CODES, TRANSACTIONS_PATH

# ---------------------------------------------------------------------------
# Module-level cache — avoids re-loading 145K-row parquet on every call.
# Keyed by resolved path so switching between the default dataset and an
# uploaded one (a different path) correctly reloads instead of silently
# returning the other dataset's stale, cached frame.
# ---------------------------------------------------------------------------
_df_cache: Optional[pd.DataFrame] = None
_df_cache_path: Optional[str] = None

SEGMENT_COLS = ["mcc", "country", "channel", "card_present_flag", "auth_type"]

RATE_METRICS = {
    "approval_rate", "decline_rate", "fraud_rate_bps",
    "technical_decline_rate", "risk_decline_rate", "account_decline_rate",
    "avg_ticket_size",
}

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def parse_decline_distribution(value) -> dict:
    """Safely parse decline_reason_distribution from JSON string or dict."""
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add decline-family columns to df.
    technical/risk/account decline counts and rates as fraction of txn_count.
    Rates use txn_count in denominator so they are comparable to approval_rate.
    """
    df = df.copy()

    technical_codes = set(DECLINE_CODES["technical"])
    risk_codes      = set(DECLINE_CODES["risk"])
    account_codes   = set(DECLINE_CODES["account"])

    dists = df["decline_reason_distribution"].apply(parse_decline_distribution)

    df["technical_decline_count"] = dists.apply(
        lambda d: sum(d.get(c, 0) for c in technical_codes)
    ).astype(int)
    df["risk_decline_count"] = dists.apply(
        lambda d: sum(d.get(c, 0) for c in risk_codes)
    ).astype(int)
    df["account_decline_count"] = dists.apply(
        lambda d: sum(d.get(c, 0) for c in account_codes)
    ).astype(int)
    df["total_declines_check"] = (
        df["technical_decline_count"]
        + df["risk_decline_count"]
        + df["account_decline_count"]
    )

    txn = df["txn_count"].replace(0, np.nan)
    df["technical_decline_rate"] = (df["technical_decline_count"] / txn).fillna(0.0)
    df["risk_decline_rate"]      = (df["risk_decline_count"]      / txn).fillna(0.0)
    df["account_decline_rate"]   = (df["account_decline_count"]   / txn).fillna(0.0)

    return df


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def load_transactions(path: Optional[str] = None) -> pd.DataFrame:
    """Load transactions parquet, add derived columns, cache in memory.
    Cache is invalidated automatically when a different path is requested
    than the one currently cached (e.g. switching from the default dataset
    to an uploaded one), so callers don't need to remember to invalidate."""
    global _df_cache, _df_cache_path
    resolved_path = path or TRANSACTIONS_PATH
    if _df_cache is None or _df_cache_path != resolved_path:
        _df_cache = pd.read_parquet(resolved_path)
        _df_cache = add_derived_columns(_df_cache)
        _df_cache["timestamp"] = pd.to_datetime(_df_cache["timestamp"])
        _df_cache_path = resolved_path
    return _df_cache


def invalidate_cache() -> None:
    """Force reload on next load_transactions call (useful in tests, or to
    explicitly drop a previous dataset from memory)."""
    global _df_cache, _df_cache_path
    _df_cache = None
    _df_cache_path = None


def filter_df(df: pd.DataFrame, filters: Optional[dict]) -> pd.DataFrame:
    """
    Filter df by segment dimensions and optional timestamp window.
    Supported keys: mcc, country, channel, card_present_flag, auth_type,
                    start (inclusive), end (inclusive).
    """
    if not filters:
        return df
    mask = pd.Series(True, index=df.index)
    for col in ("mcc", "country", "channel", "auth_type"):
        if col in filters:
            mask &= df[col] == filters[col]
    if "card_present_flag" in filters:
        mask &= df["card_present_flag"] == filters["card_present_flag"]
    if "start" in filters:
        mask &= df["timestamp"] >= pd.Timestamp(filters["start"])
    if "end" in filters:
        mask &= df["timestamp"] <= pd.Timestamp(filters["end"])
    return df[mask]


def _apply_time_filter(df: pd.DataFrame, start, end) -> pd.DataFrame:
    if start is not None:
        df = df[df["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["timestamp"] <= pd.Timestamp(end)]
    return df


def _wavg(series: pd.Series, weights: pd.Series) -> float:
    """Weighted average; falls back to simple mean if weights sum to zero."""
    w = weights.values.astype(float)
    if w.sum() == 0:
        return float(series.mean())
    return float(np.average(series.values.astype(float), weights=w))


# ---------------------------------------------------------------------------
# Analytics functions
# ---------------------------------------------------------------------------

def get_metric_timeseries(
    metric: str,
    filters: Optional[dict] = None,
    start=None,
    end=None,
    granularity: str = "h",
) -> dict:
    """
    Return a timestamped metric series with txn_count for context.
    granularity: 'h' (hourly, default) or 'D' (daily weighted average for rates).
    """
    valid = {
        "approval_rate", "decline_rate", "fraud_rate_bps", "txn_count",
        "technical_decline_rate", "risk_decline_rate", "account_decline_rate",
        "avg_ticket_size",
    }
    if metric not in valid:
        raise ValueError(f"metric must be one of {sorted(valid)}")

    df = load_transactions()
    df = filter_df(df, filters)
    df = _apply_time_filter(df, start, end)

    base = {"metric": metric, "granularity": granularity,
            "filters": filters or {}, "start": str(start), "end": str(end)}

    if len(df) == 0:
        return {**base, "row_count": 0, "data": []}

    if granularity == "h":
        sub = df[["timestamp", metric, "txn_count"]].sort_values("timestamp")
        sub = sub.rename(columns={metric: "value"})
        sub["timestamp"] = sub["timestamp"].astype(str)
        sub["value"] = sub["value"].round(6)
        return {**base, "row_count": len(sub), "data": sub.to_dict("records")}

    if granularity == "D":
        df2 = df.copy()
        df2["date"] = df2["timestamp"].dt.normalize()
        if metric in RATE_METRICS:
            daily = (
                df2.groupby("date")
                .apply(lambda g: pd.Series({
                    "value": _wavg(g[metric], g["txn_count"]),
                    "txn_count": int(g["txn_count"].sum()),
                }))
                .reset_index()
            )
        else:
            daily = (
                df2.groupby("date")
                .agg(value=(metric, "sum"), txn_count=("txn_count", "sum"))
                .reset_index()
            )
        daily["date"] = daily["date"].astype(str)
        daily["value"] = daily["value"].round(6)
        return {**base, "row_count": len(daily), "data": daily.to_dict("records")}

    raise ValueError("granularity must be 'h' or 'D'")


def breakdown_by_dimension(
    metric: str,
    dimension: str,
    filters: Optional[dict] = None,
    start=None,
    end=None,
    top_n: int = 10,
) -> dict:
    """
    Return top contributors for a metric sliced by a dimension.
    dimension: mcc, country, channel, auth_type, or decline_reason_code.
    For decline_reason_code the metric argument is ignored; counts are aggregated
    from the stored decline_reason_distribution column.
    """
    df = load_transactions()
    df = filter_df(df, filters)
    df = _apply_time_filter(df, start, end)

    base = {"metric": metric, "dimension": dimension, "filters": filters or {}}

    if len(df) == 0:
        return {**base, "breakdown": []}

    if dimension == "decline_reason_code":
        totals: dict = {}
        for val in df["decline_reason_distribution"]:
            for code, cnt in parse_decline_distribution(val).items():
                totals[code] = totals.get(code, 0) + cnt
        total_all = sum(totals.values())
        if total_all == 0:
            return {**base, "total_decline_count": 0, "breakdown": []}
        top = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:top_n]
        breakdown = [
            {"code": c, "count": int(n), "share": round(n / total_all, 4)}
            for c, n in top
        ]
        return {**base, "total_decline_count": int(total_all), "breakdown": breakdown}

    if dimension in ("mcc", "country", "channel", "auth_type"):
        if metric in RATE_METRICS:
            grouped = (
                df.groupby(dimension)
                .apply(lambda g: pd.Series({
                    "value": _wavg(g[metric], g["txn_count"]),
                    "txn_count": int(g["txn_count"].sum()),
                }))
                .reset_index()
            )
        else:
            grouped = (
                df.groupby(dimension)
                .agg(value=(metric, "sum"), txn_count=("txn_count", "sum"))
                .reset_index()
            )
        # Sort by value desc for spikes, asc for approval (lower = worse)
        ascending = metric == "approval_rate"
        grouped = grouped.sort_values("value", ascending=ascending).head(top_n)
        grouped["value"] = grouped["value"].round(6)
        grouped["txn_count"] = grouped["txn_count"].astype(int)
        return {**base, "breakdown": grouped[[dimension, "value", "txn_count"]].to_dict("records")}

    raise ValueError(
        "dimension must be one of: mcc, country, channel, auth_type, decline_reason_code"
    )


def compare_windows(
    metric: str,
    filters: Optional[dict],
    window_a: tuple,
    window_b: tuple,
) -> dict:
    """
    Compare metric values between two (start, end) windows.
    Returns observed values for each window, absolute delta, and percent delta.
    window_a / window_b: (start_str, end_str)
    """
    df = load_transactions()
    df = filter_df(df, filters)

    def _window_stat(start, end):
        w = _apply_time_filter(df, start, end)
        if len(w) == 0:
            return None, 0
        txn_sum = int(w["txn_count"].sum())
        if metric in RATE_METRICS:
            return _wavg(w[metric], w["txn_count"]), txn_sum
        return float(w[metric].sum()), txn_sum

    val_a, txn_a = _window_stat(*window_a)
    val_b, txn_b = _window_stat(*window_b)

    if val_a is None or val_b is None:
        return {"error": "insufficient data in one or both windows",
                "metric": metric, "filters": filters or {}}

    abs_delta = val_b - val_a
    pct_delta = (abs_delta / abs(val_a) * 100) if abs(val_a) > 1e-10 else None

    return {
        "metric":  metric,
        "filters": filters or {},
        "window_a": {
            "start": window_a[0], "end": window_a[1],
            "value": round(val_a, 6), "txn_count": txn_a,
        },
        "window_b": {
            "start": window_b[0], "end": window_b[1],
            "value": round(val_b, 6), "txn_count": txn_b,
        },
        "abs_delta": round(abs_delta, 6),
        "pct_delta": round(pct_delta, 2) if pct_delta is not None else None,
    }


def summarize_segment(
    df: pd.DataFrame,
    filters: Optional[dict],
    start,
    end,
) -> dict:
    """
    Return aggregate stats for a filtered segment over a time window.
    Takes an explicit df so callers can pass a pre-loaded frame.
    """
    sub = filter_df(df, filters)
    sub = _apply_time_filter(sub, start, end)

    if len(sub) == 0:
        return {"error": "no data for given filters and window"}

    w = sub["txn_count"].values.astype(float)

    def wavg(col):
        return _wavg(sub[col], sub["txn_count"])

    # Aggregate decline code mix
    totals: dict = {}
    for val in sub["decline_reason_distribution"]:
        for code, cnt in parse_decline_distribution(val).items():
            totals[code] = totals.get(code, 0) + int(cnt)
    total_dec = sum(totals.values())
    code_mix = {
        c: round(n / total_dec, 4)
        for c, n in sorted(totals.items(), key=lambda x: x[1], reverse=True)
    } if total_dec > 0 else {}

    return {
        "txn_count":              int(sub["txn_count"].sum()),
        "approval_rate":          round(wavg("approval_rate"), 6),
        "decline_rate":           round(wavg("decline_rate"), 6),
        "fraud_rate_bps":         round(wavg("fraud_rate_bps"), 4),
        "avg_ticket_size":        round(wavg("avg_ticket_size"), 2),
        "technical_decline_rate": round(wavg("technical_decline_rate"), 6),
        "risk_decline_rate":      round(wavg("risk_decline_rate"), 6),
        "account_decline_rate":   round(wavg("account_decline_rate"), 6),
        "decline_code_mix":       code_mix,
    }
