"""
config.py — centralized constants for the txn-anomaly-assistant POC.
All Phase 1 generation parameters live here. Detection thresholds and LLM
settings will be added in later phases.
"""

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
START_TS = "2026-05-01 00:00:00"
END_TS   = "2026-06-25 23:00:00"

# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
COUNTRIES = ["AE", "SA", "IN", "SG", "GB", "US"]

# MCC code -> human-readable name
MCCS = {
    "5411": "grocery",
    "5812": "restaurants",
    "4511": "airlines",
    "5732": "electronics",
    "5967": "direct_marketing",
    "7995": "gambling",
}

# Channel rules:
#   pos  -> card_present=True,  auth_type=["non-3DS"]
#   ecom -> card_present=False, auth_type=["3DS", "non-3DS"]
CHANNEL_RULES = {
    "pos":  {"card_present_flag": True,  "auth_types": ["non-3DS"]},
    "ecom": {"card_present_flag": False, "auth_types": ["3DS", "non-3DS"]},
}

# ---------------------------------------------------------------------------
# Base-rate assumptions by segment type
# Assumption: sourced from published merchant-side proxy ranges; actual issuer
# figures vary by portfolio. Labeled as assumptions — tunable after review.
# ---------------------------------------------------------------------------

# Base approval rates (fraction 0-1)
# Domestic CP non-3DS ~95%; cross-border CNP non-3DS ~85%; CNP 3DS ~80%
# (3DS adds authentication friction, so slightly lower than non-3DS ecom)
BASE_APPROVAL_RATE = {
    ("pos",  "non-3DS"): 0.95,
    ("ecom", "non-3DS"): 0.86,
    ("ecom", "3DS"):     0.80,
}

# MCC-level approval-rate adjustments (additive delta)
# Riskier MCCs have higher declines from fraud rules
MCC_APPROVAL_DELTA = {
    "5411": +0.01,   # grocery: very low risk, slightly better than base
    "5812":  0.00,   # restaurants: neutral
    "4511": -0.02,   # airlines: CNP-heavy, slightly worse
    "5732": -0.01,   # electronics: moderate risk
    "5967": -0.06,   # direct marketing: high decline rate, fraud target
    "7995": -0.08,   # gambling: restricted at many issuers, high decline
}

# Base fraud rates in basis points.
# POC definition: fraud_rate_bps = fraud_count / txn_count * 10_000 (count-based proxy).
# Production systems typically use value-based bps: confirmed_fraud_amount / txn_amount * 10_000,
# which is more accurate but requires chargeback data that arrives 30-90 days after the transaction.
# For real-time detection in this POC, count-based bps is the practical proxy.
# CP card-present fraud is far lower than CNP; CNP dominates modern card fraud.
BASE_FRAUD_RATE_BPS = {
    ("pos",  "non-3DS"): 3.0,
    ("ecom", "non-3DS"): 18.0,
    ("ecom", "3DS"):     10.0,   # 3DS reduces fraud via auth challenge
}

# MCC-level fraud-rate multipliers (multiplicative)
MCC_FRAUD_MULTIPLIER = {
    "5411": 0.6,   # grocery: very low fraud
    "5812": 0.7,   # restaurants: low fraud
    "4511": 1.2,   # airlines: higher ticket, some CNP fraud
    "5732": 1.3,   # electronics: higher value items, targeted
    "5967": 3.5,   # direct marketing: primary card-testing target
    "7995": 4.0,   # gambling: highest fraud concentration
}

# Base average transaction amount (USD equivalent) by channel
BASE_AVG_TICKET = {
    "pos":  45.0,
    "ecom": 85.0,
}

# MCC-level average ticket multipliers
MCC_TICKET_MULTIPLIER = {
    "5411": 0.7,   # grocery: lower basket
    "5812": 0.5,   # restaurants: smaller ticket
    "4511": 4.5,   # airlines: much higher ticket
    "5732": 2.5,   # electronics: higher value
    "5967": 0.3,   # direct marketing: low-value during card testing
    "7995": 1.8,   # gambling: moderate-high
}

# Base hourly transaction count per segment (country x mcc x channel x auth_type)
# Assumption: rough scale for a mid-size issuer; gives visible signal-to-noise ratio
BASE_TXN_COUNT = {
    ("pos",  "non-3DS"): 120,
    ("ecom", "non-3DS"): 80,
    ("ecom", "3DS"):     60,
}

# Country volume multipliers (AE/SG smaller markets than IN/GB/US)
COUNTRY_VOLUME_MULTIPLIER = {
    "AE": 0.6,
    "SA": 0.5,
    "IN": 1.8,
    "SG": 0.7,
    "GB": 1.3,
    "US": 2.0,
}

# ---------------------------------------------------------------------------
# Seasonality
# ---------------------------------------------------------------------------

# Day-of-week multipliers (Mon=0 .. Sun=6); weekends lower volume
DOW_MULTIPLIER = {
    0: 1.00,  # Monday
    1: 1.05,
    2: 1.03,
    3: 1.04,
    4: 1.08,  # Friday slightly higher
    5: 0.75,  # Saturday
    6: 0.65,  # Sunday
}

# Hour-of-day multipliers; low overnight, peaks midday and evening
HOD_MULTIPLIER = {
     0: 0.25,  1: 0.15,  2: 0.10,  3: 0.08,
     4: 0.10,  5: 0.18,  6: 0.35,  7: 0.55,
     8: 0.75,  9: 0.90, 10: 0.95, 11: 1.00,
    12: 1.05, 13: 1.00, 14: 0.95, 15: 0.92,
    16: 0.95, 17: 1.02, 18: 1.10, 19: 1.15,
    20: 1.08, 21: 0.95, 22: 0.75, 23: 0.50,
}

# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
# Poisson noise on counts; small fractional noise on rates
COUNT_NOISE_FRACTION = 0.12   # std dev as fraction of expected count
RATE_NOISE_STD       = 0.015  # absolute std dev on approval/fraud rates

# ---------------------------------------------------------------------------
# Decline reason codes by family
# ---------------------------------------------------------------------------
DECLINE_CODES = {
    "technical": ["91", "96"],
    "risk":      ["05", "59", "61", "62", "65"],
    "account":   ["14", "41", "43", "51", "54"],
}

# Normal decline reason distribution weights (baseline, before anomaly injection)
# Used to build decline_reason_distribution dict per row
NORMAL_DECLINE_WEIGHTS = {
    "05": 0.30,
    "51": 0.20,
    "59": 0.10,
    "91": 0.08,
    "96": 0.05,
    "14": 0.07,
    "54": 0.08,
    "61": 0.06,
    "65": 0.04,
    "41": 0.02,
}

# ---------------------------------------------------------------------------
# Anomaly definitions (locked in PRD Phase 1)
# ---------------------------------------------------------------------------
ANOMALIES = {
    "OUTAGE_001": {
        "type":  "issuer_processor_outage",
        "window_start": "2026-06-08 09:00:00",
        "window_end":   "2026-06-08 14:00:00",
        "scope": {
            "broad": True,          # affects all countries, channels, MCCs
        },
        "injection": {
            # Approval rate drops to ~40-50% of normal
            "approval_rate_multiplier": 0.45,
            # Technical declines dominate: 91/96 get most of decline mass
            "decline_code_override": {"91": 0.55, "96": 0.30, "05": 0.10, "14": 0.05},
            # Volume roughly flat
            "txn_count_multiplier": 1.0,
            # Fraud flat
            "fraud_count_multiplier": 1.0,
        },
        "expected_signature": (
            "approval_rate drops sharply across most segments; "
            "decline codes 91 and 96 dominate; "
            "attempt volume roughly unchanged; fraud flat"
        ),
        "demo_message": (
            "Expected demo interpretation: this window should appear as a sharp "
            "approval-rate drop across most segments on 2026-06-08 09:00-14:00. "
            "91/96 technical declines should dominate the decline mix, pointing to "
            "infrastructure rather than fraud. "
            "Suggested next steps if confirmed: engage processor on-call, enable STIP."
        ),
    },

    "FRAUD_001": {
        "type":  "card_testing_fraud_attack",
        "window_start": "2026-06-15 00:00:00",
        "window_end":   "2026-06-16 23:00:00",
        "scope": {
            "mcc":              "5967",
            "channel":          "ecom",
            "card_present_flag": False,
            "auth_type":        "non-3DS",
        },
        "injection": {
            # Volume spikes 4x (card-testing enumeration burst)
            "txn_count_multiplier": 4.0,
            # Avg ticket drops: low-value micro-transactions
            "avg_ticket_multiplier": 0.15,
            # Fraud count rises significantly
            "fraud_count_multiplier": 8.0,
            # Risk decline codes rise
            "decline_code_override": {"59": 0.40, "05": 0.30, "14": 0.20, "91": 0.05, "96": 0.05},
            # Approval drops as fraud rules trigger
            "approval_rate_multiplier": 0.35,
        },
        "expected_signature": (
            "attempt volume spikes 3-5x on MCC 5967 ecom non-3DS; "
            "avg ticket size drops to micro-transaction range; "
            "fraud_count rises 6-10x; "
            "decline codes 59/05/14 dominate; "
            "approval rate drops sharply on that segment only"
        ),
        "demo_message": (
            "Expected demo interpretation: this window should appear as a concentrated "
            "spike on MCC 5967 ecom non-3DS, 2026-06-15 to 2026-06-16. "
            "Volume ~4x normal, micro-ticket sizes, elevated fraud count, and "
            "risk decline codes 59/05/14 should distinguish this from an outage. "
            "Suggested next steps if confirmed: tighten rules on MCC 5967, "
            "step up 3DS, alert fraud ops."
        ),
    },

    "THREEDS_001": {
        "type":  "three_ds_acs_failure",
        "window_start": "2026-06-20 08:00:00",
        "window_end":   "2026-06-20 23:00:00",
        "scope": {
            "country":  "SG",
            "channel":  "ecom",
            "auth_type": "3DS",
        },
        "injection": {
            # Approval drops for 3DS segment in SG
            "approval_rate_multiplier": 0.50,
            # Authentication failure codes + generic declines
            "decline_code_override": {"65": 0.45, "05": 0.30, "91": 0.15, "59": 0.10},
            # Volume slightly lower (abandonment before auth completes)
            "txn_count_multiplier": 0.80,
            # Fraud flat (this is an auth failure, not a fraud attack)
            "fraud_count_multiplier": 1.0,
        },
        "expected_signature": (
            "approval_rate drops on SG ecom 3DS only; "
            "non-3DS and POS segments unaffected; "
            "decline code 65 (SCA/frequency exceeded or auth failure) rises; "
            "volume slightly lower due to abandonment"
        ),
        "demo_message": (
            "Expected demo interpretation: this window should appear as an "
            "approval-rate drop isolated to SG ecom 3DS, 2026-06-20 08:00-23:00. "
            "POS and non-3DS segments should remain stable, and code 65 should "
            "dominate the decline mix, pointing to an ACS/authentication failure. "
            "Suggested next steps if confirmed: engage the SG ACS/3DS vendor, "
            "consider temporary SCA exemptions where permitted."
        ),
    },

    "PROMO_001": {
        "type":  "benign_promo_spike",
        "window_start": "2026-06-12 10:00:00",
        "window_end":   "2026-06-12 20:00:00",
        "scope": {
            "mcc":     "5411",
            "country": "AE",
        },
        "injection": {
            # Volume spikes 2.5x (promo / flash sale)
            "txn_count_multiplier": 2.5,
            # Approval rate remains healthy
            "approval_rate_multiplier": 1.00,
            # Fraud flat
            "fraud_count_multiplier": 1.0,
            # Ticket size roughly normal (full-price grocery, not micro-txns)
            "avg_ticket_multiplier": 1.0,
        },
        "expected_signature": (
            "volume spikes 2-3x on MCC 5411 grocery in AE; "
            "approval rate remains healthy (>=90%); "
            "fraud rate stays at baseline; "
            "this is a benign promotional event — detector must NOT alarm"
        ),
        "demo_message": (
            "Expected demo interpretation: this window should appear as a volume "
            "spike on MCC 5411 grocery in AE, 2026-06-12 10:00-20:00. "
            "Approval and fraud rates should remain healthy. "
            "This is a false-positive trap: the detector should suppress an alert "
            "here because only volume rises, not the risk rates."
        ),
    },
}

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
DATA_DIR                  = "data"
TRANSACTIONS_PATH         = "data/transactions.parquet"
GROUND_TRUTH_PATH         = "data/ground_truth.json"
DATA_QUALITY_SUMMARY_PATH = "data/data_quality_summary.json"

# Phase 2 — detection outputs
ANOMALIES_PATH             = "data/anomalies.json"
INCIDENTS_PATH             = "data/incidents.json"
INJECTED_VS_DETECTED_PATH  = "data/injected_vs_detected.json"
DETECTION_SUMMARY_PATH     = "data/detection_summary.json"

# Phase 4 — evidence outputs
EVIDENCE_PACKS_PATH        = "data/evidence_packs.json"

# Phase 5 — GenAI diagnosis outputs + LLM settings
DIAGNOSES_PATH             = "data/diagnoses.json"
SAMPLE_QA_PATH             = "data/sample_qa.json"
DEFAULT_GEMINI_MODEL       = "gemini-2.5-flash"

# ---------------------------------------------------------------------------
# Upload Demo Dataset mode — separate output paths so an uploaded run never
# overwrites the default demo's committed data/*.json / transactions.parquet.
# ---------------------------------------------------------------------------
UPLOAD_DIR                       = "data/upload_demo"
UPLOAD_TRANSACTIONS_PATH         = "data/upload_demo/transactions.parquet"
UPLOAD_ANOMALIES_PATH            = "data/upload_demo/anomalies.json"
UPLOAD_INCIDENTS_PATH            = "data/upload_demo/incidents.json"
UPLOAD_INJECTED_VS_DETECTED_PATH = "data/upload_demo/injected_vs_detected.json"
UPLOAD_DETECTION_SUMMARY_PATH    = "data/upload_demo/detection_summary.json"
UPLOAD_EVIDENCE_PACKS_PATH       = "data/upload_demo/evidence_packs.json"

# Prepared, committed sample file for the "Upload demo dataset" flow — the
# exact hourly aggregate schema, exported from the default transactions.parquet.
# Quick variant: a ~27-segment, full-56-day-history subset (~36k rows) that
# preserves all 4 injected scenarios (outage, card-testing fraud, 3DS/ACS
# failure, benign promo spike) for a live pipeline run in under a minute,
# instead of the multi-minute run the full 108-segment/145k-row CSV needs.
DEMO_UPLOAD_CSV_PATH             = "data/demo_upload_transactions_quick.csv"
