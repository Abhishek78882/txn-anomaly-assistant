"""
llm_diagnosis.py — Phase 5 GenAI diagnosis layer.

Code has already detected and characterized every incident (detection.py) and
assembled its evidence pack (evidence.py). This module only explains that
evidence in plain language via Gemini. It never reads raw transactions and
never re-derives statistics — every function here takes an evidence pack (or
an incident_id used to look one up) as its only source of truth.

If GEMINI_API_KEY is missing, the SDK is unavailable, or a live call fails
for any reason, every function falls back to a deterministic, rule-based
diagnosis built directly from the evidence pack's own computed fields, so a
demo never breaks on network/API issues.

Run:
  python -m src.llm_diagnosis
"""

import json
import os
import re
from typing import Optional

from dotenv import load_dotenv

from src.config import (
    DATA_DIR,
    EVIDENCE_PACKS_PATH,
    DIAGNOSES_PATH,
    SAMPLE_QA_PATH,
    DEFAULT_GEMINI_MODEL,
)
from src.prompts import (
    SYSTEM_PROMPT,
    DIAGNOSIS_PROMPT_TEMPLATE,
    QA_PROMPT_TEMPLATE,
    ALLOWED_ROOT_CAUSES,
    DIAGNOSIS_RESPONSE_SCHEMA,
)

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or None
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)

DIAGNOSIS_TEMPERATURE = 0.1
QA_TEMPERATURE = 0.1


# ---------------------------------------------------------------------------
# Evidence pack access
# ---------------------------------------------------------------------------

def load_evidence_packs(path: Optional[str] = None) -> list[dict]:
    with open(path or EVIDENCE_PACKS_PATH) as f:
        return json.load(f)


def get_evidence_pack(incident_id: str, path: Optional[str] = None) -> dict:
    for pack in load_evidence_packs(path):
        if pack["incident_id"] == incident_id:
            return pack
    raise ValueError(f"No evidence pack found for incident_id={incident_id!r}")


# ---------------------------------------------------------------------------
# Gemini calls (only touched when use_llm=True and a key is present)
# ---------------------------------------------------------------------------

def _gemini_client():
    from google import genai
    return genai.Client(api_key=GEMINI_API_KEY)


def _diagnose_with_gemini(pack: dict) -> dict:
    from google.genai import types

    client = _gemini_client()
    evidence_json = json.dumps(pack, indent=2, default=str)
    prompt = DIAGNOSIS_PROMPT_TEMPLATE.format(evidence_pack_json=evidence_json)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=DIAGNOSIS_RESPONSE_SCHEMA,
            temperature=DIAGNOSIS_TEMPERATURE,
        ),
    )
    return json.loads(response.text)


def _answer_with_gemini(pack: dict, question: str) -> str:
    from google.genai import types

    client = _gemini_client()
    evidence_json = json.dumps(pack, indent=2, default=str)
    prompt = QA_PROMPT_TEMPLATE.format(evidence_pack_json=evidence_json, question=question)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=QA_TEMPERATURE,
        ),
    )
    return response.text.strip()


# ---------------------------------------------------------------------------
# Deterministic fallback (no LLM call at all)
# ---------------------------------------------------------------------------

_CONFIDENCE_BY_SEVERITY = {"high": "high", "medium": "medium", "low": "low", "investigate": "low"}

_FALLBACK_RECOMMENDED_ACTIONS = {
    "issuer_processor_outage": [
        "Engage the processor/issuer-core on-call team and confirm outage scope.",
        "Enable stand-in processing (STIP) if available to soften impact while the root cause is fixed.",
        "Communicate expected time-to-resolution to affected teams.",
        "Technical declines (91/96) are soft/retryable; automatic retries are safe once the outage clears.",
    ],
    "card_testing_fraud_attack": [
        "Alert fraud operations and tighten velocity/risk rules on the affected MCC.",
        "Consider stepping up 3DS requirements for this MCC and channel.",
        "Review the BIN ranges or IPs driving the spike for a possible block, if identifiable from other tooling.",
        "Do not auto-retry declines from this window; several are risk-based (05/59) or hard account-state "
        "declines (14), which should not be retried.",
    ],
    "three_ds_failure": [
        "Engage the 3DS/ACS vendor for the affected country to confirm authentication service health.",
        "Consider temporary SCA exemptions where regulatorily permitted while the ACS issue persists.",
        "Confirm non-3DS and POS traffic in the same country remain unaffected, using the control comparison.",
    ],
    "benign_volume_spike": [
        "No incident action required; confirm approval and fraud rates stay healthy through the spike.",
        "Optionally tag this window as a known promotional event to suppress future false alarms for this MCC.",
    ],
    "other_minor_signals": [
        "No action recommended without further review; these signals did not meet the threshold for a "
        "classified incident.",
        "Route to an analyst for manual review if the same pattern recurs.",
    ],
    "unknown": [
        "Insufficient evidence to recommend a specific action; escalate to an analyst for manual review.",
    ],
}


def _fallback_diagnosis(pack: dict) -> dict:
    cause = pack.get("candidate_cause_flag", "unknown")
    root_cause = cause if cause in ALLOWED_ROOT_CAUSES else "unknown"
    confidence = _CONFIDENCE_BY_SEVERITY.get(pack.get("severity"), "low")

    summary_bits = [
        f"{pack['title']}.",
        f"Detected window {pack['window']['start']} to {pack['window']['end']}, "
        f"affecting {pack['affected_segment_count']} segment(s).",
    ]
    summary_bits.extend(pack.get("evidence_notes", [])[:2])
    executive_summary = " ".join(summary_bits)

    key_evidence = []
    for metric, stats in pack.get("primary_metric_summary", {}).items():
        if stats.get("observed") is not None and stats.get("expected") is not None:
            key_evidence.append(
                f"{metric}: observed {stats['observed']} vs expected {stats['expected']} "
                f"({stats.get('percent_delta')}% change)."
            )
    top_codes = pack.get("decline_code_evidence", {}).get("top_codes", [])
    if top_codes:
        # 2-decimal percentages are the exact inverse of the 4-decimal fractions
        # evidence.py stores, so this restatement stays verifier-clean.
        codes_str = ", ".join(f"{c['code']} ({c['share'] * 100:.2f}%)" for c in top_codes[:3])
        key_evidence.append(f"Top decline codes during the window: {codes_str}.")
    control_note = pack.get("control_comparison", {}).get("interpretation")
    if control_note:
        key_evidence.append(control_note)

    return {
        "incident_id": pack["incident_id"],
        "root_cause": root_cause,
        "confidence": confidence,
        "executive_summary": executive_summary,
        "key_evidence": key_evidence,
        "recommended_actions": list(_FALLBACK_RECOMMENDED_ACTIONS.get(root_cause, _FALLBACK_RECOMMENDED_ACTIONS["unknown"])),
        "assumptions": [
            "This is a rule-based fallback diagnosis built directly from the evidence pack's own "
            "candidate_cause_flag and computed aggregates, not a language-model interpretation.",
        ],
        "limitations": list(pack.get("data_limitations", [])),
    }


def _fallback_answer(pack: dict, question: str) -> str:
    lines = [
        f"(Rule-based fallback answer — no LLM call was made.) Regarding incident {pack['incident_id']} "
        f"({pack['title']}):"
    ]
    control_note = pack.get("control_comparison", {}).get("interpretation")
    if control_note:
        lines.append(control_note)
    lines.extend(pack.get("evidence_notes", []))
    lines.append(
        "This is a templated summary of the evidence pack's own computed facts, not a direct answer to "
        "your specific question. Enable the Gemini API key for a grounded, question-specific answer."
    )
    return " ".join(lines)


# ---------------------------------------------------------------------------
# Numeric verifier
# ---------------------------------------------------------------------------

_NUM_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")


def _extract_numbers(text: str) -> set:
    numbers = set()
    for match in _NUM_PATTERN.findall(text):
        cleaned = match.rstrip("%").replace(",", "")
        # Ignore very short/generic tokens (e.g. single digits) that would trivially
        # match almost any evidence pack and add noise rather than signal.
        if len(cleaned.replace("-", "").replace(".", "")) >= 2:
            numbers.add(cleaned)
    return numbers


def _matches_evidence(num_str: str, evidence_text: str) -> bool:
    """
    Direct substring match, plus one cheap transform: the evidence pack stores
    shares/rates as fractions (e.g. 0.5488) while a narrative often restates
    the same figure as a percentage (54.88). Checking num/100 at a few decimal
    precisions catches that common, legitimate representation gap without
    turning this into a full tolerance-based numeric reconciler.
    """
    if num_str in evidence_text:
        return True
    try:
        value = float(num_str)
    except ValueError:
        return False
    fraction = value / 100
    # Only check the decimal precisions evidence.py actually rounds to (4 for shares,
    # 6 for rates). Lower precisions (e.g. "0.1") are common substrings of unrelated
    # numbers and would make the verifier too lenient to catch real fabrications.
    return any(f"{fraction:.{decimals}f}" in evidence_text for decimals in (4, 6))


def _unsupported_numeric_claims(text: str, evidence_pack: dict) -> list[str]:
    # Strip commas from both sides so thousands separators ("10,000" in the
    # evidence text vs "10000" extracted from the narrative) don't cause a
    # spurious mismatch.
    evidence_text = json.dumps(evidence_pack, default=str).replace(",", "")
    warnings = []
    for num in sorted(_extract_numbers(text)):
        if not _matches_evidence(num, evidence_text):
            warnings.append(f"Potential unsupported numeric claim: '{num}' not found in evidence pack.")
    return warnings


def verify_diagnosis_against_evidence(diagnosis: dict, evidence_pack: dict) -> list[str]:
    texts = [str(diagnosis.get("executive_summary", ""))]
    for field in ("key_evidence", "recommended_actions", "assumptions", "limitations"):
        texts.extend(str(item) for item in (diagnosis.get(field) or []))
    return _unsupported_numeric_claims(" ".join(texts), evidence_pack)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def diagnose_incident(incident_id: str, use_llm: bool = True, evidence_pack_path: Optional[str] = None) -> dict:
    pack = get_evidence_pack(incident_id, evidence_pack_path)

    if use_llm and GEMINI_API_KEY:
        try:
            diagnosis = _diagnose_with_gemini(pack)
            diagnosis["source"] = "gemini"
        except Exception as exc:
            diagnosis = _fallback_diagnosis(pack)
            diagnosis["source"] = "fallback"
            diagnosis["fallback_reason"] = f"Gemini call failed: {exc}"
    else:
        diagnosis = _fallback_diagnosis(pack)
        diagnosis["source"] = "fallback"
        diagnosis["fallback_reason"] = "GEMINI_API_KEY not set" if not GEMINI_API_KEY else "use_llm=False"

    diagnosis["verifier_warnings"] = verify_diagnosis_against_evidence(diagnosis, pack)
    return diagnosis


def answer_question(
    incident_id: str, question: str, use_llm: bool = True, evidence_pack_path: Optional[str] = None
) -> dict:
    pack = get_evidence_pack(incident_id, evidence_pack_path)

    fallback_reason = None
    if use_llm and GEMINI_API_KEY:
        try:
            answer = _answer_with_gemini(pack, question)
            source = "gemini"
        except Exception as exc:
            answer = _fallback_answer(pack, question)
            source = "fallback"
            fallback_reason = f"Gemini call failed: {exc}"
    else:
        answer = _fallback_answer(pack, question)
        source = "fallback"
        fallback_reason = "GEMINI_API_KEY not set" if not GEMINI_API_KEY else "use_llm=False"

    result = {
        "incident_id": incident_id,
        "question": question,
        "answer": answer,
        "source": source,
    }
    if fallback_reason:
        result["fallback_reason"] = fallback_reason
    result["verifier_warnings"] = _unsupported_numeric_claims(answer, pack)
    return result


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

TARGET_INCIDENT_IDS = ["I-001", "I-002", "I-003", "I-004"]
SAMPLE_QA_INCIDENT_ID = "I-004"
SAMPLE_QA_QUESTION = "Why is this likely a 3DS issue and not a general outage?"


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Phase 5 — running diagnosis...")
    if not GEMINI_API_KEY:
        print("  GEMINI_API_KEY not set — running in fallback (rule-based) mode for all calls.")
    else:
        print(f"  GEMINI_API_KEY present — attempting live Gemini calls (model={GEMINI_MODEL}).")

    diagnoses = []
    for incident_id in TARGET_INCIDENT_IDS:
        diagnosis = diagnose_incident(incident_id, use_llm=True)
        diagnoses.append(diagnosis)
        print(f"  {incident_id}: source={diagnosis['source']}, root_cause={diagnosis['root_cause']}")

    with open(DIAGNOSES_PATH, "w") as f:
        json.dump(diagnoses, f, indent=2, default=str)

    print()
    print("=" * 68)
    print("PHASE 5 SUMMARY")
    print("=" * 68)
    for d in diagnoses:
        warn_count = len(d.get("verifier_warnings", []))
        print(
            f"  {d['incident_id']:6s} source={d['source']:8s} "
            f"root_cause={d['root_cause']:28s} confidence={d['confidence']:6s} "
            f"warnings={warn_count}"
        )

    print()
    print(f"  Running sample Q&A for {SAMPLE_QA_INCIDENT_ID}: \"{SAMPLE_QA_QUESTION}\"")
    qa = answer_question(SAMPLE_QA_INCIDENT_ID, SAMPLE_QA_QUESTION, use_llm=True)
    with open(SAMPLE_QA_PATH, "w") as f:
        json.dump(qa, f, indent=2, default=str)
    print(f"  Q&A source={qa['source']}, verifier warnings={len(qa.get('verifier_warnings', []))}")
    print(f"  Diagnoses written to {DIAGNOSES_PATH}")
    print(f"  Sample Q&A written to {SAMPLE_QA_PATH}")
    print("=" * 68)


if __name__ == "__main__":
    main()
