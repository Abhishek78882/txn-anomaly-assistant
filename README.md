# Transaction Anomaly Detection & Diagnostic Assistant

A proof of concept for a card issuer's risk and operations team. It detects anomalies in transaction metrics with explainable statistics, then uses Gemini to explain what a detected incident means and answer follow-up questions, grounded strictly in the numbers the detector already computed.

This is a POC built for a take-home assignment, not a production system.

## Problem statement

Issuer risk and operations teams monitor approval rate, decline-rate mix, fraud rate, and transaction volume across many segments (country, MCC, channel, card-present vs card-not-present, 3DS vs non-3DS). Two things slow them down:

1. **Time-to-detection.** A processor outage, a card-testing attack, or a 3DS failure has to be noticed before anyone can act on it, and naive threshold alerts either miss real incidents or bury analysts in false alarms from normal seasonal swings.
2. **Time-to-diagnosis.** Once something is flagged, an analyst manually slices the data by segment and decline code to work out what actually happened, which is the same repetitive investigation every time.

This project targets both: a statistical detector that is explainable and low-noise, and a GenAI layer that writes the diagnosis narrative an analyst would otherwise write by hand and answers follow-up questions, using only numbers the detector already produced.

## What the app does

- Generates ~56 days of realistic synthetic hourly transaction data across 6 countries, 6 MCCs, 2 channels, and 3DS/non-3DS auth types, with 4 labelled anomalies injected on top (an outage, a card-testing attack, a 3DS/ACS failure, and a benign promotional spike used as a false-positive trap).
- Detects anomalies per segment using a same-hour-of-week baseline and a MAD-based robust z-score, with volume, magnitude, and persistence gates to suppress noise.
- Groups segment-level anomalies into a small number of analyst-facing incidents by likely cause.
- Builds a compact, numeric evidence pack per incident (no raw rows) covering before/during/after comparisons, decline-code mix, control-group comparisons, and top contributing segments.
- Sends only that evidence pack to Gemini for a structured diagnosis (root cause, confidence, evidence, recommended actions) and for grounded follow-up Q&A.
- Runs a numeric verifier that checks every figure the model states against the evidence pack and flags anything it cannot find.
- Falls back to a deterministic, rule-based diagnosis and answer whenever no API key is set or a live call fails, so the demo does not depend on the API being available.
- Presents all of this in a Streamlit app: an overview dashboard, incident detail, diagnosis, evidence tables, and a chatbot-style Q&A with persistent, per-incident chat history and a clear-chat option.

## Architecture overview

The pipeline is a strict one-way handoff: code detects and computes, the LLM only explains what code already found. The LLM never receives raw transactions and is never asked to find anomalies; its only input is the evidence pack. See [architecture.md](architecture.md) for the full flow diagram.

```
synthetic data -> detection -> incidents -> evidence packs -> Gemini diagnosis/Q&A -> Streamlit app
```

## How to run locally

Requires Python 3.9 or later (the codebase uses builtin generic type hints such as `list[dict]`, which need 3.9+).

1. Clone the repository and `cd` into it.
2. Create and activate a virtual environment, then install dependencies:
   ```
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
   (On macOS/Linux, activate with `source .venv/bin/activate` instead.) `requirements.txt` is intentionally lightweight and currently unpinned for POC simplicity; pin exact versions before relying on this for anything long-lived.
3. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (a free key from Google AI Studio works). This step is optional: without a key, the app runs entirely in rule-based fallback mode.
4. The `data/` folder already ships with pre-generated outputs, so you can run the app immediately:
   ```
   streamlit run app.py
   ```
5. To regenerate the data and outputs from scratch instead, see the next section.

## Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | No | (unset) | Enables live Gemini calls for diagnosis and Q&A. Without it, every call uses the deterministic fallback. |
| `GEMINI_MODEL` | No | `gemini-2.5-flash` | Overrides the Gemini model used for diagnosis and Q&A. |

Never commit `.env`. Only `.env.example` (with no real key) is meant to be tracked.

## How to regenerate data and outputs

Run in order from the project root:

```
python -m src.data_gen        # data/transactions.parquet, ground_truth.json, data_quality_summary.json
python -m src.detection        # data/anomalies.json, incidents.json, injected_vs_detected.json, detection_summary.json
python -m src.evidence         # data/evidence_packs.json
python -m src.llm_diagnosis    # data/diagnoses.json, sample_qa.json
```

`src.llm_diagnosis` uses live Gemini calls if `GEMINI_API_KEY` is set and falls back to rule-based output otherwise. Both modes are safe to run.

## Deployment

Recommended: Streamlit Community Cloud. Add `GEMINI_API_KEY` as a secret in the app settings. Do not commit `.env`.

The `data/*.json` outputs are committed to the repository, so a deployed instance (or a fresh clone) can run immediately without regenerating anything. Only `data/transactions.parquet` is excluded, and it's only needed if you want to rerun the detection pipeline yourself.

## Demo flow

A full 15-minute walkthrough with talk track and anticipated panel questions is in [demo_script.md](demo_script.md). In short:

1. Overview dashboard: incident counts, recall, and the promo false-positive check.
2. Open the outage incident: broad, simultaneous technical-decline spike.
3. Open the fraud incident: volume and fraud rising together on one MCC.
4. Open the 3DS incident: approval drop isolated to one country's 3DS traffic, controls unaffected.
5. Open the promo incident: volume up, rates healthy, correctly not alarmed.
6. Ask a live follow-up question in the chat and show the grounded answer plus its source; open the Verifier notes expander if it appears. The chat history is scoped per incident.

## Key design decisions

- **Detection and diagnosis are strictly separated.** The LLM never sees raw transactions and is never asked to detect anything; it only explains a structured record code already produced.
- **Detection is explainable, not black-box.** A same-hour-of-week baseline plus a MAD-based modified z-score is transparent enough for an analyst to trust and act on. Isolation Forest and similar methods were considered and deliberately not used for this POC, because they add opacity without a clear benefit at this scale.
- **False-positive control is explicit.** A minimum-volume floor, a magnitude threshold, and a persistence requirement (or an extreme single-hour z-score) all have to agree before a segment is flagged. A benign promotional spike is included specifically to prove the detector does not cry wolf on volume alone.
- **Evidence packs, not raw data, are the LLM's only input.** Every field the model can cite is something code already computed: observed vs expected values, decline-code shares, before/during/after windows, and control-group comparisons.
- **Gemini calls use low temperature and structured output** (`responseSchema`) for the diagnosis, and a simple retrieve-then-generate prompt for Q&A. Gemini function calling was considered for the Q&A layer and deliberately deferred to keep this POC's scope focused.
- **Every LLM call has a deterministic fallback.** If there is no API key or a call fails for any reason, the app still produces a diagnosis and an answer, built directly from the evidence pack's own fields.
- **A numeric verifier checks every claim.** After a diagnosis or an answer is generated, every number in it is checked against the evidence pack text and flagged if it cannot be found there.

## Limitations

- All data is synthetic. Base rates and anomaly parameters are stated assumptions, not real issuer figures.
- `fraud_rate_bps` is a count-based proxy in this POC, not the value-based, chargeback-confirmed measure production systems use.
- Detected incident windows can be narrower than the originally injected windows, because the persistence and magnitude gates trim weaker edge hours. The evidence pack flags this when it happens.
- About 134 of 425 segment-level anomalies fall into an unclassified "other minor signals" bucket, kept for transparency but not root-caused.
- Q&A uses a single evidence pack in context rather than Gemini function calling over multiple tools.
- The numeric verifier does pattern-based matching, not full semantic or tolerance-based reconciliation, and can occasionally miss or over-flag a figure.
- There is no database, authentication, or incident lifecycle tracking. Everything runs off flat JSON files regenerated by the CLI scripts above.

See [writeup.md](writeup.md) for the fuller discussion, including future work.

## File structure

```
txn-anomaly-assistant/
  app.py                     # Streamlit entry point
  src/
    config.py                # segments, base rates, thresholds, model name
    data_gen.py               # synthetic data generation + anomaly injection
    detection.py              # per-segment detection + incident grouping
    analytics_tools.py        # pure query functions over the transactions dataframe
    evidence.py                # evidence pack builder
    prompts.py                 # system prompt, task templates, response schema
    llm_diagnosis.py           # Gemini diagnosis + Q&A + fallback + numeric verifier
  data/
    transactions.parquet       # generated, not committed (regenerate with src.data_gen)
    ground_truth.json
    data_quality_summary.json
    anomalies.json
    incidents.json
    injected_vs_detected.json
    detection_summary.json
    evidence_packs.json
    diagnoses.json
    sample_qa.json
  PRD.md                      # build spec
  PROGRESS.md                 # phase checklist
  README.md
  writeup.md
  architecture.md
  demo_script.md
  requirements.txt
  .env.example
```
