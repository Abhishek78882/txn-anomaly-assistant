# Transaction Anomaly Detection & Diagnostic Assistant

## Business problem

Card issuers monitor approval rate, decline mix, fraud rate, and volume across many segments (country, MCC, channel, card-present vs. not, 3DS vs. non-3DS). Incidents are noticed late, and once flagged, an analyst has to manually slice the data to work out what happened. This project pairs a low-noise statistical detector with a GenAI layer that writes the diagnosis and answers follow-ups, grounded strictly in numbers the detector already computed.

## Data

The data is synthetic hourly aggregates: 56 days across 6 countries, 6 MCCs, 2 channels, and 3DS/non-3DS auth types, about 145,000 rows across 108 segments, each with its own seasonal baseline and noise. Four anomalies are injected: an issuer/processor outage, a card-testing fraud attack, a 3DS/ACS failure, and a benign promo spike used as a false-positive trap. A fifth "other minor signals" bucket holds noise that doesn't match any known pattern.

## Detection approach

Detection runs per segment, scoring each metric against a same-hour-of-week historical baseline with a MAD-based modified z-score, and only flags a segment when a volume floor, a magnitude threshold, and a persistence requirement all agree, so a single noisy hour never raises an alarm on its own. A second pass groups the resulting 425 segment-level anomalies into 5 analyst-facing incidents by candidate cause: breadth across segments for an outage, volume and fraud rising together on one MCC for card testing, and a tight multi-MCC 3DS cluster in one country for an ACS failure. Isolation Forest and other black-box methods were considered and deliberately not used, since an analyst has to be able to audit and trust an alert before acting on it; see [architecture.md](architecture.md) for the full pipeline diagram.

## GenAI approach

For each incident, code assembles a compact evidence pack (observed vs. expected values, a before/during/after comparison, decline-code mix, a control-group comparison, top contributing segments). This pack, never raw rows, is the only thing that reaches Gemini. The diagnosis prompt fixes Gemini's role, restricts root cause to five allowed values, and forces structured JSON output (`responseSchema`, temperature 0.1) with an executive summary, key evidence, recommended actions, assumptions, and limitations as separate fields, so facts and inferences don't blur together. Follow-up Q&A ("Ask Jerry") uses a simpler retrieve-then-generate prompt scoped to one incident's evidence pack at a time; Gemini function calling over multiple analytics tools was considered and deferred to keep scope on the harder problem, which is grounding the diagnosis.

## Hallucination controls

The LLM never sees raw transactions and is never asked to detect anything, only to explain a record code already produced. Every claim is expected to trace to a number in the evidence pack, root causes are constrained to a fixed taxonomy, and if the evidence doesn't support a conclusion the prompt tells the model to say so rather than guess. A deterministic numeric verifier ("Grounding check" in the UI) checks every number the model states against the evidence pack after generation and flags anything unsupported, and every LLM call has a rule-based fallback if there's no API key or a live call fails, so the demo never depends on the API being available.

## What I caught and fixed during validation

Testing surfaced a subtler gap: the same metric can have two valid percentages from two different comparison bases (observed vs. historical baseline, and before-window vs. during-window totals), and citing both without a label read as an internal contradiction even though neither number was fabricated. I fixed this at the source: the evidence note text now states its comparison basis explicitly, the prompt tells Gemini to label which basis it's citing when a metric has both, and the verifier gained a dedicated check for an unlabeled dual-basis citation. This strengthens grounding rather than weakening it; it's the verifier working as intended, catching a subtlety that plain "is this number present" matching had missed.

## Results

The detector recovered all three non-promo injected anomalies (3 of 3, measured against known synthetic ground truth, not production labels): the outage flagged 108 of 108 segments with technical codes 91/96 at about 85% of declines, the card-testing incident showed volume up roughly 300-485% (depending on comparison basis) with ticket size down from $25.73 to $3.80, and the 3DS incident showed approval at 0.386 for the affected country's 3DS traffic against 0.837 and 0.920 for its own non-3DS and POS traffic. The benign promo spike was correctly not raised as an alarm. With a live Gemini key, all four incidents were diagnosed with the correct root cause at high stated confidence.

## Limitations and future work

- All data is synthetic; base rates and injected anomalies are POC assumptions, not real production labels.
- `fraud_rate_bps` is a count-based proxy, not the value-based, chargeback-confirmed measure production systems use.
- Upload mode expects the known hourly-aggregate schema, not arbitrary raw bank files.
- Detection is batch-oriented, and the numeric verifier does pattern matching, not full semantic reconciliation.
- There is no database, authentication, or case-management integration; everything runs off flat JSON files.

With more time, the next steps would be STL-based seasonality decomposition, empirical-Bayes shrinkage for thin segments, a groundedness check for non-numeric claims, Gemini function calling for richer multi-step Q&A, and a feedback loop from analyst-confirmed diagnoses back into detection thresholds. None of this changes the core architecture: code detects, the LLM only explains, and every number is traceable to its basis.
