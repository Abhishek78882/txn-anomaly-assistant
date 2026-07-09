# Transaction Anomaly Detection & Diagnostic Assistant

## Business problem

Card issuers monitor approval rate, decline-rate mix, fraud rate, and transaction volume across many segments (country, MCC, channel, card-present vs card-not-present, 3DS vs non-3DS). Two things slow risk and operations teams down: incidents are noticed late, and once noticed, an analyst has to manually slice the data by segment and decline code to work out what happened. This project targets both. A statistical detector finds anomalies with low false positives, and a GenAI layer writes the diagnosis narrative and answers follow-up questions, grounded strictly in numbers the detector already computed. The detector never delegates detection to the LLM, and the LLM never sees raw transactions.

This is positioned as an issuer-side operational diagnostic copilot, not a per-transaction fraud-scoring engine and not merchant-side analytics. That is a narrower, more honest claim than "AI fraud detection," and it matches what was actually built.

## Data

Real transaction data was not available, so the data is synthetic hourly aggregates: 56 days (2026-05-01 to 2026-06-25) across 6 countries, 6 MCCs, 2 channels, and 3DS/non-3DS auth types, for 108 segments and about 145,000 rows. Each row carries `mcc`, `country`, `channel`, `card_present_flag`, `auth_type`, `txn_count`, `approved_count`, `declined_count`, a decline reason distribution, `fraud_count`, `txn_amount`, and derived rates (approval, decline, fraud bps). Each segment has its own base approval rate, fraud rate, ticket size, and volume, layered with weekly and intraday seasonality plus Poisson-like noise, so approval rate is only ever judged against its own segment's baseline rather than a single global number.

Four anomalies are injected on top, each with a hidden ground-truth record (segment, window, injected signature):

- **Issuer/processor outage** — technical decline codes 91/96 spike broadly, approval craters, volume flat.
- **Card-testing fraud attack** — volume and fraud rise together on one MCC, risk codes 59/05/14 dominate, ticket size collapses.
- **3DS/ACS failure** — approval drops only for one country's 3DS traffic, non-3DS and POS in the same country stay stable.
- **Benign promo spike / false-positive trap** — volume up, approval and fraud rates stay healthy; the detector must not alarm.

A fifth category, **minor/unclassified needs-review signals**, isn't injected — it's whatever segment-level noise doesn't cluster into a known pattern. It's kept visible in an `other_minor_signals` bucket rather than silently dropped or forced into the wrong category.

## Detection approach

Detection runs per segment because rates are only meaningful within a segment. For each segment and metric, the baseline is the median of the same hour-of-week over prior weeks, and the residual is scored with a modified z-score using the median absolute deviation (MAD) rather than mean/standard deviation, so a prior spike does not inflate the baseline and mask the next one. Same-hour-of-week baselining was chosen over STL decomposition for this POC: simpler, easier to defend to a non-technical reviewer, and stable enough without a full decomposition library given roughly 5-7 prior observations per hour-of-week slot in 56 days.

Three gates control false positives, and all three have to agree before a segment is flagged: a minimum-volume floor (30 transactions), a magnitude threshold specific to each metric, and a persistence requirement of at least 2 consecutive flagged hours (bypassed only for an extreme single-hour z-score). Volume spikes are treated as "investigate only," never alarmed on their own, since a spike can be a promo as easily as an attack.

Isolation Forest and other black-box methods were considered and deliberately not used. The assignment brief explicitly warns that black-box scores without context defeat the purpose, and a transparent, per-segment statistical method is something an analyst can audit and trust before acting on it.

**Incident grouping.** The detector emits 425 segment-level anomaly records across 108 segments and 5 scored metrics — too many for a dashboard to present one at a time. A second pass looks for concurrency and pattern across those records (candidate-cause rules): many segments flagged in the same hour for technical decline codes points to an outage; volume, fraud, and risk codes rising together on one ecom non-3DS MCC points to card testing; a tight cluster of 3DS-only anomalies concentrated in one country points to a 3DS/ACS failure. This collapses 425 segment-level records into 5 analyst-facing incidents: one per known cause, plus one low-priority bucket for unclassified signals.

## Evidence pack layer

For each incident, code assembles a compact, structured evidence pack: observed-vs-expected numbers, a before/during/after comparison of the same duration, the decline-code mix grouped into technical/risk/account-state families, a control-group comparison specific to the incident type (e.g. the affected country's 3DS traffic against its own non-3DS and POS traffic in the same window), and the top 10 contributing segment-level anomalies by z-score. This pack, not raw rows, is the only thing that ever reaches the LLM. Where the evidence itself is imperfect, the pack says so directly — e.g. if a comparison window overlaps the originally injected incident window, or a before/after period had to be clipped to the available data range.

## GenAI approach

Jerry (the analyst-facing persona for the Gemini layer) receives the evidence pack only — never raw transactions, and it is never asked to detect anything. Each evidence pack is sent to Gemini with a system prompt that fixes its role (a payments risk-operations diagnostic assistant), restricts its root-cause taxonomy to five allowed values, and requires it to separate factual claims from assumptions. The diagnosis call uses `responseSchema` and low temperature (0.1) to force structured JSON output: root cause, confidence, executive summary, key evidence, recommended actions, assumptions, and limitations.

Follow-up Q&A ("Ask Jerry") uses a simpler retrieve-then-generate prompt over the same single evidence pack, scoped to whichever incident is currently selected — switching incidents doesn't leak context, and each incident keeps its own chat history. Gemini function calling over multiple analytics tools was considered for richer Q&A and deliberately deferred to keep this POC's scope focused on the harder problem: grounding the diagnosis.

## App UX

The Streamlit app has two entry points into the same dashboard. **Built-in demo** loads the prepared outputs described above directly, for a fast walkthrough with full four-scenario coverage. **Upload demo dataset** is a controlled live-pipeline path: it accepts a CSV in the project's own hourly-aggregate schema, not an arbitrary transaction export, validates that schema, and if it passes, runs the exact detection, incident-grouping, and evidence-pack code described above against the uploaded data, writing outputs to a separate, gitignored directory so the committed default dataset is never overwritten.

For the live-upload path, the app uses a prepared quick CSV (`data/demo_upload_transactions_quick.csv`, ~36,288 rows, ~5.32 MB) rather than the full ~145,000-row dataset: 27 segments instead of 108, but the full 56-day hourly history for each kept segment, chosen specifically to preserve all four injected scenarios. This finishes in well under a minute instead of the several minutes the full dataset takes, while still proving the pipeline runs live end to end rather than just displaying precomputed JSON. Because an uploaded incident has no pre-computed diagnosis, the Diagnosis tab can generate one on demand, calling the same diagnosis function live against that incident's own evidence pack. Raw transaction rows are never sent to Gemini in either path; only the evidence pack is.

## Hallucination controls

Several controls work together. The LLM never sees raw data, only the evidence pack. Every claim it makes is expected to trace to a specific number in that pack. Root-cause hypotheses are restricted to a fixed taxonomy enforced by the response schema. The diagnosis call uses low temperature and structured JSON output rather than free text. If the evidence does not support a conclusion, the prompt instructs the model to say so rather than guess. Every LLM call has a deterministic, rule-based fallback if there's no API key or a call fails, so the demo never depends on the API being available.

A deterministic numeric verifier ("Grounding check" in the UI) extracts every number-like token from the model's output after generation and checks whether it (or its percentage/fraction equivalent) appears in the evidence pack text, flagging anything it cannot find — plus a dual-basis percentage check described below. The verifier is intentionally simple: substring and pattern matching, not a full tolerance-based numeric reconciler. Testing it against deliberately fabricated numbers confirmed it catches invented figures.

## What I caught and fixed during validation

During testing, I found that the same metric could show two valid percentages from two different comparison bases: historical baseline vs. observed (`primary_metric_summary.percent_delta`), and before-window vs. during-window totals (`evidence_notes`). Both were computed by code — neither was fabricated — but without a label saying which basis is which, a diagnosis citing both (one in the Executive Summary, the other in Key Evidence) read as an internal contradiction rather than two legitimately different measurements.

I fixed this at three points rather than papering over it in the UI: `evidence.py`'s note text now states its comparison basis explicitly; the diagnosis prompt now tells Gemini to label which basis it's citing whenever a metric has both; and the numeric verifier gained a dedicated check that flags when a diagnosis cites both bases for the same metric without distinguishing them, surfaced clearly in the Grounding check rather than sitting silently collapsed. This strengthens grounding rather than weakening it — it's the verifier working as intended, catching a subtlety that pure "is this number present" matching had missed.

## Results

The detector recovered all three non-promo injected anomalies (100% recall: 3 of 3), measured against the known synthetic anomalies injected for the POC, not real production labels. The outage flagged 108 of 108 segments simultaneously with technical codes 91/96 at about 85% of declines; the card-testing incident showed volume up roughly 300-485% (depending on comparison basis) with ticket size down from $25.73 to $3.80 and risk codes at about 70% of declines; the 3DS incident showed approval rate at 0.386 for the affected country's 3DS traffic against 0.837/0.920 for its own non-3DS/POS traffic in the same window. The benign promotional spike was correctly not raised as an alarm, grouped at the lowest severity tier with an explicit note that only volume moved. With a live Gemini key, all four incidents were diagnosed with the correct root cause at high stated confidence.

## Limitations

- All data is synthetic; base rates and injected anomaly parameters are POC assumptions, not real production labels.
- `fraud_rate_bps` is a count-based proxy, not the value-based, chargeback-confirmed measure production systems use.
- Upload mode expects the known hourly-aggregate schema; it does not ingest arbitrary raw bank files.
- Detection is batch-oriented, not streaming or real-time.
- Runtime on the full ~145,000-row dataset is several minutes (the detection scoring loop isn't optimized for interactive latency), which is why the quick CSV exists for a fast live-upload proof; a larger custom upload will take proportionally longer.
- The numeric verifier does pattern-based matching, not full semantic or tolerance-based reconciliation, and can occasionally miss or over-flag a figure.
- Some segment-level signals land in an unclassified bucket kept for transparency rather than root-caused.
- There is no database, authentication, incident lifecycle tracking, or case-management integration — everything runs off flat JSON files.

Production deployment would need real issuer history and labelled incidents (not injected ground truth), threshold tuning and backtesting against that history, ongoing monitoring of detector precision/recall, access controls and audit logging around who can view/action an incident, and integration with an actual case-management system rather than a standalone dashboard.

## Future work

STL-based seasonality decomposition as an alternative to same-hour-of-week baselining; empirical-Bayes shrinkage for thin segments; a groundedness check for non-numeric claims, since the current verifier only checks numbers; Gemini function calling over multiple analytics tools for richer, multi-step Q&A; and a feedback loop where an analyst confirming or rejecting a diagnosis feeds back into the detection thresholds. None of this changes the core architecture: code detects, the LLM only explains, and every number is traceable to its comparison basis.
