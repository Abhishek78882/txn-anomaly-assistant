# Transaction Anomaly Detection & Diagnostic Assistant

## Business problem

Card issuers monitor approval rate, decline-rate mix, fraud rate, and transaction volume across many segments (country, MCC, channel, card-present vs card-not-present, 3DS vs non-3DS). Two things slow risk and operations teams down: incidents are noticed late, and once noticed, an analyst has to manually slice the data by segment and decline code to work out what happened. This project targets both. A statistical detector finds anomalies with low false positives, and a GenAI layer writes the diagnosis narrative and answers follow-up questions, grounded strictly in numbers the detector already computed. The detector never delegates detection to the LLM, and the LLM never sees raw transactions.

This is positioned as an issuer-side operational diagnostic copilot, not a per-transaction fraud-scoring engine and not merchant-side analytics. That is a narrower, more honest claim than "AI fraud detection," and it matches what was actually built.

## Synthetic issuer-side data

Real transaction data was not available, so the data is synthetic: 56 days of hourly aggregates (2026-05-01 to 2026-06-25) across 6 countries, 6 MCCs, 2 channels, and 3DS/non-3DS auth types, for 108 segments and about 145,000 rows. Each segment has its own base approval rate, fraud rate, ticket size, and volume, layered with weekly and intraday seasonality plus Poisson-like noise, so approval rate is only ever judged against its own segment's baseline rather than a single global number.

Four anomalies are injected on top, each with a hidden ground-truth record (segment, window, injected signature): an issuer/processor outage (technical decline codes 91/96 spike broadly, approval craters, volume flat), a card-testing attack on one MCC (volume and fraud rise together, risk codes 59/05/14 dominate, ticket size collapses), a 3DS/ACS failure in one country (approval drops only for that country's 3DS traffic), and a benign promotional volume spike used as a false-positive trap (volume up, approval and fraud rates stay healthy).

## Anomaly detection approach

Detection runs per segment because rates are only meaningful within a segment. For each segment and metric, the baseline is the median of the same hour-of-week over prior weeks, and the residual is scored with a modified z-score using the median absolute deviation (MAD) rather than mean/standard deviation, so a prior spike does not inflate the baseline and mask the next one. Same-hour-of-week baselining was chosen over STL decomposition for this POC: it is simpler, easier to defend to a non-technical reviewer, and with roughly 5 to 7 prior observations per hour-of-week slot in 56 days, stable enough without a full decomposition library.

Three gates control false positives, and all three have to agree before a segment is flagged: a minimum-volume floor (30 transactions), a magnitude threshold specific to each metric (for example, an 8 percentage-point drop in approval rate, not just a statistically significant one), and a persistence requirement of at least 2 consecutive flagged hours, with a bypass only for an extreme single-hour z-score. Metrics scored are approval rate, fraud rate (bps), technical/risk decline rate, and transaction volume, and volume spikes are treated as "investigate only," never alarmed on their own, since a spike can be a promo as easily as an attack.

Isolation Forest and other black-box methods were considered and deliberately not used. The assignment brief explicitly warns that black-box scores without context defeat the purpose, and a transparent, per-segment statistical method is something an analyst can audit and trust before acting on it.

## Incident grouping

The detector emits 425 segment-level anomaly records across 108 segments and 5 scored metrics, which is far too many for a demo or a dashboard to present one at a time. A second pass looks for concurrency and pattern across those records: many segments flagged in the same hour for technical decline codes points to an outage; volume, fraud, and risk codes rising together on one ecom non-3DS MCC points to a card-testing attack; a tight cluster of 3DS-only anomalies concentrated in one country points to a 3DS/ACS failure. This collapses 425 segment-level records into 5 analyst-facing incidents: one per known cause, plus one bucket for signals that do not match any known pattern, kept for transparency and marked low priority rather than silently dropped.

## Evidence pack layer

For each incident, code assembles a compact, structured evidence pack: the incident's observed-vs-expected numbers, a before/during/after comparison of the same duration, the decline-code mix grouped into technical/risk/account-state families, a control-group comparison specific to the incident type (for example, the affected country's 3DS traffic against its own non-3DS and POS traffic in the same window), and the top 10 contributing segment-level anomalies by z-score. This pack, not raw rows, is the only thing that ever reaches the LLM. Where the evidence itself is imperfect, the pack says so directly: if a comparison window overlaps the originally injected incident window, or if a before/after period had to be clipped to the available data range, that is stated explicitly as a data limitation inside the pack.

## Gemini diagnostic assistant

Each evidence pack is sent to Gemini with a system prompt that fixes its role (a payments risk-operations diagnostic assistant), restricts its root-cause taxonomy to five allowed values, and requires it to separate factual claims from assumptions. The diagnosis call uses `responseSchema` and low temperature (0.1) to force a structured JSON output: root cause, confidence, executive summary, key evidence, recommended actions, assumptions, and limitations. Follow-up Q&A uses a simpler retrieve-then-generate prompt over the same single evidence pack; Gemini function calling over multiple analytics tools was considered for richer Q&A and deliberately deferred to keep this POC's scope focused on the harder problem, which is grounding the diagnosis.

## Hallucination controls

Six controls work together. The LLM never sees raw data, only the evidence pack. Every claim it makes is expected to trace to a specific number in that pack. Root-cause hypotheses are restricted to a fixed taxonomy enforced by the response schema. A deterministic numeric verifier extracts every number-like token from the model's output after generation and checks whether it (or its percentage/fraction equivalent) appears in the evidence pack text, flagging anything it cannot find. Output uses low temperature and structured JSON rather than free text. And if the evidence does not support a conclusion, the prompt instructs the model to say so rather than guess.

The verifier is intentionally simple: substring and pattern matching, not a full tolerance-based numeric reconciler. Testing it against deliberately fabricated numbers confirmed it catches invented figures, and testing it against real Gemini output on all four diagnosed incidents produced zero or one warning per incident, mostly from legitimate rounding differences (for example, a value that serializes as exactly `0.3` in JSON not literally matching a `30.00%` restatement). That is a known, stated limitation, not a hidden one.

## Results

The detector recovered all three non-promo injected anomalies (100% recall: 3 of 3). This recall is measured against the known synthetic anomalies injected for the POC, not against real production labels or held-out data. Each was correctly matched to its incident with the right signature: the outage flagged 108 of 108 segments simultaneously with technical codes 91/96 at about 85% of declines; the card-testing incident showed volume up roughly 300%, average ticket size down from $25.73 to $3.80, and risk codes at about 70% of declines; the 3DS incident showed approval rate at 0.386 for the affected country's 3DS traffic against 0.837 for its own non-3DS traffic and 0.920 for its own POS traffic in the same window. The benign promotional spike was correctly not raised as an alarm; it was grouped at the lowest severity tier with an explicit note that only volume moved while approval and fraud stayed healthy. With a live Gemini key, all four incidents were diagnosed with the correct root cause at high stated confidence and zero or one numeric verifier warning each.

## Limitations and future work

The data is synthetic and the base rates are stated assumptions, not real issuer figures. `fraud_rate_bps` here is a count-based proxy; production systems would use a value-based, chargeback-confirmed measure that arrives with a lag. Detected windows can be narrower than injected ones because the persistence gate trims weaker edge hours, which the evidence pack flags when it happens. About 134 of 425 segment-level signals land in an unclassified bucket kept for transparency rather than explained. The numeric verifier is a first-pass guardrail, not a certified financial control.

With more time, the next steps would be: STL-based seasonality decomposition as an alternative to same-hour-of-week baselining; empirical-Bayes shrinkage for thin segments so they are not systematically noisier than large ones; a RAGAS- or Vertex-groundedness-style check for non-numeric claims, since the current verifier only checks numbers; Gemini function calling over multiple analytics tools for richer, multi-step Q&A; and a feedback loop where an analyst confirming or rejecting a diagnosis feeds back into the detection thresholds. None of this changes the core architecture: code detects, the LLM only explains, and every number is traceable.
