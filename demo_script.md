# Demo Script (15 minutes)

Run `streamlit run app.py` before starting. Have the Gemini API key set so the live diagnosis and Q&A run for real; the fallback path is worth mentioning but does not need to be the main demo.

## 0:00-1:00 Framing

Say: "This is a diagnostic assistant for an issuer's risk and operations team, not a fraud-scoring engine and not merchant analytics. It has two layers. A statistical detector finds anomalies in transaction metrics. A GenAI layer explains what was found and answers follow-up questions, grounded strictly in numbers the detector already computed. The detector never delegates detection to the LLM, and the LLM never sees a raw transaction."

## 1:00-3:00 Overview dashboard

Open the app. Point at the KPI row.

Say: "Five incidents came out of 425 segment-level anomaly records across 108 segments, that's the noise-reduction the incident grouping does. Non-promo recall is 3 out of 3: the outage, the fraud attack, and the 3DS failure were all injected with hidden ground truth and all three were caught. The fifth KPI is the promo false-positive check, which I'll come back to, because a detector that never misses anything but also never suppresses a false alarm isn't actually useful."

## 3:00-5:30 Outage incident

Select the outage incident.

Say: "This is the broadest one: 108 of 108 segments flagged in the same hours. Approval rate dropped to about 39% from an expected 86%, and technical decline codes 91 and 96 made up roughly 85% of declines during the window. That combination, breadth across every country, MCC, and channel plus a technical-code signature, not a risk-code one, is what makes this an infrastructure outage rather than fraud."

Open the diagnosis panel. Say: "The model's diagnosis agrees: issuer/processor outage, high confidence, and it cites those same two numbers, not new ones. The numeric verifier ran on this and found no unsupported figures."

Show the evidence section briefly: decline-code table, control comparison confirming breadth.

## 5:30-8:00 Fraud incident

Select the card-testing incident.

Say: "Different signature. Volume on MCC 5967 non-3DS ecom went up roughly 300%, average ticket size collapsed from about $25.73 to $3.80, and risk codes 59 and 05 made up about 70% of declines. Volume and fraud rising together on one narrow MCC, with risk codes instead of technical ones, is a card-testing pattern, someone validating stolen card numbers with small transactions."

Show the control comparison table: this MCC against every other MCC on the same channel and auth type, which stayed near baseline. Say: "That's the isolation check. It's not a platform-wide issue, it's concentrated on this one MCC."

## 8:00-10:30 3DS incident

Select the 3DS incident.

Say: "This one only makes sense with a control group. Approval rate for Singapore's ecom 3DS traffic dropped to about 0.386. On its own that could be anything. But Singapore's own ecom non-3DS traffic stayed at about 0.837, and its own POS traffic stayed at about 0.920, in the same window. Only the 3DS cohort moved. That points to the 3DS authentication service, not the issuer core and not the country broadly."

Say: "Worth noting: the evidence pack itself flags that the before/after comparison window here overlaps the originally injected incident window, because the detector's window was slightly narrower than what was actually injected. That's the kind of caveat the system surfaces on its own rather than hiding."

## 10:30-12:00 Promo false-positive trap

Select the promo incident.

Say: "This is the false-positive trap. Volume on MCC 5411 grocery in the UAE went up roughly 150%, but approval rate stayed at about 0.90 and fraud rate stayed at 0. The detector correctly did not raise this as an incident. It's sitting at the lowest severity tier with a note that only volume moved. A detector that alarms on every volume spike would bury this team in noise; this is the proof it doesn't."

## 12:00-14:00 Live Q&A

Go back to the 3DS or fraud incident. Say: "This is a chatbot-style follow-up, not a one-off form. Each incident keeps its own chat history, so switching incidents doesn't mix up questions, and there's a Clear chat button if I want to start over." Type a question in the chat input, for example: "Why is this likely a 3DS issue and not a general outage?"

Say while it runs: "This isn't a new model call from scratch, it's the same evidence pack, the same grounding rules. The model can only answer from what's already in front of it."

Read the answer. Point at the source caption (Gemini or fallback). Open the Verifier notes expander if it appears. Say: "If the API key weren't set, or the call failed, this would say 'fallback' instead, and you'd get a templated answer built directly from the evidence pack's own fields. It wouldn't just error out."

## 14:00-15:00 Limitations and close

Say: "A few things I want to be upfront about. The data is synthetic, and the base rates are stated assumptions, not real issuer figures. Fraud rate here is a count-based proxy; production would use a value-based, chargeback-confirmed measure. About 134 of the 425 segment-level signals don't match a known pattern and sit in an unclassified bucket, kept visible rather than dropped. The numeric verifier does pattern matching, not full semantic reconciliation. This is a proof of concept, and I'd want a feedback loop and more seasonality handling before I'd call it anything more than that."

Close: "Happy to take questions."

---

## Anticipated panel questions

**Why this detection method and not deep learning or Isolation Forest?**
Explainability was a stated requirement, and analysts have to trust and act on an alert. A same-hour-of-week baseline with a MAD-based z-score is transparent enough to audit by hand. Isolation Forest was considered and deliberately not used here; it adds opacity and needs more data than a segment-level POC has, without a clear benefit at this scale.

**How do you handle seasonality and noise?**
Per-segment baselines (rates are only meaningful within a segment), a same-hour-of-week comparison to strip weekly and intraday patterns, and a MAD-based z-score that isn't thrown off by a prior spike the way a mean/standard-deviation score would be.

**How do you keep false positives low?**
Three gates have to agree: a minimum-volume floor, a metric-specific magnitude threshold, and a persistence requirement of at least two consecutive hours (or an extreme single-hour z-score). Volume spikes alone are never alarmed, only flagged for investigation. The promo incident in the demo is the proof this actually suppresses a false alarm rather than just claiming to.

**Isn't 100% recall expected because the anomalies were injected by you?**
Yes, this is a labelled synthetic POC, so the goal is not to claim real-world benchmark performance. The goal is to prove the end-to-end architecture: known incidents are injected, the detector catches them using explainable rules, the promo false-positive trap is suppressed, and the LLM explains only grounded evidence. Real deployment would require historical issuer data, labelled incidents, backtesting, and threshold tuning.

**How do you stop the LLM from hallucinating?**
Six things together: it only ever sees the evidence pack, never raw data; every claim is expected to cite a number from that pack; root causes are restricted to a fixed taxonomy; a numeric verifier checks every number in the output against the evidence pack after generation; the diagnosis call uses low temperature and structured JSON output; and the prompt tells the model to say the evidence is insufficient rather than guess.

**Why Gemini specifically?**
A free tier through AI Studio, a fast model, and native support for structured JSON output (`responseSchema`), which is what makes the diagnosis reliably parseable. The design isn't tied to Gemini; swapping providers would mostly be a config change.

**How would this scale to millions of transactions?**
Detection already runs on pre-aggregated hourly metrics, which is how issuers monitor in practice, not on raw transaction streams. Evidence packs are only built for the small number of flagged incidents, so LLM cost stays bounded regardless of transaction volume.

**What if an incident doesn't clearly match one root cause?**
The taxonomy includes "unknown," and the prompt asks for a confidence level and for assumptions to be stated separately from facts, rather than a single confident guess. Segment-level signals that don't cluster into a known pattern are kept in an unclassified bucket instead of being forced into the wrong category.

**How well do you understand the code, since it was built with AI assistance?**
The build was scoped phase by phase with a locked PRD, and each phase (detection, evidence, diagnosis, UI) was reviewed and tested against real outputs, including checking recall against hidden ground truth and sanity-testing the numeric verifier against deliberately fabricated numbers, before moving to the next phase. Every design decision in this write-up, including the ones that were rejected (Isolation Forest, function calling for Q&A), can be explained and defended on its own terms.
