# Architecture

Two layers, one rule that is never broken: **code detects and computes, the LLM only explains**. The LLM never receives raw transactions and is never asked to find anomalies. Its only input, for both the diagnosis and the follow-up Q&A, is the structured evidence pack that code has already assembled.

## Flow

```mermaid
flowchart TD
    A0["Built-in dataset<br/>data/transactions.parquet<br/>pre-generated"]
    A1["Uploaded CSV<br/>known hourly-aggregate schema only<br/>validated in app.py"]
    A["Transactions dataframe<br/>~145k rows, 108 segments, 4 injected anomalies"]
    B["Detection<br/>src/detection.py<br/>same-hour-of-week baseline + MAD z-score<br/>volume floor + magnitude + persistence gates"]
    C["Segment anomalies<br/>425 records"]
    D["Incidents<br/>grouped by candidate cause, 5 records"]
    E["Evidence packs<br/>src/evidence.py<br/>before/during/after, decline-code mix,<br/>control comparisons, top segments"]
    F["Gemini diagnosis<br/>src/prompts.py, src/llm_diagnosis.py<br/>responseSchema, temperature 0.1"]
    G["Ask Jerry (Gemini Q&A)<br/>retrieve-then-generate over one evidence pack"]
    H["Numeric verifier / Grounding check<br/>checks every figure against the evidence pack"]
    I["Deterministic fallback<br/>built directly from the evidence pack's own fields"]
    J["Streamlit app<br/>app.py<br/>landing, upload, overview, diagnosis, evidence, Ask Jerry"]

    A0 --> A
    A1 --> A
    A --> B --> C --> D --> E
    E --> F
    E --> G
    F --> H
    G --> H
    F -. no API key or call fails .-> I
    G -. no API key or call fails .-> I
    H --> J
    I --> J
    D --> J
    E --> J

    classDef codeBox fill:#dbe9ff,stroke:#3b5fa4,color:#111111
    classDef llmBox fill:#ffe6cc,stroke:#c07a1e,color:#111111
    classDef fallbackBox fill:#eeeeee,stroke:#777777,color:#111111

    class A0,A1,A,B,C,D,E codeBox
    class F,G,H llmBox
    class I fallbackBox
```

Blue boxes are code: deterministic, auditable, and the only place detection happens. Orange boxes are Gemini: it only explains a record code already produced, and only after code decides which record to send it. The grey box is the fallback path, used automatically whenever no API key is set or a live call fails, so the app never depends on the API being available. The two inputs at the top are two doors into the same pipeline: the built-in dataset already has its outputs pre-computed and committed, while an uploaded CSV is validated against the same schema and then run through the identical detection/incident/evidence code live, in-memory, writing to a separate directory rather than the committed files.

## Layer by layer

**Data generation (`src/data_gen.py`).** Produces synthetic hourly transaction aggregates per segment (country x MCC x channel x auth type), with per-segment base rates, weekly and intraday seasonality, and noise. Injects 4 labelled anomalies with a hidden ground-truth record each, so detection can be checked against a known answer.

**Detection (`src/detection.py`).** For each segment and metric, scores the current value against a same-hour-of-week historical baseline using a MAD-based modified z-score. A minimum-volume floor, a metric-specific magnitude threshold, and a persistence requirement all have to agree before a segment-hour is flagged. Flagged points are grouped into windows, then a second pass looks for concurrency and pattern across segments (many segments moving together on technical codes, or a cluster of 3DS-only anomalies in one country) to assign a candidate cause and collapse hundreds of segment-level records into a handful of analyst-facing incidents. This is the only place anomalies are detected. It produces `anomalies.json` (segment-level, for drill-down and proof) and `incidents.json` (analyst-facing).

**Evidence (`src/evidence.py`).** For each incident, computes a compact, numeric evidence pack: observed vs expected for the incident's own metrics, a before/during/after comparison of matching duration, the decline-code mix grouped into technical/risk/account-state families, a control-group comparison tailored to the incident type, and the top 10 contributing segment anomalies by z-score. Also computes honest caveats directly from the data, such as when a before/after comparison window overlaps the originally injected incident window. This pack is the only thing that ever reaches the LLM.

**GenAI diagnosis and Ask Jerry (`src/prompts.py`, `src/llm_diagnosis.py`).** Sends one evidence pack to Gemini with a system prompt that fixes the model's role, restricts its root-cause taxonomy to five allowed values, and requires it to separate facts from assumptions. The diagnosis call uses `responseSchema` and a low temperature to force structured JSON output. The UI presents this layer to analysts as "Jerry," the incident copilot; Ask Jerry uses a simpler retrieve-then-generate prompt over the same evidence pack and answers only from the selected incident's pack. After generation, a numeric verifier extracts every number-like token from the output and checks it against the evidence pack text, flagging anything it cannot find; the app surfaces this as a "Grounding check" expander. If there is no API key, or a live call raises any exception, every function falls back to a deterministic, rule-based diagnosis or answer built directly from the evidence pack's own fields, so a demo never breaks on a network or API issue.

**Streamlit app (`app.py`).** A landing screen offers two entry points into the same dashboard: loading the built-in dataset's pre-computed JSON outputs, or uploading a CSV in the known schema, which the app validates and then runs live through `detection.run_detection_pipeline` and `evidence.build_all_evidence_packs` (the same functions the CLI scripts use), writing outputs to a separate directory rather than the committed files. Either path lands on the same dashboard: an overview, an incident selector, incident detail, the diagnosis panel (with an on-demand "Generate diagnosis now" for incidents that have no pre-computed diagnosis, such as anything from an upload), evidence tables, and the Ask Jerry tab, which calls `answer_question` live. `app.py` has no detection or evidence math of its own; for uploads it orchestrates the same detection/evidence modules the offline scripts call, it does not reimplement them.
