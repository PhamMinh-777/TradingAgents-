# Phase 03 | Feature and extraction audit

15 December 2026 · Implementation and local pilot complete. Research acceptance pending.

## Scope and reproducibility

DEC-003 fixes five trading sessions. The candidate band includes both endpoints at ±0.015. Only completed outcomes inside train may inform verification. No validated Phase 02 panel, vintage-linked balance sheets or session calendar were available. No empirical class distribution, fitted production scaler or calibrated threshold is claimed. Test remained locked.

[Feature implementation](../src/features/pipeline.py) expects audited bars and exchange sessions, one selected vintage per issuer and session. Compute trailing close relative to 20-session mean, five-session change, trailing 20-return sample volatility and volume relative to its 20-session mean. Warm-up and missing windows remain missing. Labels are separate, use calendar offsets and exclude outcomes crossing split boundaries. For a historical decision use only a scaler fitted by that instant. The serializer uses complete training rows, population standard deviations and unit scale for constants. Do not reuse a full-train scaler for earlier decisions.

Balance ratios use loans / customer_deposits and equity / assets, on normalized codes, matching units, reporting scope, basis, version and source ID. Apply availability checks before selecting revisions. Missing or inconsistent pairs are omitted. The loan ratio is a proxy. Phase 02 must supply normalized items.

## Real-text pilot

Snapshot d3002ff47e1f4f28ad868e44b0182d6e. First three chronological candidate titles from the training inventory. Publication times remain provisional. No full articles, verified disclosures or validation-period evidence were available for this audit. The model saw title text only. Manual comparison below uses prompt v1 labels and is not an independent annotation study.

| HOSE ID | Candidate date | Title subject | Reviewed class | Model class |
|---|---|---|---|---|
| 1170111 | 2020-01-02 | MBB capital adequacy report | report | report |
| 1169889 | 2020-01-06 | VPB written shareholder consultation | governance | other |
| 1170675 | 2020-01-13 | MBB senior appointment at Mcredit | governance | governance |

All three responses parsed and passed strict Pydantic checks. Malformed JSON 0/3, schema errors 0/3, unsupported verbatim spans 0/3. Event type agreement 2/3 (66.7%). The erroneous VPB classification had confidence 1.0. All three labels were neutral with unknown impact and horizon. Exact quotation is a limited hallucination check. It cannot detect every unsupported interpretation. This sample supports no general accuracy claim.

## Compute and cost

Ollama 0.30.11, qwen2.5:3b Q4_K_M at temperature 0.0, seed 42. Digest and provider are recorded in DEC-004 and research.yaml. The [model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) does not establish an exact training cutoff. Treat historical memory as unresolved. Local prompt v1 forbids external recall. Temperature zero does not guarantee identical fresh inference across runtimes.

First pass estimated 2,056 input tokens using serialized bytes divided by three including the JSON schema, with a 960 output token cap. Ollama reported 658 input and 296 generated tokens. The estimate overstated input because constrained decoding and tokenization differ from the heuristic. Three misses, 72.62 seconds combined request latency, then three hits on replay. API cost 0 VND, no rented compute. Local electricity unmeasured. Paid execution disabled. The estimator accepts hypothetical input/output VND per million tokens. Any paid execution requires separate approval and the configured pause above 50,000 VND.

Run the dry estimate from the root. Append --execute for local extraction. Omit --candidates only for verified tables containing source_id, raw_sha256, published_at, title and body. Run news and disclosures separately.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.extract_phase03 data/interim/hose/d3002ff47e1f4f28ad868e44b0182d6e/candidates.parquet --as-of 2024-12-31T23:59:59+07:00 --candidates
~~~

[Candidate table](../outputs/tables/phase03/candidate_titles_cf8a1deffdc6b12a.parquet) and [status counts](../outputs/tables/phase03/candidate_titles_cf8a1deffdc6b12a.csv) stay local. Cache keys cover prompt, schema, model digest, runtime and options. Per-call records retain raw responses and usage. Replay rewrites the table with current cache flags. The JSONL metrics log was added after the first run. Initial timings and counts above come from the original call records.

55 offline tests passed, including 10 Phase 03 cases. No Phase 04 work started.
