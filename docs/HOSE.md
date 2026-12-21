# HOSE disclosure inventory

From the repository root in PowerShell run

    .\.venv\Scripts\python.exe -m scripts.collect_hose --as-of 2024-12-31T23:59:59+07:00

Each run writes public API pages under data/raw/hose/<run>/ and a manifest, candidate and rejected Parquets and coverage.csv under data/interim/hose/<run>/. The source column matches the SHA-256 of a raw JSON page. Lookup IDs are resolved by exact code. No API key is needed. Review any partial run before retrying. Retrying creates a separate snapshot.

The API filters and postedDate may disagree. Raw pages can contain out-of-range records. Only candidates pass the timestamp filter. posted_at_candidate assumes Unix seconds converted to Vietnam time. Check against original release evidence before assigning published_at or available_date. Category 203 identifies financial report notices, including links, individual and consolidated versions. Counts refer to notices by posting year, not fiscal quarters. Verify exchange membership on each date and review revisions and content duplicates separately.

The current universe is provisional under DEC-001. Keep the test split locked. Do not feed these tables into experiments.
