# Statement 6: Consumer Grievance Intelligence System

## What is included
- `complaints`: 956,283 complaints, Apr 2025 to Mar 2026. Each has date and time, channel, location (circle, division, sub-division, section), rural/urban segment, consumer category, complaint type and sub-type, status, completion date and time, and the office that resolved it.
- `reference/response_time_rules`: the utility's standard resolution periods by complaint description.

## Split
Split by complaint date:
- train: Apr to Nov 2025
- val: Dec 2025 to Jan 2026
- test: Feb to Mar 2026. Only intake fields are given (id, date, time, channel, location, segment, category). Type, sub-type, status, completion date and time, and resolving office are withheld.

## Masking
The source complaint number was masked to only 2,000 distinct values, so it cannot identify a complaint. It is replaced by a surrogate `complaint_id` ordered by date and time.

## Known gaps
- **No complaint text** (Odia or English) was provided, and no voice transcripts. Classification has to rely on structured intake fields.
- There is no routing trail beyond the final resolving office, and no consumer feedback or escalation data.
- Complaint volume falls sharply from Nov 2025 onwards, from about 90–110k a month to about 42–49k. March 2026 has 73.5k.

## Data-use terms
This is masked utility data, shared only for the Odisha Energy Innovation Hackathon 2027. Use it only for the challenge. Never put it in a public repository or a public AI tool. Delete it when the organisers ask.

## Layout
- `train/`, `val/`: features and targets. Use `val/` for your own validation.
- `test/`: features only. The test targets are held by the organisers and used for Stage 2 scoring.
- `reference/`: static lookup tables, not split.
- `samples/`: 500-row CSV samples of each table, for a quick look.
- `DATA_DICTIONARY.md`: every column, with type, unit, description and masking notes.

To read a folder of monthly files: `pd.read_parquet("train/<table>/")` or `duckdb.sql("SELECT * FROM 'train/<table>/*.parquet'")`.

## Tables
| Split | Table | Files | Rows | Columns |
|---|---|---|---|---|
| reference | `response_time_rules` | 1 | 23 | 2 |
| test | `complaints` | 1 | 122,466 | 10 |
| train | `complaints` | 1 | 742,132 | 16 |
| val | `complaints` | 1 | 91,685 | 16 |
