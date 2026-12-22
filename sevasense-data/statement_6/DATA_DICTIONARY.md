# Data dictionary: Statement 6

Types are Parquet/DuckDB types. Times are local Indian Standard Time with no time-zone marker. `TARGET` marks columns that are withheld in `test/` (kept by the organisers for scoring).


## `complaints`

| Column | Type | Unit | Null % | In test? | Description | Masking |
|---|---|---|---|---|---|---|
| `complaint_id` | VARCHAR |  | 0.0 | yes | Surrogate complaint id (C0000001…), ordered by date/time. Replaces the source complaint number, which was masked to only 2,000 distinct values. | Surrogate. |
| `complaint_date` | TIMESTAMP | date | 0.0 | yes | Date complaint registered. |  |
| `complaint_time` | VARCHAR | HH:MM:SS | 0.0 | yes | Time complaint registered. |  |
| `source` | VARCHAR |  | 0.0 | yes | Channel (Customer Care Centre, WhatsApp, app, web, …). |  |
| `complaint_type` | VARCHAR |  | 0.0 | **withheld** | TARGET. Complaint category assigned by the utility. |  |
| `complaint_sub_type` | VARCHAR |  | 0.0 | **withheld** | TARGET. Sub-category. |  |
| `complaint_status` | VARCHAR |  | 0.0 | **withheld** | TARGET (outcome). Final status. |  |
| `completion_by_date` | TIMESTAMP | date | 0.0 | **withheld** | TARGET (outcome). Completion date. |  |
| `completion_time` | VARCHAR | HH:MM:SS | 0.0 | **withheld** | TARGET (outcome). Completion time. |  |
| `circle_name` | VARCHAR |  | 0.0 | yes | Circle. |  |
| `division_name` | VARCHAR |  | 0.0 | yes | Division. |  |
| `sub_division_name` | VARCHAR |  | 0.0 | yes | Sub-division. |  |
| `section_name` | VARCHAR |  | 0.0 | yes | Section. |  |
| `segment_rural_urban` | VARCHAR |  | 0.0 | yes | RURAL / URBAN. |  |
| `category` | VARCHAR |  | 0.0 | yes | Consumer tariff category. |  |
| `office_that_resolved_it` | VARCHAR |  | 0.0 | **withheld** | TARGET (routing). Office that resolved the complaint. |  |

## `response_time_rules`

| Column | Type | Unit | Null % | In test? | Description | Masking |
|---|---|---|---|---|---|---|
| `description_of_complaint` | VARCHAR |  | 0.0 | n/a | Complaint description in the utility's response-time standard. |  |
| `specified_period` | VARCHAR |  | 34.8 | n/a | Specified resolution period. |  |
