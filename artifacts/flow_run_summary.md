# Pipeline Flow Run Summary

**Overall result: SUCCESS**

- Run ID: `681d0652-ec44-4d8c-865b-d826526115cb`
- Mode: dry-run (no LLM calls)
- Started: 2026-08-02T11:23:02.363480+00:00
- Ended: 2026-08-02T11:23:08.078446+00:00
- Final stage: completed

## Stage Statuses

| Stage | Status |
|---|---|
| Analyst Crew | success |
| Handoff Validation | success |
| Scientist Crew | success |
| Final Validation | success |

## Artifacts

- `clean_data_csv`: `data/processed/clean_data.csv`
- `dataset_contract_json`: `artifacts/dataset_contract.json`
- `eda_report_html`: `artifacts/eda_report.html`
- `insights_md`: `artifacts/insights.md`
- `features_csv`: `data/processed/features.csv`
- `model_joblib`: `artifacts/model.joblib`
- `evaluation_report_md`: `artifacts/evaluation_report.md`
- `model_card_md`: `artifacts/model_card.md`
- `model_metrics_json`: `artifacts/model_metrics.json`

## Dataset Checksums

- Raw dataset unchanged: **True** (`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`)
- Cleaned dataset unchanged: **True** (`a6b31ec5157386437d3e68ff7ffd6b2337d23171343acb59f123ba80160eae3e`)

## Stage Timeline

| Stage | Status | Started | Ended | Detail |
|---|---|---|---|---|
| initialize_pipeline | success | 2026-08-02T11:23:02.363493+00:00 | 2026-08-02T11:23:02.367531+00:00 |  |
| execute_analyst_crew | success | 2026-08-02T11:23:02.368469+00:00 | 2026-08-02T11:23:05.052492+00:00 |  |
| validate_handoff | success | 2026-08-02T11:23:05.054004+00:00 | 2026-08-02T11:23:05.785064+00:00 |  |
| execute_scientist_crew | success | 2026-08-02T11:23:05.786047+00:00 | 2026-08-02T11:23:08.058941+00:00 |  |
| validate_final_outputs | success | 2026-08-02T11:23:08.060234+00:00 | 2026-08-02T11:23:08.077575+00:00 |  |
| produce_summary | success | 2026-08-02T11:23:08.078406+00:00 | 2026-08-02T11:23:08.079787+00:00 |  |
