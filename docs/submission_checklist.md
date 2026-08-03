# Final Submission Checklist

## Technical Deliverables (Complete)

- [x] **GitHub repository** — code, data pipeline, tests, and docs committed to `customer-churn-ai-project`.
- [x] **README** — `README.md` covers business problem, executive summary, architecture, and results.
- [x] **7 Streamlit screenshots** — present in `docs/screenshots/`:
  - `01_overview.png`
  - `02_business_insights.png`
  - `03_prediction_form.png`
  - `04_prediction_low_risk.png`
  - `05_prediction_high_risk.png`
  - `06_model_performance.png`
  - `07_pipeline_status.png`
- [x] **Data Analyst Crew** — implemented in `crews/analyst_crew/` (agents, tasks, tools, crew).
- [x] **Data Scientist Crew** — implemented in `crews/scientist_crew/` (agents, tasks, tools, crew).
- [x] **CrewAI Flow** — implemented in `flow/pipeline_flow.py`, orchestrating the Analyst → Scientist handoff.
- [x] **Streamlit dashboard** — implemented in `app/streamlit_app.py`, reusing pipeline artifacts live.
- [x] **87 passing tests** — `pytest` collects and passes 87 tests across `tests/`.

## Pending

- [ ] **Pull Request** — open the PR for this branch against `main`.
- [ ] **10–12 slide presentation** — not yet created.
- [ ] **Demo video (up to 5 minutes)** — not yet recorded.
- [ ] **Final submission** — not yet submitted.
