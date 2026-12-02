# Unified Phase I + Phase II Dashboard

`app.py` is the unified Streamlit entry point. Its navigation includes the
Phase I overview, AI-assisted analysis, Human-Only analysis, and Phase II
analysis. The Phase I pages are linked from the existing `dashboard/` folder;
Phase I code is not copied or modified.

Phase II visualizes the saved outputs in `phase 2/data/`; it does not reload
Qwen or rerun inference.

Run from the repository root with the dashboard dependencies installed:

```powershell
python -m streamlit run "phase 2/dashboard/app.py"
```

The Phase II data currently covers Problems 62 and 89 only. Its plots are
exploratory case studies, not full-dataset or causal explanations.

The **Phase II Full Run** page (`full_run_page.py`) shows the outputs of
`scripts/extract_full.py` and `scripts/analyze_full.py` (logit lens, centred
distances, probe AUROC, comment attribution and attention, token view). Until
those scripts have been run, it shows the commands to run them.
