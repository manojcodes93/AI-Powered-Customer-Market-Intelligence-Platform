# MarketMind Demo Guide

> **Status:** This guide describes the implemented app flow in `src/dashboard/app.py`. A real-dataset demo awaits owner-supplied or explicitly approved data; no current demo result, model metric, or live Groq output is claimed.

Use **one CSV or XLSX dataset at a time**. Olist may be shown only as an optional historical example after the generic flow is understood.

## 1. Preparation

Before a demo:

1. Obtain owner-supplied or explicitly approved real data. Do not download datasets silently.
2. Record the dataset class and target status in `docs/TEST_DATASETS.md`.
3. Install dependencies and run the test suite from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

Do not quote a test result unless it was actually produced in the current environment. Reported implementation-checkpoint results are in `docs/DEVELOPMENT_LOG.md`.

## 2. Launch

```powershell
streamlit run src/dashboard/app.py
```

The app opens with a sidebar file uploader and four tabs:

- `1. Data & Quality`
- `2. Explore & Understand`
- `3. Applications & Results`
- `Grounded Assistant`

The first three are the approved product sections; the fourth is the optional assistant surface.

## 3. Upload and data health

Demonstrate:

1. Upload one approved `.csv` or `.xlsx` file in the sidebar. A new upload clears the previous session state.
2. Observe sidebar metrics for rows, columns, and quality score.
3. In `1. Data & Quality`, review:
   - rows before/after safe cleaning, missing cells, and duplicate rows;
   - schema and inferred roles tables;
   - applied/skipped cleaning actions and computed quality comparison;
   - destructive actions waiting for approval;
   - supervised target, feature, datetime, and text selectors;
   - working dataset preview.
4. If destructive actions are present, select specific actions and click **Apply approved destructive cleaning**. Without approval, those actions remain skipped.
5. Click **Confirm roles** to store target/feature/datetime/text choices. Inferred candidates are not final until this step.

Say explicitly:

- No domain-specific filename or schema was required.
- The original frame is preserved in the registry.
- Cleaning approval did not approve any model execution.

## 4. Exploration and findings

Demonstrate:

1. Click **Run automatic analysis** in `2. Explore & Understand`.
2. Show numeric and categorical summary tables, correlations, deterministic findings, and up to eight Plotly figures.
3. Explain that findings are computed by `run_eda()` from profile/quality/EDA values, not by Groq.
4. Use **Export EDA JSON** and **Export numeric summary CSV** to show computed downloads.

Say explicitly:

- Correlation is association, not causation.
- IQR outlier values are for review; they are not removed without separate cleaning approval.
- Trend summaries are computed from datetime-like pairs; forecasting still requires confirmed roles and gates.

## 5. Applications and results

Demonstrate:

1. In `3. Applications & Results`, review the ranked 16-application catalogue.
2. Point to status labels `ready`, `limited`, `needs_information`, and `unsupported`, plus reasons, missing items, and confirmation needs.
3. State that Python computed the scores; Groq did not.
4. Select an application and inspect required approval boxes:
   - **Approve running this application** for non-automatic applications;
   - **Approve model training for this application** for model-based applications;
   - **Confirm the selected target column** and **Confirm the selected feature columns** where required.
5. Confirm roles in section 3 before running supervised or forecasting applications.
6. Click **Run selected application**. Blocked results show which gate failed; successful results show metrics/artifacts.
7. Use **Export execution JSON** to download the result.

Say explicitly:

- No model trained on upload or safe cleaning.
- Unsupported applications are blocked by hard gates and cannot be run by increasing a score manually.
- Forecasting uses a chronological split only.

## 6. Grounded assistant

Default mode is deterministic fallback. To demonstrate fallback:

1. Ask a question about the computed profile, findings, or applications.
2. Show the response mode, sources, and warnings.

Live Groq mode requires owner-configured `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_ENABLED`, and explicit authorization of the selected model. The tab offers **Allow a live Groq call for the next question** and an **Approved Groq model** field. No live call has been made in this project; do not present live output as available or validated.

## 7. Exports

The implemented download buttons are:

- EDA JSON (`eda_results.json`)
- Numeric summary CSV (`numeric_summary.csv`)
- Application result JSON (`application_result.json`)
- Session context JSON (`session_context.json`)
- HTML report (`marketmind_report.html`)

Programmatic helpers are in `src/core/exports.py`; files are written under local `artifacts/`.

## 8. Optional Olist historical demo

Olist may be shown only as an optional legacy example:

- Use it to show that legacy domain logic is isolated under `src/domains/`.
- Show that the default workflow does not require it.
- Refer to `docs/VALIDATION_RESULTS.md` as historical only.
- Do not present Olist metrics as validation of the dataset-agnostic platform.

## 9. Current demo limitation

A complete real-dataset demonstration is pending owner-supplied or explicitly approved data. Until then, demonstrate only the mechanics with a dataset the owner provides or approves, and report actual observations without fabricated metrics or performance claims.
