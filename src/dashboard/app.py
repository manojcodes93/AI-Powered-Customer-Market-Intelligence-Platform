import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.artifacts import load_json
from src.dashboard.workflow import (
    profile_uploaded_tables,
    recommend_tasks,
    run_generic_pipeline,
    run_selected_task,
)

st.set_page_config(page_title="MarketMind", layout="wide")
st.title("MarketMind")
st.caption("Domain-aware data intelligence with approved, grounded workflows.")

uploaded_files = st.file_uploader(
    "Upload one or more CSV tables",
    type=["csv"],
    accept_multiple_files=True,
)

if uploaded_files:
    frames = {
        uploaded.name: pd.read_csv(io.BytesIO(uploaded.getvalue()))
        for uploaded in uploaded_files
    }
    st.success(f"Loaded {len(frames)} table(s).")

    profile = profile_uploaded_tables(frames)
    with st.expander("Generic profile"):
        st.json(profile.to_dict())

    candidates = recommend_tasks(profile)
    st.subheader("Recommended tasks")
    for candidate in candidates:
        st.write(
            f"**{candidate.name}** — confidence {candidate.confidence:.2f} — "
            f"{candidate.rationale}"
        )
        if candidate.missing_columns:
            st.write(f"Missing: {', '.join(candidate.missing_columns)}")

    task_names = [candidate.name for candidate in candidates]
    selected_task = st.selectbox("Task", task_names) if task_names else None
    approved = st.checkbox("Approve running the selected approved workflow for this session.")

    if st.button("Run approved preparation pipeline"):
        if not approved:
            st.error("Approval is required before running a pipeline.")
        else:
            first_frame = next(iter(frames.values()))
            context = run_generic_pipeline(first_frame)
            report = context["eda_report"]
            st.json(
                {
                    "rows_before": report.summary.row_count,
                    "columns_before": report.summary.column_count,
                    "rows_after_cleaning": len(context["frame"]),
                    "columns_after_cleaning": len(context["frame"].columns),
                }
            )
            st.json(
                {
                    name: table.to_dict(orient="records")
                    for name, table in {
                        "numeric": report.summary.numeric,
                        "categorical": report.summary.categorical,
                        "datetime": report.summary.datetime,
                        "text": report.summary.text,
                        "missing": report.summary.missing,
                    }.items()
                }
            )

    if st.button("Run selected task"):
        if not approved:
            st.error("Approval is required before running a task.")
        elif not selected_task:
            st.error("No recommended task is available.")
        else:
            with st.spinner(f"Running {selected_task}..."):
                try:
                    result = run_selected_task(selected_task, frames)
                except Exception as error:
                    st.error(str(error))
                else:
                    st.subheader("Metrics")
                    st.json(result["metrics"])
                    for name, table in result["tables"].items():
                        st.subheader(name.replace("_", " ").title())
                        st.dataframe(table)

st.subheader("Saved artifacts")
artifact_root = Path("artifacts")
metric_files = sorted(artifact_root.glob("*/metrics.json")) if artifact_root.exists() else []
if not metric_files:
    st.info("No saved metrics artifacts yet.")
for path in metric_files:
    with st.expander(str(path)):
        st.json(load_json(path))
