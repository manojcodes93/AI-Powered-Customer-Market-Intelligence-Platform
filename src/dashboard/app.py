import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.artifacts import load_json
from src.data.validator import validate_dataframe
from src.dashboard.workflow import (
    MAX_PREVIEW_ROWS,
    preview_table,
    profile_uploaded_tables,
    recommend_tasks,
    run_generic_pipeline,
    run_selected_task,
)

MAX_UPLOAD_FILES = 8
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

st.set_page_config(page_title="MarketMind", layout="wide")
st.title("MarketMind")
st.caption("Domain-aware data intelligence with approved, grounded workflows.")


def load_uploaded_frames(uploaded_files: list[object]) -> dict[str, pd.DataFrame]:
    """Validate uploads into a name-to-frame mapping."""
    if len(uploaded_files) > MAX_UPLOAD_FILES:
        st.error(f"Upload at most {MAX_UPLOAD_FILES} CSV files at a time.")
        st.stop()

    names = [uploaded.name for uploaded in uploaded_files]
    if len(names) != len(set(names)):
        st.error("Duplicate uploaded filenames are not allowed.")
        st.stop()

    frames: dict[str, pd.DataFrame] = {}
    for uploaded in uploaded_files:
        payload = uploaded.getvalue()
        if len(payload) > MAX_UPLOAD_BYTES:
            st.error(f"{uploaded.name} exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
            st.stop()
        try:
            frame = pd.read_csv(io.BytesIO(payload))
        except Exception as error:
            st.error(f"Could not parse {uploaded.name}: {type(error).__name__}.")
            st.stop()

        result = validate_dataframe(frame, name=uploaded.name)
        if not result.is_valid:
            st.error(f"Invalid table {uploaded.name}: {'; '.join(result.errors)}")
            st.stop()
        for warning in result.warnings:
            st.warning(f"{uploaded.name}: {warning}")
        frames[uploaded.name] = frame
    return frames


def display_artifact(path: Path) -> None:
    """Display one saved JSON artifact without failing the page render."""
    try:
        st.json(load_json(path))
    except Exception as error:
        st.warning(f"Could not display {path}: {type(error).__name__}.")


uploaded_files = st.file_uploader(
    "Upload one or more CSV tables",
    type=["csv"],
    accept_multiple_files=True,
)

if uploaded_files:
    frames = load_uploaded_frames(uploaded_files)
    st.success(f"Loaded {len(frames)} validated table(s).")

    profile = profile_uploaded_tables(frames)
    with st.expander("Generic profile"):
        st.json(profile.to_dict())

    candidates = recommend_tasks(profile)
    st.subheader("Recommended executable tasks")
    for candidate in candidates:
        st.write(
            f"**{candidate.name}** — confidence {candidate.confidence:.2f} — "
            f"{candidate.rationale}"
        )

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
            st.error("No executable recommended task is available.")
        else:
            with st.spinner(f"Running {selected_task}..."):
                try:
                    result = run_selected_task(selected_task, frames, approved=approved)
                except (ValueError, PermissionError, KeyError) as error:
                    st.error(str(error))
                else:
                    st.subheader("Metrics")
                    st.json(result["metrics"])
                    st.subheader("Grounded interpretation")
                    st.write(result["interpretation"])
                    for name, table in result["tables"].items():
                        st.subheader(name.replace("_", " ").title())
                        preview = preview_table(table)
                        st.dataframe(preview)
                        if len(table) > len(preview):
                            st.caption(
                                f"Showing {MAX_PREVIEW_ROWS} of {len(table)} rows; "
                                "full results are saved in artifacts."
                            )

st.subheader("Saved artifacts")
artifact_root = Path("artifacts")
metric_files = sorted(artifact_root.glob("*/metrics.json")) if artifact_root.exists() else []
if not metric_files:
    st.info("No saved metrics artifacts yet.")
for path in metric_files:
    with st.expander(str(path)):
        display_artifact(path)
