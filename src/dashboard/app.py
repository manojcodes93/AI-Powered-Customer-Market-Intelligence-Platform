import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.artifacts import ARTIFACT_ROOT, load_json
from src.data.validator import validate_dataframe
from src.dashboard.workflow import (
    MAX_PREVIEW_ROWS,
    format_task_label,
    preview_table,
    profile_uploaded_tables,
    recommend_tasks,
    run_generic_pipeline,
    run_selected_task,
    scalar_metrics,
)

MAX_UPLOAD_FILES = 8
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
PREFERRED_METRIC_KEYS = (
    "silhouette",
    "ROC-AUC",
    "PR-AUC",
    "F1",
    "accuracy",
    "model.MAE",
    "model.RMSE",
    "model.MAPE",
)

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
            st.error(f"Could not parse {uploaded.name}: {type(error).__name__}: {error}")
            st.stop()

        result = validate_dataframe(frame, name=uploaded.name)
        if not result.is_valid:
            st.error(f"Invalid table {uploaded.name}: {'; '.join(result.errors)}")
            st.stop()
        for warning in result.warnings:
            st.warning(f"{uploaded.name}: {warning}")
        frames[uploaded.name] = frame
    return frames


def display_metric_cards(metrics: dict[str, object]) -> None:
    """Show the most useful scalar metrics before the raw JSON payload."""
    flattened = scalar_metrics(metrics)
    cards = [
        (key, flattened[key])
        for key in PREFERRED_METRIC_KEYS
        if key in flattened
    ][:4]
    if not cards:
        return

    columns = st.columns(len(cards))
    for column, (key, value) in zip(columns, cards):
        column.metric(key.replace(".", " "), f"{value:.4f}")


def display_artifact(path: Path) -> None:
    """Display one saved JSON artifact without failing the page render."""
    try:
        st.json(load_json(path))
    except Exception as error:
        st.warning(f"Could not display {path}: {type(error).__name__}: {error}")


def display_preview_table(table: object) -> None:
    """Render a responsive preview across supported Streamlit versions."""
    try:
        st.dataframe(table, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(table, use_container_width=True, hide_index=True)


st.sidebar.header("Data intake")
st.sidebar.caption(
    "Upload the eight approved Olist CSV files. Use the exact filenames; "
    "task execution is keyed by file stem."
)
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more CSV tables",
    type=["csv"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload the approved Olist tables from the sidebar to begin.")
    st.stop()

frames = load_uploaded_frames(uploaded_files)
st.sidebar.success(f"Loaded {len(frames)} validated table(s).")

profile = profile_uploaded_tables(frames)
candidates = recommend_tasks(profile)
st.sidebar.metric("Tables loaded", len(frames))
st.sidebar.metric("Executable tasks", len(candidates))

task_options = {
    format_task_label(candidate.name): candidate.name
    for candidate in candidates
}
selected_task = None
if task_options:
    selected_label = st.selectbox("Select a task", list(task_options))
    selected_task = task_options[selected_label]
else:
    st.info("No executable task is available for the uploaded columns.")

approved = st.sidebar.checkbox(
    "Approve running the selected approved workflow for this session."
)
st.sidebar.caption("Approval is required for both preparation and model execution.")

if st.sidebar.button("Run approved preparation pipeline"):
    if not approved:
        st.error("Approval is required before running a pipeline.")
    else:
        first_name = next(iter(frames))
        st.caption(f"Running generic preparation on: {first_name}")
        try:
            with st.spinner("Running generic preparation..."):
                context = run_generic_pipeline(frames[first_name], name=first_name)
        except Exception as error:
            st.error(f"Preparation failed: {type(error).__name__}: {error}")
        else:
            report = context["eda_report"]
            prepared = context["frame"]
            st.metric("Rows before", report.summary.row_count)
            st.metric("Columns before", report.summary.column_count)
            st.metric("Rows after cleaning", len(prepared))
            st.metric("Columns after cleaning", len(prepared.columns))
            with st.expander("Raw EDA summary JSON"):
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

if st.sidebar.button("Run selected task"):
    if not approved:
        st.error("Approval is required before running a task.")
    elif not selected_task:
        st.error("No executable recommended task is available.")
    else:
        try:
            with st.spinner(f"Running {format_task_label(selected_task)}..."):
                result = run_selected_task(selected_task, frames, approved=approved)
        except (ValueError, PermissionError, KeyError) as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Task execution failed: {type(error).__name__}: {error}")
        else:
            result["tables"] = {
                name: preview_table(table)
                for name, table in result["tables"].items()
            }
            result["task"] = selected_task
            st.session_state["last_result"] = result
            st.success(f"Completed {format_task_label(selected_task)}.")

overview_tab, tasks_tab, results_tab, artifacts_tab = st.tabs(
    ["Overview", "Tasks", "Results", "Artifacts"]
)

with overview_tab:
    st.subheader("Dataset overview")
    st.caption(
        "Union profile across all uploaded tables; column-level table provenance "
        "is not retained in the merged profile."
    )
    profile_columns = st.columns(3)
    profile_columns[0].metric("Tables", len(frames))
    profile_columns[1].metric("Union columns", len(profile.columns))
    profile_columns[2].metric("Executable tasks", len(candidates))
    with st.expander("Union profile JSON"):
        st.json(profile.to_dict())

with tasks_tab:
    st.subheader("Recommended executable tasks")
    st.caption(
        "Recommendations use union columns; execution still requires the approved "
        "Olist table filenames. Missing-table errors are shown at run time."
    )
    for candidate in candidates:
        st.markdown(
            f"**{format_task_label(candidate.name)}** — "
            f"confidence {candidate.confidence:.0%}"
        )
        st.caption(
            f"{candidate.rationale} Validation: {candidate.split_strategy}. "
            f"Metrics: {', '.join(candidate.metrics)}."
        )

with results_tab:
    last_result = st.session_state.get("last_result")
    if not last_result:
        st.info("Run an approved task from the sidebar to see results here.")
    else:
        task_name = str(last_result["task"])
        st.subheader(f"{format_task_label(task_name)} results")
        display_metric_cards(dict(last_result["metrics"]))
        with st.expander("Raw metrics JSON"):
            st.json(last_result["metrics"])

        st.subheader("Grounded interpretation")
        st.write(last_result["interpretation"])

        with st.expander("Saved files for this run"):
            st.json(last_result["artifacts"])

        for name, table in last_result["tables"].items():
            st.subheader(name.replace("_", " ").title())
            display_preview_table(table)
            if len(table) == MAX_PREVIEW_ROWS:
                st.caption(
                    f"Showing {MAX_PREVIEW_ROWS} rows; full results are saved in artifacts."
                )

with artifacts_tab:
    st.subheader("Saved artifacts")
    artifact_files = sorted(
        [
            *ARTIFACT_ROOT.glob("*/metrics.json"),
            *ARTIFACT_ROOT.glob("*/interpretation.json"),
        ]
    )
    if not artifact_files:
        st.info("No saved metrics or interpretation artifacts yet.")
    for path in artifact_files:
        label = f"{path.parent.name} / {path.stem.replace('_', ' ').title()}"
        with st.expander(label):
            st.caption(str(path))
            display_artifact(path)
