import json
from typing import Any

import pandas as pd
import plotly.io as pio
import streamlit as st

from src.applications.catalogue import get_application
from src.applications.compatibility import rank_applications
from src.applications.contracts import ApplicationApproval, ExecutionResult
from src.applications.executor import execute_application
from src.core.artifacts import save_json
from src.core.exports import export_csv, export_html, export_json
from src.core.orchestration import DatasetManager
from src.dashboard.presentation import compatibility_options, compatibility_sections, interpretation_lines
from src.genai.client import GroqClient
from src.genai.schemas import AssistantResponse
from src.genai.service import GenAIService

st.set_page_config(page_title="MarketMind", layout="wide")
st.title("MarketMind")
st.caption("Dataset-agnostic data intelligence with grounded assistance and explicit approvals.")


def display_table(table: pd.DataFrame) -> None:
    """Render a DataFrame with a compatible Streamlit width argument."""
    try:
        st.dataframe(table, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(table, use_container_width=True, hide_index=True)


def display_plot(figure_json: str) -> None:
    """Render a Plotly figure from saved JSON."""
    figure = pio.from_json(figure_json)
    try:
        st.plotly_chart(figure, width="stretch")
    except TypeError:
        st.plotly_chart(figure, use_container_width=True)


def export_button(label: str, data: Any, filename: str, file_type: str) -> None:
    """Write an artifact and expose it as a download."""
    path = save_json(data, filename, subdirectory="exports")
    st.download_button(label, data=path.read_bytes(), file_name=filename, mime=file_type)


if "manager" not in st.session_state:
    st.session_state.manager = DatasetManager()
manager: DatasetManager = st.session_state.manager

st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader(
    "Upload one CSV or XLSX dataset",
    type=["csv", "xlsx"],
    accept_multiple_files=False,
)

if uploaded is not None:
    upload_token = (uploaded.name, len(uploaded.getvalue()))
    if st.session_state.get("upload_token") != upload_token:
        manager.reset()
        st.session_state.pop("last_execution", None)
        st.session_state.pop("assistant_messages", None)
        try:
            manager.ingest(uploaded)
            manager.clean()
        except Exception as error:
            st.sidebar.error(f"Could not load dataset: {error}")
        else:
            st.session_state.upload_token = upload_token
            st.rerun()

session = manager.session
if session is None:
    st.info("Upload a CSV or XLSX dataset in the sidebar to begin.")
    st.stop()

quality = session.quality_after or session.quality_before
st.sidebar.success(session.record.name)
st.sidebar.metric("Rows", session.record.row_count)
st.sidebar.metric("Columns", session.record.column_count)
st.sidebar.metric("Quality score", f"{quality.quality_score:.1f}")

data_tab, explore_tab, applications_tab, assistant_tab = st.tabs(
    ["1. Data & Quality", "2. Explore & Understand", "3. Applications & Results", "Grounded Assistant"]
)

with data_tab:
    st.subheader("Automatic profiling and safe cleaning")
    st.caption("Safe transformations were applied automatically. The original dataset is preserved in memory.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows before", session.cleaning_result.quality_comparison["rows_before"] if session.cleaning_result else session.record.row_count)
    col2.metric("Rows after", session.record.row_count)
    col3.metric("Missing cells", quality.missing_cells)
    col4.metric("Duplicate rows", quality.duplicate_rows)

    with st.expander("Schema and inferred roles", expanded=True):
        display_table(pd.DataFrame([column.__dict__ for column in session.schema.columns]))
        display_table(pd.DataFrame([item.__dict__ for item in session.role_inference.suggestions]))

    with st.expander("Cleaning report"):
        st.json(
            {
                "applied": [item.to_dict() for item in session.cleaning_result.applied] if session.cleaning_result else [],
                "skipped": [item.to_dict() for item in session.cleaning_result.skipped] if session.cleaning_result else [item.to_dict() for item in session.cleaning_plan if not item.safe],
                "changes": session.cleaning_result.changes if session.cleaning_result else {},
                "quality": session.cleaning_result.quality_comparison if session.cleaning_result else {},
            }
        )

    destructive_actions = [item for item in session.cleaning_plan if not item.safe]
    if destructive_actions:
        st.subheader("Destructive cleaning approval")
        selected_actions = st.multiselect(
            "Approve specific destructive actions",
            options=[item.action for item in destructive_actions],
            format_func=lambda value: f"{value} — {next(item.reason for item in destructive_actions if item.action == value)}",
        )
        if st.button("Apply approved destructive cleaning"):
            try:
                manager.clean(approved_actions=set(selected_actions))
            except Exception as error:
                st.error(f"Cleaning failed: {error}")
            else:
                st.session_state.pop("last_execution", None)
                st.success("Cleaning updated the working dataset.")
                st.rerun()

    st.subheader("Confirm analytical roles")
    all_columns = [str(column) for column in session.frame.columns]
    target_options = [None, *all_columns]
    default_target = session.role_inference.target_candidates[0] if session.role_inference.target_candidates else None
    target = st.selectbox(
        "Supervised target",
        options=target_options,
        index=target_options.index(default_target) if default_target in target_options else 0,
    )
    features = st.multiselect(
        "Relevant feature columns",
        options=all_columns,
        default=session.role_inference.feature_candidates,
    )
    datetime_column = st.selectbox(
        "Datetime column",
        options=target_options,
        index=target_options.index(session.role_inference.datetime_candidates[0]) if session.role_inference.datetime_candidates and session.role_inference.datetime_candidates[0] in target_options else 0,
    )
    text_columns = st.multiselect(
        "Text columns",
        options=all_columns,
        default=session.role_inference.text_candidates,
    )
    if st.button("Confirm roles"):
        try:
            manager.confirm_roles(
                target=target,
                features=features,
                datetime_column=datetime_column,
                text_columns=text_columns,
            )
        except Exception as error:
            st.error(f"Role confirmation failed: {error}")
        else:
            st.success("Roles confirmed and stored for this session.")

    with st.expander("Working dataset preview"):
        display_table(session.frame.head(100))

with explore_tab:
    st.subheader("Automatic EDA and deterministic findings")
    if st.button("Run automatic analysis") or session.eda is not None:
        if session.eda is None:
            with st.spinner("Computing statistics and findings..."):
                manager.analyze()
        eda = session.eda
        st.metric("Numeric columns", len(eda.numeric_summary))
        st.metric("Categorical columns", len(eda.categorical_summary))
        st.metric("Findings", len(eda.findings))

        for finding in eda.findings:
            with st.expander(f"{finding.category}: {finding.statement}"):
                st.json(finding.to_dict())

        if not eda.numeric_summary.empty:
            st.caption("Numeric summary")
            display_table(eda.numeric_summary)
        if not eda.correlations.empty:
            st.caption("Correlations")
            display_table(eda.correlations)

        for key, figure_json in list(eda.plots.items())[:8]:
            st.caption(key)
            try:
                display_plot(figure_json)
            except Exception as error:
                st.warning(f"Could not render {key}: {error}")

        export_button("Export EDA JSON", eda.to_dict(), "eda_results.json", "application/json")
        csv_path = export_csv(eda.numeric_summary, "numeric_summary.csv")
        st.download_button(
            "Export numeric summary CSV",
            data=csv_path.read_bytes(),
            file_name="numeric_summary.csv",
            mime="text/csv",
        )

with applications_tab:
    st.subheader("Application catalogue")
    st.caption("Scores are deterministic feasibility indicators, not accuracy estimates or probabilities of success.")
    compatibility_results = rank_applications(
        session.frame,
        schema=session.schema,
        quality=quality,
        roles=session.confirmed_roles,
    )
    options = compatibility_options(compatibility_results)
    selected_id = st.selectbox("Select an application", options=list(options)) if options else None

    if selected_id:
        selected_result = next(item for item in compatibility_results if item.application_id == selected_id)
        spec = get_application(selected_id)
        sections = compatibility_sections(selected_result)
        st.markdown(f"**{spec.name}**")
        for line in sections["overview"]:
            st.caption(line)
        with st.expander("Why this application fits", expanded=True):
            for line in sections["reasons"]:
                st.write(f"- {line}")
        with st.expander("Contract and methodology"):
            for line in sections["contract"]:
                st.write(f"- {line}")
        with st.expander("Limitations"):
            for line in sections["limitations"]:
                st.write(f"- {line}")
        if sections["needs_confirmation"]:
            st.warning("Needs confirmation: " + "; ".join(sections["needs_confirmation"]))
        if sections["missing"]:
            st.warning("Missing: " + "; ".join(sections["missing"]))
        if sections["warnings"]:
            st.warning("Analytical warnings: " + "; ".join(sections["warnings"]))

        st.subheader("Execution approval")
        application_approved = st.checkbox("Approve running this application")
        model_training_approved = st.checkbox("Approve model training for this application")
        target_confirmed = st.checkbox("Confirm the selected target column")
        features_confirmed = st.checkbox("Confirm the selected feature columns")
        approval = ApplicationApproval(
            application_approved=application_approved,
            model_training_approved=model_training_approved,
            target_confirmed=target_confirmed,
            features_confirmed=features_confirmed,
        )

        if st.button("Run selected application"):
            with st.spinner(f"Running {spec.name}..."):
                result = execute_application(
                    selected_id,
                    session.frame,
                    session.confirmed_roles,
                    approval,
                    compatibility=selected_result,
                )
            st.session_state.last_execution = result.model_dump(mode="json")
            save_json(
                result.model_dump(mode="json"),
                f"{selected_id}_result.json",
                subdirectory=session.record.dataset_id,
            )

    last_execution = st.session_state.get("last_execution")
    if last_execution:
        st.subheader("Last execution result")
        st.metric("Status", last_execution["status"])
        execution_result = ExecutionResult.model_validate(last_execution)
        for line in interpretation_lines(execution_result):
            st.caption(line)
        with st.expander("Metrics and artifacts"):
            st.json(last_execution)
        export_button("Export execution JSON", last_execution, "application_result.json", "application/json")

with assistant_tab:
    st.subheader("Grounded conversational exploration")
    st.caption("Live Groq calls stay disabled unless you explicitly enable them and approve the model.")
    allow_live = st.checkbox("Allow a live Groq call for the next question")
    approved_model = st.text_input("Approved Groq model", value="")
    if allow_live and not approved_model:
        st.warning("Enter the explicitly approved model name to allow a live call.")

    finding_options = [None]
    if session.eda:
        finding_options.extend([finding.id for finding in session.eda.findings])
    selected_finding_id = st.selectbox("Optional finding to explain", options=finding_options)
    selected_finding = None
    if selected_finding_id and session.eda:
        selected_finding = next(
            finding.to_dict() for finding in session.eda.findings if finding.id == selected_finding_id
        )

    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = []
    for message in st.session_state.assistant_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask about the computed profile, findings, or applications")
    if question:
        st.session_state.assistant_messages.append({"role": "user", "content": question})
        live_allowed = allow_live and bool(approved_model.strip())
        client = GroqClient(approved_model=approved_model) if live_allowed else None
        service = GenAIService(client)
        compatibility_dicts = [
            result.model_dump(mode="json") for result in compatibility_results
        ]
        context = manager.context()
        context["compatibility_results"] = compatibility_dicts
        response: AssistantResponse = service.ask(
            question,
            context,
            compatibility_results=compatibility_dicts,
            finding=selected_finding,
            allow_live=live_allowed,
        )
        st.session_state.assistant_messages.append({"role": "assistant", "content": response.answer})
        st.session_state.assistant_messages.append({"role": "assistant", "content": f"Mode: {response.mode}; Sources: {', '.join(response.sources)}"})
        st.rerun()

with st.sidebar.expander("Exports"):
    export_button("Export session context JSON", manager.context(), "session_context.json", "application/json")
    report_sections: list[tuple[str, Any]] = [
        ("Dataset", manager.context()["dataset"]),
        ("Quality", quality.to_dict()),
        ("Findings", [finding.to_dict() for finding in session.eda.findings] if session.eda else []),
    ]
    path = export_html("MarketMind Report", report_sections, "marketmind_report.html")
    st.download_button("Export HTML report", data=path.read_bytes(), file_name="marketmind_report.html", mime="text/html")
