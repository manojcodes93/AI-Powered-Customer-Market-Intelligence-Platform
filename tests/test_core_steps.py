import pandas as pd

from src.core.pipeline import PipelineSpec, PipelineRunner
from src.core.steps import default_step_registry


def test_default_steps_profile_eda_and_clean_one_frame():
    frame = pd.DataFrame(
        {
            " id ": [1, 2, 2],
            "value": [10, 20, 20],
        }
    )
    spec = PipelineSpec(
        name="preparation",
        domain="generic",
        task="preparation",
        steps=("profile", "eda_report", "clean"),
        approved=True,
    )

    result = PipelineRunner(default_step_registry()).run(spec, {"frame": frame, "name": "sample"})

    assert result.context["profile"].name == "sample"
    assert result.context["eda_report"].summary.row_count == 3
    assert len(result.context["frame"]) == 2
    assert result.context["cleaning_report"].dropped_duplicate_rows == 1
