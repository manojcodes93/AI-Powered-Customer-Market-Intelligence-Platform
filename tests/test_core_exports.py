from pathlib import Path

import pandas as pd

from src.core.exports import export_csv, export_html, export_json


def test_csv_export_writes_frame(tmp_path):
    path = export_csv(pd.DataFrame({"a": [1, 2]}), "data.csv", root=tmp_path)

    assert path.exists()
    assert "a" in path.read_text(encoding="utf-8")


def test_json_export_writes_computed_data(tmp_path):
    path = export_json({"rows": 2, "score": 0.75}, "data.json", root=tmp_path)

    assert path.exists()
    assert '"rows": 2' in path.read_text(encoding="utf-8")


def test_html_export_escapes_sections(tmp_path):
    path = export_html(
        "Report",
        [("Findings", ["<script>alert(1)</script>"]), ("Table", pd.DataFrame({"x": [1]}))],
        "report.html",
        root=tmp_path,
    )
    content = path.read_text(encoding="utf-8")

    assert isinstance(path, Path)
    assert "<h1>Report</h1>" in content
    assert "&lt;script&gt;" in content
    assert "<table" in content
