import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .artifacts import artifact_path


def export_csv(frame: pd.DataFrame, name: str, *, subdirectory: str | None = None, root: Path | None = None) -> Path:
    """Export a DataFrame to CSV."""
    path = artifact_path(name, subdirectory=subdirectory, root=root) if root else artifact_path(name, subdirectory=subdirectory)
    frame.to_csv(path, index=False)
    return path


def export_json(data: Any, name: str, *, subdirectory: str | None = None, root: Path | None = None) -> Path:
    """Export a JSON-serializable object with computed values only."""
    path = artifact_path(name, subdirectory=subdirectory, root=root) if root else artifact_path(name, subdirectory=subdirectory)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


def render_html_report(title: str, sections: list[tuple[str, Any]]) -> str:
    """Render a simple local HTML report from computed sections."""
    parts = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>body{font-family:Arial,sans-serif;margin:2rem;color:#222}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ddd;padding:.4rem;text-align:left}th{background:#f4f4f4}h2{margin-top:2rem}</style>",
        "</head><body>",
        f"<h1>{html.escape(title)}</h1>",
    ]
    for heading, content in sections:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        if isinstance(content, pd.DataFrame):
            parts.append(content.to_html(index=False, escape=True))
        elif isinstance(content, list):
            parts.append("<ul>")
            parts.extend(f"<li>{html.escape(str(item))}</li>" for item in content)
            parts.append("</ul>")
        else:
            parts.append(f"<pre>{html.escape(json.dumps(content, indent=2, default=str))}</pre>")
    parts.append("</body></html>")
    return "\n".join(parts)


def export_html(
    title: str,
    sections: list[tuple[str, Any]],
    name: str,
    *,
    subdirectory: str | None = None,
    root: Path | None = None,
) -> Path:
    """Export a computed report as HTML."""
    path = artifact_path(name, subdirectory=subdirectory, root=root) if root else artifact_path(name, subdirectory=subdirectory)
    path.write_text(render_html_report(title, sections), encoding="utf-8")
    return path
