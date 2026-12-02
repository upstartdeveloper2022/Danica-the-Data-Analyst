from io import BytesIO
from pathlib import Path

from docx import Document
from pptx import Presentation
import pandas as pd
import plotly.graph_objects as go
from pptx.enum.text import MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE_TYPE

from chart_engine import generate_milestone3_charts
from data_loader import load_dataset
from data_profiler import profile_dataset
from diagnostics_engine import run_root_cause_diagnostics
from forecast_engine import generate_metric_forecast
from kpi_engine import identify_and_compute_kpis
from summary_engine import (
    _add_sanitized_runs,
    _render_plotly_png,
    build_executive_brief,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "sample_data" / "operations_sample.csv"


def _count_pictures(slide) -> int:
    return sum(1 for shape in slide.shapes if shape.shape_type == MSO_SHAPE_TYPE.PICTURE)


def test_build_executive_brief_docx_and_pptx_end_to_end():
    df = load_dataset(SAMPLE_CSV)
    profile = profile_dataset(df)
    kpis = identify_and_compute_kpis(df, date_col="date")
    charts = generate_milestone3_charts(
        df, metric_col="tickets_received", date_col="date", category_col="department"
    )
    diag = run_root_cause_diagnostics(
        df, metric_col="tickets_received", date_col="date", category_cols=["department", "region"]
    )
    forecast = generate_metric_forecast(df, metric_col="tickets_received", date_col="date")

    brief = build_executive_brief(
        source_name="operations_sample.csv",
        profile=profile,
        kpi_result=kpis,
        diagnostics=diag,
        forecast_result=forecast,
        chart_bundle=charts,
        focus_metric="tickets_received",
    )

    assert len(brief["headline_bullets"]) >= 2
    assert len(brief["driver_bullets"]) >= 1
    assert len(brief["forecast_bullets"]) == 1

    # Validate Word (.docx) Executive Brief
    assert isinstance(brief["docx_bytes"], bytes)
    assert len(brief["docx_bytes"]) > 2000
    doc = Document(BytesIO(brief["docx_bytes"]))
    doc_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Executive Brief: operations_sample.csv" in doc_text
    assert "Visual Performance Snapshot" in doc_text
    assert len(doc.tables) == 1
    assert len(doc.inline_shapes) == 2

    # Validate Visual PowerPoint (.pptx) Stakeholder Deck
    assert isinstance(brief["pptx_bytes"], bytes)
    assert len(brief["pptx_bytes"]) > 2000
    prs = Presentation(BytesIO(brief["pptx_bytes"]))
    assert len(prs.slides) == 5
    assert prs.slides[0].shapes.title.text == "Stakeholder Deck: operations_sample.csv"
    assert prs.slides[1].shapes.title.text == "Key Performance Highlights"
    assert _count_pictures(prs.slides[1]) == 1
    assert prs.slides[2].shapes.title.text == "Root-Cause & Segment Drivers"
    assert _count_pictures(prs.slides[2]) == 1
    assert prs.slides[3].shapes.title.text == "Short-Term Outlook"
    assert _count_pictures(prs.slides[3]) == 1
    assert prs.slides[4].shapes.title.text == "Data Readiness & Analyst Caveats"


def test_sanitized_docx_runs_and_section_three_fallback():
    doc = Document()
    paragraph = doc.add_paragraph()
    _add_sanitized_runs(paragraph, "**First\n\nline** and __second line__", max_len=60)
    assert paragraph.text == "First line and second line"
    assert paragraph.runs[0].bold is True
    assert paragraph.runs[-1].bold is True

    brief = build_executive_brief(
        source_name="dataset.csv",
        profile={
            "row_count": 1,
            "col_count": 1,
            "duplicate_rows": 0,
            "readiness_notes": [],
        },
        kpi_result={"kpis": [], "notes": []},
        diagnostics={"findings": ["**Long\n\nprose** " + "detail " * 60]},
        chart_bundle=None,
    )
    output_doc = Document(BytesIO(brief["docx_bytes"]))
    text = "\n".join(paragraph.text for paragraph in output_doc.paragraphs)
    assert "**" not in text
    assert "\n\n" not in text
    assert "Top Segment Breakdown chart is unavailable" in text
    assert len(output_doc.inline_shapes) == 0


def test_long_caveat_is_preserved_and_autofit_on_final_slide():
    caveat = "This caveat must remain complete " * 9 + "and must not end mid-sentence."
    brief = build_executive_brief(
        source_name="dataset.csv",
        profile={
            "row_count": 1,
            "col_count": 1,
            "duplicate_rows": 0,
            "readiness_notes": [caveat],
        },
        kpi_result={"kpis": [], "notes": []},
    )
    prs = Presentation(BytesIO(brief["pptx_bytes"]))
    final_slide = prs.slides[-1]
    body = next(
        shape
        for shape in final_slide.shapes
        if shape.has_text_frame and shape != final_slide.shapes.title
    )

    assert caveat in body.text
    assert body.text_frame.auto_size == MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE


def test_brief_formats_forecast_date_and_metric_values_consistently():
    kpi_result = {
        "kpis": [
            {
                "metric": "revenue",
                "label": "Revenue",
                "aggregation": "sum",
                "primary_value": 1069.9,
                "min": 100.0,
                "max": 1069.9,
                "delta": None,
            }
        ],
        "notes": [],
    }
    forecast_result = {
        "available": True,
        "metric": "revenue",
        "last_actual": 1069.9,
        "next_forecast": 788.35,
        "method": "Holt Linear Exponential Smoothing",
        "forecast_df": pd.DataFrame(
            {
                "order_date": [pd.Timestamp("2035-09-10")],
                "forecast_value": [788.35],
            }
        ),
        "notes": [],
        "chart": None,
    }

    brief = build_executive_brief(
        source_name="ecommerce.csv",
        profile={
            "row_count": 1,
            "col_count": 2,
            "duplicate_rows": 0,
            "readiness_notes": [],
        },
        kpi_result=kpi_result,
        diagnostics={
            "findings": [
                "By Category A leads with 100.00 (50.00% of total).",
                "By Category B leads with 90.00 (45.00% of total).",
                "By Category C leads with 80.00 (40.00% of total).",
                "Largest recent shift in Category A: Group A changed by +10.00.",
                "Detected 6 statistical outlier row(s) for Revenue using the 1.5×IQR rule.",
            ]
        },
        forecast_result=forecast_result,
    )
    doc = Document(BytesIO(brief["docx_bytes"]))
    doc_text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    pptx = Presentation(BytesIO(brief["pptx_bytes"]))
    pptx_text = "\n".join(
        shape.text
        for slide in pptx.slides
        for shape in slide.shapes
        if hasattr(shape, "text")
    )

    assert "Revenue (sum): 1,069.90." in doc_text
    assert "788.35 on 2035-09-10" in doc_text
    assert "Detected 6 statistical outlier row(s)" in doc_text
    assert "788.35 on 2035-09-10" in pptx_text
    assert "Detected 6 statistical outlier row(s)" in pptx_text
    assert "2072995200000" not in doc_text + pptx_text


def test_static_chart_renderer_handles_scattergl_traces():
    fig = go.Figure(
        go.Scattergl(
            x=pd.date_range("2026-01-01", periods=4),
            y=[100.0, 120.0, 115.0, 140.0],
            mode="lines+markers",
        )
    )

    image = _render_plotly_png(fig)

    assert image is not None
    assert image.startswith(b"\x89PNG\r\n\x1a\n")
