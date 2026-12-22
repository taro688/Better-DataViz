import json

import altair as alt
import pandas as pd
import pytest

from src.candidates import propose_candidates
from src.guardrails import audit_and_fix
from src.io_loader import load_from_bytes
from src.profiling import profile_df
from src.render import render_vegalite
import streamlit as st

from streamlit_app import (
    _download_visualization_spec,
    _resolve_visualization_plan,
    df_to_records_jsonsafe,
)


def test_download_button_uses_streamlit_file_name_keyword(monkeypatch):
    captured = {}

    def fake_download_button(label, **kwargs):
        captured["label"] = label
        captured.update(kwargs)
        return False

    monkeypatch.setattr(st, "download_button", fake_download_button)
    spec = {"mark": "bar", "encoding": {}}

    _download_visualization_spec(spec)

    assert captured["label"] == "Download Vega-Lite Spec"
    assert captured["file_name"] == "viz.json"
    assert "filename" not in captured
    assert captured["mime"] == "application/json"


def test_no_gemini_file_to_rendered_chart_integration():
    source = (
        b"category,year,value,active\n"
        b"A,2024,10,true\n"
        b"A,2025,12,false\n"
        b"B,2024,,true\n"
        b"B,2025,18,false\n"
    )
    df = load_from_bytes("mixed.csv", source)

    profile = profile_df(df)
    candidates = propose_candidates(profile)
    plan = _resolve_visualization_plan(None, df, candidates)
    plan, transformed_df, notices = audit_and_fix(plan, df)

    spec = plan["vegalite_spec"].copy()
    spec["encoding"] = plan["vegalite_spec"].get("encoding", {}).copy()
    spec["data"] = {"values": df_to_records_jsonsafe(transformed_df)}
    chart = render_vegalite(spec)
    exported = json.dumps(spec)

    assert isinstance(chart, alt.Chart)
    assert isinstance(profile, dict)
    assert candidates
    assert plan["chart_type"]
    assert transformed_df["value"].isna().sum() == 1
    assert "category" in exported
    assert isinstance(notices, list)


def test_mixed_data_guardrails_preserve_original_and_reduce_only_categories():
    df = pd.DataFrame({
        "category": [f"category-{index}" for index in range(50)],
        "year": [2020 + index % 5 for index in range(50)],
        "date": [f"2025-01-{(index % 28) + 1:02d}" for index in range(50)],
        "value": [float(index) if index % 7 else None for index in range(50)],
    })
    original = df.copy(deep=True)
    plan = {
        "chart_type": "line",
        "encodings": {"x": "date", "y": "value", "color": "category"},
        "vegalite_spec": {
            "mark": "line",
            "encoding": {
                "x": {"field": "date", "type": "temporal"},
                "y": {"field": "value", "type": "quantitative"},
                "color": {"field": "category", "type": "nominal"},
            },
        },
    }

    checked_plan, transformed_df, _ = audit_and_fix(plan, df)

    pd.testing.assert_frame_equal(df, original)
    assert pd.api.types.is_datetime64_any_dtype(transformed_df["date"])
    assert checked_plan["vegalite_spec"]["encoding"]["x"]["type"] == "temporal"
    assert transformed_df["category"].nunique(dropna=True) <= 41


def test_empty_and_malformed_inputs_do_not_reach_rendering():
    with pytest.raises(Exception) as empty_error:
        load_from_bytes("empty.csv", b"")
    assert "empty" in str(empty_error.value).lower()

    with pytest.raises(Exception) as malformed_error:
        load_from_bytes("data.csv", b'a,b\n1,"unterminated\n')
    assert "malformed" in str(malformed_error.value).lower()
