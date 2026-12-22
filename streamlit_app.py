from __future__ import annotations
import json, datetime
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
import numpy as np


from src.io_loader import (
    load_from_bytes,
    load_from_url,
    url_ingestion_available,
    SUPPORTED_EXTS,
)
from src.profiling import profile_df
from src.candidates import propose_candidates
from src.guardrails import audit_and_fix
from src.render import render_vegalite
from src.gemini_client import call_gemini

load_dotenv()

st.set_page_config(page_title="(Better) Dataviz", layout="wide")
st.title("(Better) DataViz")

with st.sidebar:
    st.header("Data Source")
    up = st.file_uploader("Upload file", type=[e.lstrip(".") for e in SUPPORTED_EXTS])
    if url_ingestion_available():
        url = st.text_input("Or enter URL")
    else:
        url = ""
        st.caption("URL ingestion is disabled. It requires an explicit host allowlist.")
    sheet = st.text_input("Excel sheet name (optional)")
    task = st.text_input("Task / question (optional)", "Compare trends over time if present; otherwise show a useful overview.")
    run_btn = st.button("Run AutoViz", type="primary")

@st.cache_data(show_spinner=False)
def _load(name: str, data: bytes, sheet: str|None):
    return load_from_bytes(name, data, sheet)
    
@st.cache_data(show_spinner=False)
def _load_url(url: str, sheet: str|None):
    return load_from_url(url, sheet)

def _json_safe_value(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (pd.Timestamp, datetime.datetime, datetime.date)):
        return v.isoformat()
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return v

def df_to_records_jsonsafe(df: pd.DataFrame):
    recs = df.to_dict(orient="records")
    for r in recs:
        for k, v in list(r.items()):
            r[k] = _json_safe_value(v)
    return recs


def _build_fallback_plan(df: pd.DataFrame, candidates: list[dict]) -> dict | None:
    if not candidates:
        return None

    cand = candidates[0]
    encodings = dict(cand.get("encodings") or {})
    chart_type = cand["chart_type"]
    spec_encoding = {}

    if chart_type == "hist":
        x = encodings.get("x")
        if x and x in df.columns:
            spec_encoding["x"] = {
                "field": x,
                "type": "quantitative",
                "bin": {"maxbins": 30},
            }
            spec_encoding["y"] = {
                "aggregate": "count",
                "type": "quantitative",
                "title": "Count",
            }
        spec_mark = "bar"
    else:
        x = encodings.get("x")
        y = encodings.get("y")
        if x and x in df.columns:
            x_type = "temporal" if pd.api.types.is_datetime64_any_dtype(df[x]) else (
                "quantitative" if pd.api.types.is_numeric_dtype(df[x]) else "nominal"
            )
            spec_encoding["x"] = {"field": x, "type": x_type}
        if y and y in df.columns:
            spec_encoding["y"] = {
                "field": y,
                "type": "quantitative",
            }
        color = encodings.get("color")
        if color and color in df.columns:
            spec_encoding["color"] = {"field": color, "type": "nominal"}

        aggregate = encodings.get("aggregate") or {}
        y_aggregate = aggregate.get("y")
        if y_aggregate and "y" in spec_encoding:
            spec_encoding["y"]["aggregate"] = y_aggregate
        spec_mark = chart_type

    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "mark": spec_mark,
        "encoding": spec_encoding,
        "data": {"name": "data"},
    }
    return {
        "chart_type": chart_type,
        "encodings": encodings,
        "vegalite_spec": spec,
        "rationale": "Fallback heuristic: selected the first viable candidate based on detected types.",
    }


def _resolve_visualization_plan(
    gemini_plan: dict | None,
    df: pd.DataFrame,
    candidates: list[dict],
) -> dict | None:
    if gemini_plan is not None:
        return gemini_plan
    return _build_fallback_plan(df, candidates)


def _download_visualization_spec(spec: dict) -> None:
    st.download_button(
        "Download Vega-Lite Spec",
        data=json.dumps(spec, indent=2),
        file_name="viz.json",
        mime="application/json",
    )


if run_btn:
    df = None
    try:
        if up is not None:
            df = _load(up.name, up.read(), sheet or None)
        elif url:
            df = _load_url(url, sheet or None)
        else:
            st.warning("Please upload a file or enter a URL.")
    except Exception as e:
        st.error(f"Failed to load data: {e}")
    
    if df is not None:
        st.success(f"Loaded data with {len(df)} rows and {len(df.columns)} columns.")
        st.dataframe(df.head(100), use_container_width=True)

        profile = profile_df(df)
        st.subheader("Data Profile")
        st.json(profile)

        candidates = propose_candidates(profile)
        st.subheader("Proposed Chart Candidates")
        st.json(candidates)

        plan = None
        with st.spinner("Calling Gemini to plan visualization..."):
            try:
                vp = call_gemini(task, profile, candidates)
                if vp is not None:
                    plan = vp.model_dump()
            except Exception as e:
                st.info(f"Gemini fallback (reason: {e})")

        plan = _resolve_visualization_plan(plan, df, candidates)
        if plan is None:
            st.error("No viable candidates found.")
            st.stop()

        plan, transformed_df, notices = audit_and_fix(plan, df)
        spec = plan["vegalite_spec"].copy()
        spec["encoding"] = plan["vegalite_spec"].get("encoding", {}).copy()
        spec["data"] = {"values": df_to_records_jsonsafe(transformed_df)}
        
        st.subheader("Chart ")
        chart = render_vegalite(spec)
        st.altair_chart(chart, use_container_width=True)

        st.subheader("Why this chart?")
        st.write(plan.get("rationale", ""))
        if notices:
            with st.expander("Autofixes and Notices"):
                for n in notices:
                    st.write(f"- {n}")

        _download_visualization_spec(spec)