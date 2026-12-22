from __future__ import annotations
import os, json
from typing import Dict, Any
from pydantic import BaseModel, Field


try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


DEFAULT_MODEL = "gemini-2.5-pro"
DEFAULT_TIMEOUT_SECONDS = 15.0


class VizPlan(BaseModel):
    chart_type: str
    encodings: Dict[str, Any]
    vegalite_spec: Dict[str, Any]
    rationale: str = Field(min_length=10)


SYSTEM_PROMPT = (
    "You are an Auto-Visualization Planner. Choose the best chart for the user’s task "
    "from provided valid candidates, improve encodings if needed, and output a Vega-Lite v5 spec plus a brief rationale. "
    "Use only provided column names; respect data types; keep spec minimal; return JSON matching the schema."
)


SCHEMA = {
    "type": "object",
    "properties": {
        "chart_type": {"type": "string"},
        "encodings": {"type": "object"},
        "vegalite_spec": {"type": "object"},
        "rationale": {"type": "string"}
    },
    "required": ["chart_type", "encodings", "vegalite_spec", "rationale"]
}




def call_gemini(task: str, profile: Dict[str, Any], candidates: Any) -> VizPlan | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    if genai is None or types is None:
        return None

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    timeout_text = os.getenv("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
    try:
        timeout_seconds = float(timeout_text)
        if timeout_seconds <= 0:
            return None
    except ValueError:
        return None

    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"JSON schema (strict):\n{json.dumps(SCHEMA)}\n\n"
        f"TASK:\n{task}\n\n"
        f"PROFILE:\n{json.dumps(profile)}\n\n"
        f"CANDIDATES:\n{json.dumps(candidates)}\n\n"
        "Return ONLY JSON that matches the schema."
    )
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000)
            ),
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VizPlan,
            ),
        )
        response_text = getattr(response, "text", None)
        if not response_text or not response_text.strip():
            return None
        return VizPlan.model_validate_json(response_text)
    except Exception:
        return None