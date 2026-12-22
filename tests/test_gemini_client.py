from types import SimpleNamespace

import pytest

import src.gemini_client as gemini_client


class _FakeTypes:
    class HttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class GenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs


class _FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class _FakeClient:
    def __init__(self, models):
        self.models = models


@pytest.fixture
def fake_sdk(monkeypatch):
    models = _FakeModels()
    fake_genai = SimpleNamespace(
        Client=lambda **kwargs: _FakeClient(models),
    )
    monkeypatch.setattr(gemini_client, "genai", fake_genai)
    monkeypatch.setattr(gemini_client, "types", _FakeTypes)
    return models


def test_missing_api_key_returns_none(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert gemini_client.call_gemini("task", {}, []) is None


def test_missing_sdk_returns_none(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gemini_client, "genai", None)

    assert gemini_client.call_gemini("task", {}, []) is None


def test_valid_response_is_validated_and_returns_vizplan(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    fake_sdk.response = SimpleNamespace(text="""{
        "chart_type": "bar",
        "encodings": {"x": "category", "y": "value"},
        "vegalite_spec": {"mark": "bar", "encoding": {}},
        "rationale": "The bar chart compares category totals."
    }""")

    plan = gemini_client.call_gemini(
        "Compare categories",
        {"n_rows": 2, "columns": []},
        [{"chart_type": "bar", "encodings": {"x": "category", "y": "value"}}],
    )

    assert isinstance(plan, gemini_client.VizPlan)
    assert plan.chart_type == "bar"
    assert fake_sdk.calls[0]["model"] == "gemini-test-model"
    assert fake_sdk.calls[0]["config"].kwargs["response_mime_type"] == "application/json"
    assert fake_sdk.calls[0]["config"].kwargs["response_schema"] is gemini_client.VizPlan


def test_api_failure_returns_none(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_sdk.error = TimeoutError("request timed out")

    assert gemini_client.call_gemini("task", {}, []) is None


def test_empty_response_returns_none(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_sdk.response = SimpleNamespace(text="")

    assert gemini_client.call_gemini("task", {}, []) is None


def test_invalid_json_returns_none(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_sdk.response = SimpleNamespace(text="{not valid json")

    assert gemini_client.call_gemini("task", {}, []) is None


def test_invalid_pydantic_response_returns_none(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_sdk.response = SimpleNamespace(text="""{
        "chart_type": "bar",
        "encodings": {},
        "vegalite_spec": {},
        "rationale": "short"
    }""")

    assert gemini_client.call_gemini("task", {}, []) is None


def test_invalid_timeout_config_returns_none(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "not-a-number")

    assert gemini_client.call_gemini("task", {}, []) is None


def test_zero_timeout_returns_none(monkeypatch, fake_sdk):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "0")

    assert gemini_client.call_gemini("task", {}, []) is None
