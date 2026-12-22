# Better-DataViz

Better-DataViz is a Streamlit application for uploading tabular datasets and generating basic exploratory visualizations. Its deterministic profile and candidate logic operate without an external AI service; Google Gemini is optional and is used only to select or refine a visualization plan.

## Implemented Features

- CSV, TSV, TXT, JSON, JSON Lines, `.xlsx`, `.xls`, Parquet, and XML ingestion
- First-worksheet loading for Excel uploads and explicit worksheet selection
- Dataset profiles containing row/column counts, dtypes, cardinality, missing percentages, and basic temporal/numeric flags
- Rule-based histogram, bar, scatter, and line chart candidates
- Vega-Lite rendering and downloadable specifications
- Visualization guardrails for unknown fields, temporal fields, categorical cardinality, and encoding consistency
- Optional Gemini-generated visualization plans with Pydantic validation
- JSON-safe handling of timestamps and missing values
- Allowlist-based, opt-in URL ingestion

## Technology Stack

- Python
- Streamlit
- pandas
- NumPy
- Altair and Vega-Lite
- Pydantic
- PyArrow
- Google Gen AI SDK
- pytest

## Project Structure

```text
streamlit_app.py       Streamlit application entry point
src/io_loader.py       File and URL ingestion
src/profiling.py       Basic dataset profiling
src/candidates.py      Rule-based visualization candidates
src/guardrails.py      Visualization validation and transformations
src/render.py          Vega-Lite rendering adapter
src/gemini_client.py   Optional Gemini integration
rules.py               Reserved visualization rules
schema.py              Reserved future Pydantic contracts
tests/                 Automated pytest suite
```

## Python and Installation

The implementation is tested with Python 3.13.

### Windows PowerShell

```powershell
cd C:\path\to\Better-DataViz
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS/Linux

```bash
cd /path/to/Better-DataViz
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment Configuration

Copy `.env.example` to `.env` for optional local configuration:

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

Supported variables:

- `GEMINI_API_KEY`: optional Gemini API key. Dataviz works without it.
- `GEMINI_MODEL`: configurable Gemini model name. Default: `gemini-2.5-pro`.
- `GEMINI_TIMEOUT_SECONDS`: API timeout in seconds. Default: `15`.
- `DATAVIZ_ALLOW_URL_INGESTION`: set to `true` to enable URL ingestion. Default: disabled.
- `DATAVIZ_ALLOWED_URL_HOSTS`: comma-separated exact hostnames allowed for URL ingestion. No hosts are allowed by default.

Never commit `.env` or real credentials.

## Running Dataviz

```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. URL ingestion remains disabled unless explicitly enabled with a hostname allowlist.

## Supported Dataset Formats

| Format | Extension |
|---|---|
| CSV | `.csv` |
| Tab-separated | `.tsv` |
| Text-delimited | `.txt` |
| JSON records or JSON Lines | `.json` |
| Excel 97-2003 | `.xls` |
| Excel modern | `.xlsx` |
| Parquet | `.parquet` |
| XML | `.xml` |

Malformed or empty datasets produce actionable errors. Missing values and duplicate records are retained rather than silently removed.

## URL Ingestion and Security

URL ingestion is opt-in and disabled by default. An enabled deployment must set `DATAVIZ_ALLOWED_URL_HOSTS` to exact public hostnames.

The implementation restricts HTTP/HTTPS protocols, rejects private and link-local destinations, disables redirects, applies timeout and download-size limits, and reads responses incrementally.

These application controls do not replace deployment-level network controls. DNS rebinding, resolver changes, proxy routing, and infrastructure egress configuration can still affect production SSRF risk. URL ingestion should remain disabled publicly unless the deployment environment has additional network restrictions.

## Tests

```bash
python -m pytest -q
```

Gemini tests use mocks and do not require API credentials or network access.

## Known Limitations

- Visualization candidates are currently first-column/rule-based rather than statistically ranked.
- Identifier-like fields such as `transaction_id` may be selected as visualization fields. Semantic identifier detection and identifier penalties are planned for Phases 2 and 3.
- Dataset profiling is limited to basic structural and type information.
- Advanced statistical discovery and automated machine learning are not implemented.
- Gemini failures fall back to the existing local candidate logic.
- URL ingestion protections require explicit configuration and deployment-level network restrictions.

## Planned Functionality

Comprehensive profiling, statistical relationship discovery, ranked visualization recommendations, data cleaning workflows, and optional automated modeling are future roadmap items rather than implemented features.
