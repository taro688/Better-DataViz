import io
import socket

import pandas as pd
import pytest

from src.io_loader import (
    DatasetIngestionError,
    _download_url,
    _resolve_public_addresses,
    load_from_bytes,
    load_from_url,
    validate_url,
)


@pytest.fixture
def url_allowlist(monkeypatch):
    monkeypatch.setenv("DATAVIZ_ALLOW_URL_INGESTION", "true")
    monkeypatch.setenv("DATAVIZ_ALLOWED_URL_HOSTS", "example.com")


def test_csv_loading_and_missing_values():
    df = load_from_bytes("data.csv", b"name,value\nA,1\nB,\nA,3\n")

    assert isinstance(df, pd.DataFrame)
    assert df["name"].tolist() == ["A", "B", "A"]
    assert df["value"].isna().sum() == 1


def test_tsv_loading():
    df = load_from_bytes("data.tsv", b"name\tvalue\nA\t1\nB\t2\n")

    assert df["name"].tolist() == ["A", "B"]


def test_txt_loading():
    df = load_from_bytes("data.txt", b"name,value\nA,1\n")

    assert df.shape == (1, 2)


def test_json_records_loading():
    df = load_from_bytes("data.json", b'[{"name":"A","value":1},{"name":"B","value":null}]')

    assert df["name"].tolist() == ["A", "B"]
    assert df["value"].isna().sum() == 1


def test_json_lines_loading():
    df = load_from_bytes(
        "data.json",
        b'{"name":"A","value":1}\n{"name":"B","value":2}\n',
    )

    assert df.shape == (2, 2)


def test_parquet_loading():
    buffer = io.BytesIO()
    pd.DataFrame({"name": ["A", "B"], "value": [1, None]}).to_parquet(buffer)

    df = load_from_bytes("data.parquet", buffer.getvalue())

    assert df["name"].tolist() == ["A", "B"]
    assert df["value"].isna().sum() == 1


def test_xml_loading():
    df = load_from_bytes(
        "data.xml",
        b"<root><row><name>A</name><value>1</value></row><row><name>B</name><value>2</value></row></root>",
    )

    assert df["name"].tolist() == ["A", "B"]


def test_excel_unspecified_sheet_loads_first_worksheet():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"first": [1, 2]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"second": [3, 4]}).to_excel(writer, sheet_name="Second", index=False)

    df = load_from_bytes("data.xlsx", buffer.getvalue())

    assert isinstance(df, pd.DataFrame)
    assert df.columns.tolist() == ["first"]


def test_excel_named_worksheet_selection():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"first": [1]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"second": [2]}).to_excel(writer, sheet_name="Second", index=False)

    df = load_from_bytes("data.xlsx", buffer.getvalue(), sheet="Second")

    assert df.columns.tolist() == ["second"]


def test_excel_missing_named_worksheet_returns_actionable_error():
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"first": [1]}).to_excel(writer, sheet_name="First", index=False)

    with pytest.raises(DatasetIngestionError, match="worksheet 'Missing' was not found"):
        load_from_bytes("data.xlsx", buffer.getvalue(), sheet="Missing")


def test_empty_file_returns_actionable_error():
    with pytest.raises(DatasetIngestionError, match="empty"):
        load_from_bytes("data.csv", b"")


def test_malformed_csv_returns_actionable_error():
    with pytest.raises(DatasetIngestionError, match="malformed"):
        load_from_bytes("data.csv", b'a,b\n1,"unterminated\n')


def test_malformed_json_returns_actionable_error():
    with pytest.raises(DatasetIngestionError, match="valid JSON"):
        load_from_bytes("data.json", b"not valid json")


def test_file_without_rows_is_rejected():
    with pytest.raises(DatasetIngestionError, match="no usable rows"):
        load_from_bytes("data.csv", b"name,value\n")


def test_file_without_columns_is_rejected():
    with pytest.raises(DatasetIngestionError, match="no usable columns"):
        load_from_bytes("data.csv", b",\n")


def test_duplicate_records_and_missing_values_are_preserved():
    df = load_from_bytes("data.csv", b"name,value\nA,1\nA,1\nB,\n")

    assert df.shape[0] == 3
    assert df.duplicated().sum() == 1
    assert df["value"].isna().sum() == 1


def test_unsupported_extension_returns_actionable_error():
    with pytest.raises(DatasetIngestionError, match="Unsupported file type"):
        load_from_bytes("data.docx", b"hello")


def test_url_ingestion_disabled_by_default(monkeypatch):
    monkeypatch.delenv("DATAVIZ_ALLOW_URL_INGESTION", raising=False)
    monkeypatch.delenv("DATAVIZ_ALLOWED_URL_HOSTS", raising=False)

    with pytest.raises(DatasetIngestionError, match="disabled"):
        validate_url("https://example.com/data.csv")


def test_url_rejects_non_http_protocol(url_allowlist):
    with pytest.raises(DatasetIngestionError, match="HTTP and HTTPS"):
        validate_url("ftp://example.com/data.csv")


def test_url_rejects_disallowed_hostname(url_allowlist):
    with pytest.raises(DatasetIngestionError, match="not in the URL destination allowlist"):
        validate_url("https://evil.example/data.csv")


def test_url_rejects_credentials(url_allowlist):
    with pytest.raises(DatasetIngestionError, match="credentials"):
        validate_url("https://user:password@example.com/data.csv")


def test_private_destination_is_rejected(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
        ],
    )

    with pytest.raises(DatasetIngestionError, match="private or non-public"):
        _resolve_public_addresses("example.com", 443)


def test_link_local_destination_is_rejected(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.1.1", 80)),
        ],
    )

    with pytest.raises(DatasetIngestionError, match="private or non-public"):
        _resolve_public_addresses("example.com", 80)


def test_ipv6_private_destination_is_rejected(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 443, 0, 0)),
        ],
    )

    with pytest.raises(DatasetIngestionError, match="private or non-public"):
        _resolve_public_addresses("example.com", 443)


class _FakeSocket:
    def __init__(self):
        self.timeout = None

    def settimeout(self, timeout):
        self.timeout = timeout

    def connect(self, address):
        return None

    def sendall(self, request):
        return None

    def close(self):
        return None


class _FakeResponse:
    status = 200

    def __init__(self, sock):
        self.headers = {"Content-Length": "20"}
        self.payload = b"name,value\nA,1\n"

    def begin(self):
        return None

    def getheader(self, name):
        return self.headers.get(name)

    def read(self, size):
        payload = self.payload
        self.payload = b""
        return payload

    def close(self):
        return None


def test_download_timeout(monkeypatch, url_allowlist):
    monkeypatch.setattr(
        "src.io_loader._resolve_public_addresses",
        lambda *args, **kwargs: [(socket.AF_INET, "93.184.216.34")],
    )

    class TimeoutSocket(_FakeSocket):
        def connect(self, address):
            raise socket.timeout("timed out")

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: TimeoutSocket())

    with pytest.raises(DatasetIngestionError, match="timed out"):
        _download_url("http://example.com/data.csv", timeout=0.01, max_bytes=100)


def test_download_limit(monkeypatch, url_allowlist):
    monkeypatch.setattr(
        "src.io_loader._resolve_public_addresses",
        lambda *args, **kwargs: [(socket.AF_INET, "93.184.216.34")],
    )
    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: _FakeSocket())

    class OversizedResponse(_FakeResponse):
        def getheader(self, name):
            return "100"

    monkeypatch.setattr("src.io_loader.http.client.HTTPResponse", OversizedResponse)

    with pytest.raises(DatasetIngestionError, match="exceeds"):
        _download_url("http://example.com/data.csv", timeout=1, max_bytes=10)


def test_download_redirect_is_rejected(monkeypatch, url_allowlist):
    monkeypatch.setattr(
        "src.io_loader._resolve_public_addresses",
        lambda *args, **kwargs: [(socket.AF_INET, "93.184.216.34")],
    )
    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: _FakeSocket())

    class RedirectResponse(_FakeResponse):
        status = 302

    monkeypatch.setattr("src.io_loader.http.client.HTTPResponse", RedirectResponse)

    with pytest.raises(DatasetIngestionError, match="redirect"):
        _download_url("http://example.com/data.csv", timeout=1, max_bytes=100)


def test_load_from_url_timeout_argument(monkeypatch, url_allowlist):
    monkeypatch.setattr(
        "src.io_loader._download_url",
        lambda url, timeout, max_bytes: (_ for _ in ()).throw(
            DatasetIngestionError("The URL download timed out.")
        ),
    )

    with pytest.raises(DatasetIngestionError, match="timed out"):
        load_from_url(
            "https://example.com/data.csv",
            timeout=0.01,
            max_bytes=100,
        )


def test_load_from_url_returns_dataframe(monkeypatch, url_allowlist):
    monkeypatch.setattr(
        "src.io_loader._download_url",
        lambda url, timeout, max_bytes: b"name,value\nA,1\n",
    )

    df = load_from_url(
        "https://example.com/data.csv",
        timeout=1,
        max_bytes=100,
    )

    assert isinstance(df, pd.DataFrame)
    assert df["name"].tolist() == ["A"]
