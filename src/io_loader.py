from __future__ import annotations
import io
import http.client
import ipaddress
import os
import pandas as pd
import socket
import ssl
from urllib.parse import urlsplit
from typing import Optional


SUPPORTED_EXTS = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet", ".xml"}
DEFAULT_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 10.0


class DatasetIngestionError(ValueError):
    """User-facing dataset loading error."""



def _ext(path: str) -> str:
    return os.path.splitext(path.lower())[1]


def _validate_dataframe(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise DatasetIngestionError(
            f"{source} must contain a table; worksheet selections must return one worksheet."
        )
    if df.shape[1] == 0:
        raise DatasetIngestionError(f"{source} has no usable columns.")
    unnamed_columns = [
        str(column).strip()
        for column in df.columns
        if str(column).strip() == "" or str(column).lower().startswith("unnamed:")
    ]
    if unnamed_columns and len(unnamed_columns) == len(df.columns):
        raise DatasetIngestionError(f"{source} has no usable columns.")
    if df.shape[0] == 0:
        raise DatasetIngestionError(f"{source} has no usable rows.")
    return df


def _require_data(data: bytes, source: str) -> bytes:
    if not data or not data.strip():
        raise DatasetIngestionError(f"{source} is empty.")
    return data


def load_from_bytes(name: str, data: bytes, sheet: Optional[str] = None) -> pd.DataFrame:
    ext = _ext(name)
    if ext not in SUPPORTED_EXTS:
        raise DatasetIngestionError(
            f"Unsupported file type '{ext or '(none)'}. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTS))}."
        )

    source = name or "The uploaded file"
    data = _require_data(data, source)
    bio = io.BytesIO(data)

    try:
        if ext in {".csv", ".tsv", ".txt"}:
            sep = "\t" if ext == ".tsv" else (None if ext == ".txt" else ",")
            if sep is None:
                df = pd.read_csv(
                    bio,
                    sep=None,
                    engine="python",
                    on_bad_lines="error",
                )
            else:
                df = pd.read_csv(bio, sep=sep, on_bad_lines="error")
        elif ext in {".xlsx", ".xls"}:
            try:
                if sheet:
                    df = pd.read_excel(bio, sheet_name=sheet)
                else:
                    df = pd.read_excel(bio, sheet_name=0)
            except ValueError as exc:
                if sheet:
                    raise DatasetIngestionError(
                        f"Excel worksheet '{sheet}' was not found."
                    ) from exc
                raise DatasetIngestionError(
                    "The Excel file has no readable worksheets."
                ) from exc
        elif ext == ".json":
            try:
                df = pd.read_json(bio, orient="records")
            except ValueError:
                bio.seek(0)
                df = pd.read_json(bio, lines=True)
        elif ext == ".parquet":
            df = pd.read_parquet(bio)
        else:
            bio.seek(0)
            df = pd.read_xml(bio)
    except DatasetIngestionError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise DatasetIngestionError(f"{source} contains no tabular data.") from exc
    except pd.errors.ParserError as exc:
        raise DatasetIngestionError(
            f"{source} is malformed; check its delimiter and row structure."
        ) from exc
    except ImportError as exc:
        raise DatasetIngestionError(
            f"A required reader for '{ext}' is not installed."
        ) from exc
    except (ValueError, OSError) as exc:
        raise DatasetIngestionError(
            f"{source} could not be parsed as a valid {ext.lstrip('.').upper()} file."
        ) from exc
    except Exception as exc:
        raise DatasetIngestionError(
            f"{source} could not be parsed as a valid {ext.lstrip('.').upper()} file."
        ) from exc

    return _validate_dataframe(df, source)


def url_ingestion_available() -> bool:
    enabled = os.getenv("DATAVIZ_ALLOW_URL_INGESTION", "").strip().lower() in {
        "1", "true", "yes", "on"
    }
    allowlist = os.getenv("DATAVIZ_ALLOWED_URL_HOSTS", "").strip()
    return enabled and bool(allowlist)


def _hostname_allowlist() -> set[str]:
    raw = os.getenv("DATAVIZ_ALLOWED_URL_HOSTS", "")
    return {item.strip().lower().rstrip(".") for item in raw.split(",") if item.strip()}


def _is_public_ip(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    return (
        ip.is_global
        and not ip.is_multicast
        and not ip.is_unspecified
        and not ip.is_reserved
    )


def validate_url(url: str) -> tuple[str, str, int, str]:
    if not url_ingestion_available():
        raise DatasetIngestionError(
            "URL ingestion is disabled. Enable it with an explicit "
            "DATAVIZ_ALLOWED_URL_HOSTS allowlist."
        )

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise DatasetIngestionError("Only HTTP and HTTPS URLs are allowed.")
    if not parsed.hostname:
        raise DatasetIngestionError("The URL must include a hostname.")
    if parsed.username or parsed.password:
        raise DatasetIngestionError("URLs containing credentials are not allowed.")

    hostname = parsed.hostname.lower().rstrip(".")
    allowlist = _hostname_allowlist()
    if hostname not in allowlist:
        raise DatasetIngestionError(
            f"Hostname '{hostname}' is not in the URL destination allowlist."
        )

    ext = _ext(parsed.path)
    if ext not in SUPPORTED_EXTS:
        raise DatasetIngestionError(
            "The URL must point to a supported data file type."
        )
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, hostname, port, ext


def _resolve_public_addresses(hostname: str, port: int) -> list[tuple[int, str]]:
    try:
        resolved = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise DatasetIngestionError("The URL hostname could not be resolved.") from exc

    addresses = []
    for family, _, _, _, sockaddr in resolved:
        address = sockaddr[0]
        if _is_public_ip(address):
            addresses.append((family, address))
    if not addresses:
        raise DatasetIngestionError(
            "The URL hostname resolved only to a private or non-public destination."
        )
    return list(dict.fromkeys(addresses))


def _download_url(
    url: str,
    *,
    timeout: float,
    max_bytes: int,
) -> bytes:
    scheme, hostname, port, _ = validate_url(url)
    parsed = urlsplit(url)
    addresses = _resolve_public_addresses(hostname, port)

    last_error = None
    for family, address in addresses:
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect((address, port))
            if scheme == "https":
                sock = ssl.create_default_context().wrap_socket(
                    sock,
                    server_hostname=hostname,
                )

            target = parsed.path or "/"
            if parsed.query:
                target = f"{target}?{parsed.query}"
            host_header = hostname if port in {80, 443} else f"{hostname}:{port}"
            request = (
                f"GET {target} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "User-Agent: Better-DataViz/1.0\r\n"
                "Accept-Encoding: identity\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(request)

            response = http.client.HTTPResponse(sock)
            response.begin()
            if 300 <= response.status < 400:
                response.close()
                sock.close()
                raise DatasetIngestionError(
                    "The URL returned a redirect; redirects are disabled."
                )
            if response.status >= 400:
                response.close()
                sock.close()
                raise DatasetIngestionError(
                    f"The URL returned HTTP status {response.status}."
                )

            content_length = response.getheader("Content-Length")
            if content_length:
                try:
                    if int(content_length) > max_bytes:
                        response.close()
                        sock.close()
                        raise DatasetIngestionError(
                            f"The download exceeds the {max_bytes // (1024 * 1024)} MB limit."
                        )
                except ValueError:
                    pass

            chunks = []
            total = 0
            while True:
                chunk = response.read(min(1024 * 1024, max_bytes - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    response.close()
                    sock.close()
                    raise DatasetIngestionError(
                        f"The download exceeds the {max_bytes // (1024 * 1024)} MB limit."
                    )
                chunks.append(chunk)
            response.close()
            sock.close()
            return b"".join(chunks)
        except DatasetIngestionError:
            raise
        except (socket.timeout, TimeoutError):
            last_error = "The URL download timed out."
            continue
        except (OSError, http.client.HTTPException):
            last_error = "The URL server could not be reached."
            continue
    raise DatasetIngestionError(last_error or "The URL server could not be reached.")




def load_from_url(
    url: str,
    sheet: Optional[str] = None,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> pd.DataFrame:
    if timeout <= 0:
        raise DatasetIngestionError("Download timeout must be greater than zero.")
    if max_bytes <= 0:
        raise DatasetIngestionError("Maximum download size must be greater than zero.")

    parsed = urlsplit(url)
    data = _download_url(url, timeout=timeout, max_bytes=max_bytes)
    name = parsed.path or "download"
    return load_from_bytes(name, data, sheet)