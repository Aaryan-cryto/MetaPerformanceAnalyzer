"""Dataset loaders (CSV, JSON/JSONL, Parquet, Excel) with validation and fingerprinting.

Loaders are registered by format name so new formats can be added without touching callers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from mpa.engine.types import DatasetError

Loader = Callable[[Path], pd.DataFrame]

_EXT_TO_FORMAT = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".xlsx": "excel",
}

# Magic-byte signatures used to reject files whose content does not match their extension.
_MAGIC = {"parquet": b"PAR1", "excel": b"PK\x03\x04"}


def _check_header(path: Path, sep: str) -> None:
    """pandas silently renames duplicate headers ('a', 'a.1'); reject them explicitly instead."""
    import csv

    with path.open(newline="", encoding="utf-8-sig") as fh:
        header = next(csv.reader(fh, delimiter=sep), [])
    dupes = sorted({h for h in header if header.count(h) > 1})
    if dupes:
        raise DatasetError(f"Dataset has duplicate column names: {dupes[:10]}")


def _read_csv(path: Path) -> pd.DataFrame:
    _check_header(path, ",")
    return pd.read_csv(path)


def _read_tsv(path: Path) -> pd.DataFrame:
    _check_header(path, "\t")
    return pd.read_csv(path, sep="\t")


def _read_json(path: Path) -> pd.DataFrame:
    return pd.read_json(path)


def _read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, engine="openpyxl")


LOADERS: dict[str, Loader] = {
    "csv": _read_csv,
    "tsv": _read_tsv,
    "json": _read_json,
    "jsonl": _read_jsonl,
    "parquet": _read_parquet,
    "excel": _read_excel,
}


def register_loader(fmt: str, loader: Loader, extensions: list[str]) -> None:
    LOADERS[fmt] = loader
    for ext in extensions:
        _EXT_TO_FORMAT[ext.lower()] = fmt


def supported_extensions() -> list[str]:
    return sorted(_EXT_TO_FORMAT)


def detect_format(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext not in _EXT_TO_FORMAT:
        raise DatasetError(f"Unsupported file type '{ext}'. Supported: {', '.join(supported_extensions())}")
    return _EXT_TO_FORMAT[ext]


def validate_content(path: Path, fmt: str) -> None:
    """Check that file bytes plausibly match the declared format (no executing/parsing yet)."""
    if not path.exists():
        raise DatasetError(f"File not found: {path.name}")
    if path.stat().st_size == 0:
        raise DatasetError("File is empty.")
    with path.open("rb") as fh:
        head = fh.read(4096)
    magic = _MAGIC.get(fmt)
    if magic is not None:
        if not head.startswith(magic):
            raise DatasetError(f"File content does not look like {fmt} (bad signature).")
        return
    # Text formats: must be decodable as UTF-8 (allowing a BOM) and contain no NUL bytes.
    if b"\x00" in head:
        raise DatasetError("File appears to be binary, not text.")
    try:
        head.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        # Could be a multi-byte char cut at the 4096 boundary; retry without the last 3 bytes.
        try:
            head[:-3].decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DatasetError("File is not valid UTF-8 text.") from exc


def load_table(path: str | Path, fmt: str | None = None) -> pd.DataFrame:
    """Load a tabular file into a DataFrame, raising ``DatasetError`` with a clear message on failure."""
    p = Path(path)
    fmt = fmt or detect_format(p)
    if fmt not in LOADERS:
        raise DatasetError(f"No loader registered for format '{fmt}'.")
    validate_content(p, fmt)
    try:
        df = LOADERS[fmt](p)
    except DatasetError:
        raise
    except Exception as exc:  # parser errors vary by backend; normalise them
        raise DatasetError(f"Could not parse {p.name} as {fmt}: {exc}") from exc
    if not isinstance(df, pd.DataFrame):
        raise DatasetError(f"{p.name} did not produce a table.")
    if df.shape[1] == 0:
        raise DatasetError("Dataset has no columns.")
    if df.shape[0] == 0:
        raise DatasetError("Dataset has no rows.")
    df.columns = [str(c) for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise DatasetError("Dataset has duplicate column names.")
    return df


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def frame_fingerprint(df: pd.DataFrame) -> str:
    """Content hash of a DataFrame independent of file format (column names, dtypes, values)."""
    h = hashlib.sha256()
    h.update("|".join(f"{c}:{t}" for c, t in zip(df.columns, df.dtypes.astype(str), strict=True)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()
