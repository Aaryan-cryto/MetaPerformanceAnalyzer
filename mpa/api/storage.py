"""Upload handling: size limits, extension allow-lists, no client-controlled paths, hashing."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from mpa.api.errors import ApiError

_CHUNK = 1 << 20
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]+")


@dataclass
class StoredUpload:
    path: Path
    original_filename: str
    extension: str
    size_bytes: int
    sha256: str


def sanitize_filename(name: str | None) -> str:
    base = Path(name or "upload").name  # strips any directory components / traversal
    base = _SAFE_NAME.sub("_", base).strip(" .") or "upload"
    return base[:200]


async def receive_upload(
    upload: UploadFile, allowed_ext: set[str], max_bytes: int, quarantine: Path
) -> StoredUpload:
    """Stream an upload to a quarantine file, enforcing extension and size limits."""
    original = sanitize_filename(upload.filename)
    ext = "".join(Path(original).suffixes[-1:]).lower()
    if ext not in allowed_ext:
        raise ApiError(
            415,
            "unsupported_media_type",
            f"File type '{ext or '(none)'}' is not allowed. Allowed: {', '.join(sorted(allowed_ext))}",
        )
    quarantine.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=quarantine, suffix=ext)
    h = hashlib.sha256()
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while chunk := await upload.read(_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise ApiError(
                        413, "payload_too_large", f"File exceeds the {max_bytes // 2**20} MiB limit."
                    )
                h.update(chunk)
                out.write(chunk)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    if size == 0:
        Path(tmp).unlink(missing_ok=True)
        raise ApiError(422, "empty_file", "Uploaded file is empty.")
    return StoredUpload(Path(tmp), original, ext, size, h.hexdigest())


def promote(stored: StoredUpload, dest: Path) -> Path:
    """Move a validated upload out of quarantine to its permanent, server-chosen location."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(stored.path), dest)
    return dest


def discard(stored: StoredUpload) -> None:
    stored.path.unlink(missing_ok=True)
