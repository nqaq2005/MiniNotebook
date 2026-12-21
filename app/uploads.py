"""Uploaded PDF validation, content-addressed storage, and reference-counted rollback."""

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, UploadFile

from src.config import settings
from src.ingestion.pipeline import sanitize_local_paper_id

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_upload_file_lock = threading.Lock()
_upload_records: Dict[Path, Dict[str, Any]] = {}


def _file_sha256_matches(path: Path, expected_size: int, expected_digest: str) -> bool:
    if not path.exists() or not path.is_file():
        return False
    if path.stat().st_size != expected_size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest() == expected_digest


def _save_uploaded_pdf(file: UploadFile, raw_pdf_dir: Optional[Path] = None) -> tuple[Path, bool]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File size exceeds the maximum limit of 50MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file format (missing %PDF- header).")

    digest = hashlib.sha256(content).hexdigest()
    target_dir = raw_pdf_dir or settings.raw_pdf_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    base_stem = sanitize_local_paper_id(Path(file.filename).stem)
    with _upload_file_lock:
        save_path = target_dir / f"{base_stem}.pdf"
        if save_path.exists():
            if _file_sha256_matches(save_path, len(content), digest):
                rec = _upload_records.setdefault(save_path, {"refs": 0, "created_new": False, "committed": True})
                rec["refs"] += 1
                return save_path, False
            save_path = target_dir / f"{base_stem}_{digest[:6]}.pdf"
            if save_path.exists():
                if _file_sha256_matches(save_path, len(content), digest):
                    rec = _upload_records.setdefault(save_path, {"refs": 0, "created_new": False, "committed": True})
                    rec["refs"] += 1
                    return save_path, False
                idx = 1
                while True:
                    cand = target_dir / f"{base_stem}_{digest[:6]}_{idx}.pdf"
                    if not cand.exists():
                        save_path = cand
                        break
                    if _file_sha256_matches(cand, len(content), digest):
                        rec = _upload_records.setdefault(cand, {"refs": 0, "created_new": False, "committed": True})
                        rec["refs"] += 1
                        return cand, False
                    idx += 1
        save_path.write_bytes(content)
        _upload_records[save_path] = {"refs": 1, "created_new": True, "committed": False}
        return save_path, True


def _commit_upload_ref(save_path: Path) -> None:
    with _upload_file_lock:
        rec = _upload_records.get(save_path)
        if rec is None:
            return
        rec["committed"] = True
        rec["refs"] = max(0, int(rec.get("refs", 0)) - 1)
        if rec["refs"] == 0:
            _upload_records.pop(save_path, None)


def _rollback_uploaded_pdf(save_path: Path, _created_new: bool = False) -> None:
    with _upload_file_lock:
        rec = _upload_records.get(save_path)
        if rec is None:
            return
        rem = max(0, int(rec.get("refs", 0)) - 1)
        rec["refs"] = rem
        if rem > 0:
            return
        should_unlink = bool(rec.get("created_new") and not rec.get("committed"))
        _upload_records.pop(save_path, None)
        if should_unlink and save_path.exists():
            try:
                save_path.unlink()
            except OSError as exc:
                logger.warning("Failed to unlink rolled-back upload '%s': %s", save_path, exc)
