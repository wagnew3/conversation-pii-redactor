"""Recursive JSON conversation folder and ZIP archive redactor."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import zipfile

from .detectors import CombinedDetector

DEFAULT_TEXT_KEYS: Set[str] = {
    "text",
    "content",
    "title",
    "source_title",
    "prompt",
    "response",
    "message",
    "body",
    "summary",
    "preview",
    "participant_full_name",
    "participant_email",
    "redaction_feedback",
    "feedback",
}


def redact_json_value(
    value: Any,
    detector: CombinedDetector,
    *,
    text_keys: Set[str] = DEFAULT_TEXT_KEYS,
    redact_all_strings: bool = False,
    stats: Optional[Counter] = None,
    _current_key: Optional[str] = None,
) -> Any:
    """Recursively redact PII in conversation JSON structures while preserving metadata."""
    if isinstance(value, dict):
        return {
            k: redact_json_value(
                v,
                detector,
                text_keys=text_keys,
                redact_all_strings=redact_all_strings,
                stats=stats,
                _current_key=k,
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            redact_json_value(
                item,
                detector,
                text_keys=text_keys,
                redact_all_strings=redact_all_strings,
                stats=stats,
                _current_key=_current_key,
            )
            for item in value
        ]
    if isinstance(value, str) and value.strip():
        should_redact = redact_all_strings or (_current_key in text_keys) or (_current_key == "parts")
        if should_redact:
            redacted, records = detector.redact(value)
            if stats is not None:
                for rec in records:
                    stats[rec["entity_type"]] += 1
                    stats[f"source:{rec['source']}"] += 1
            return redacted
    return value


def redact_folder(
    input_dir: Path,
    output_dir: Path,
    detector: CombinedDetector,
    *,
    redact_all_strings: bool = False,
    text_keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Recursively redact all `.json` files in `input_dir`, writing mirrored output to `output_dir`."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    keys = set(text_keys) if text_keys is not None else set(DEFAULT_TEXT_KEYS)
    json_files = sorted(p for p in input_dir.rglob("*.json") if p.is_file())
    stats: Counter = Counter()
    errors: List[Dict[str, str]] = []
    processed = 0

    for src_path in json_files:
        rel = src_path.relative_to(input_dir)
        dst_path = output_dir / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload = json.loads(src_path.read_text(encoding="utf-8"))
            redacted_payload = redact_json_value(
                payload,
                detector,
                text_keys=keys,
                redact_all_strings=redact_all_strings,
                stats=stats,
            )
            dst_path.write_text(
                json.dumps(redacted_payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            processed += 1
        except Exception as exc:
            errors.append({"file": str(rel), "error": str(exc)})

    return {
        "input": str(input_dir),
        "output": str(output_dir),
        "files_found": len(json_files),
        "files_processed": processed,
        "errors": errors,
        "redaction_counts": dict(stats),
    }


def redact_zip(
    input_zip: Path,
    output_zip: Path,
    detector: CombinedDetector,
    *,
    redact_all_strings: bool = False,
    text_keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Redact all `.json` entries inside a downloaded `.zip` archive and write `output_zip`."""
    input_zip = Path(input_zip)
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    keys = set(text_keys) if text_keys is not None else set(DEFAULT_TEXT_KEYS)
    stats: Counter = Counter()
    errors: List[Dict[str, str]] = []
    processed = 0
    json_count = 0

    with zipfile.ZipFile(input_zip, "r") as zin, zipfile.ZipFile(
        output_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            raw = zin.read(info.filename)
            if info.filename.lower().endswith(".json") and not info.is_dir():
                json_count += 1
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    redacted_payload = redact_json_value(
                        payload,
                        detector,
                        text_keys=keys,
                        redact_all_strings=redact_all_strings,
                        stats=stats,
                    )
                    out_bytes = (
                        json.dumps(redacted_payload, indent=2, ensure_ascii=False) + "\n"
                    ).encode("utf-8")
                    zout.writestr(info.filename, out_bytes)
                    processed += 1
                except Exception as exc:
                    errors.append({"file": info.filename, "error": str(exc)})
                    zout.writestr(info.filename, raw)
            else:
                zout.writestr(info.filename, raw)

    return {
        "input": str(input_zip),
        "output": str(output_zip),
        "files_found": json_count,
        "files_processed": processed,
        "errors": errors,
        "redaction_counts": dict(stats),
    }
