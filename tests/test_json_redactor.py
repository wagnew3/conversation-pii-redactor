"""Integration tests for recursive JSON folder and ZIP conversation redaction."""

import json
from pathlib import Path
import zipfile

from conversation_pii_redactor.detectors import CombinedDetector, PiiSpan
from conversation_pii_redactor.json_redactor import redact_folder, redact_zip


class _RegexStubDetector:
    name = "stub"

    def detect(self, text: str) -> list[PiiSpan]:
        spans: list[PiiSpan] = []
        for token, label in [
            ("Alice Johnson", "PERSON"),
            ("alice@example.com", "EMAIL_ADDRESS"),
            ("206-555-0199", "PHONE_NUMBER"),
        ]:
            idx = text.find(token)
            while idx != -1:
                spans.append(PiiSpan(idx, idx + len(token), label, 0.95, self.name))
                idx = text.find(token, idx + len(token))
        return spans


def test_redact_folder_preserves_structure_and_metadata(tmp_path: Path):
    in_dir = tmp_path / "downloaded"
    out_dir = tmp_path / "redacted"
    (in_dir / "chatgpt").mkdir(parents=True)
    convo = {
        "schema_version": "hb225.synthetic-transcript.v1",
        "source_platform": "chatgpt",
        "title": "Chat with Alice Johnson",
        "conversation_created_at": "2026-12-21T12:00:00Z",
        "messages": [
            {
                "order": 1,
                "role": "user",
                "text": "Hi, I am Alice Johnson (alice@example.com, 206-555-0199).",
                "created_at": "2026-12-21T12:00:00Z",
            },
            {
                "order": 2,
                "role": "assistant",
                "text": "Hello Alice Johnson!",
                "created_at": "2026-12-21T12:00:05Z",
            },
        ],
    }
    (in_dir / "chatgpt" / "chat_001.json").write_text(json.dumps(convo), encoding="utf-8")

    summary = redact_folder(in_dir, out_dir, CombinedDetector([_RegexStubDetector()]))
    assert summary["files_found"] == 1
    assert summary["files_processed"] == 1
    assert summary["errors"] == []

    out_convo = json.loads((out_dir / "chatgpt" / "chat_001.json").read_text(encoding="utf-8"))
    assert out_convo["title"] == "Chat with [PERSON]"
    assert out_convo["messages"][0]["text"] == "Hi, I am [PERSON] ([EMAIL_ADDRESS], [PHONE_NUMBER])."
    assert out_convo["messages"][1]["text"] == "Hello [PERSON]!"
    # Non-text metadata preserved
    assert out_convo["source_platform"] == "chatgpt"
    assert out_convo["messages"][0]["created_at"] == "2026-12-21T12:00:00Z"


def test_redact_zip_redacts_json_entries_and_preserves_readme(tmp_path: Path):
    in_zip = tmp_path / "export.zip"
    out_zip = tmp_path / "export_redacted.zip"
    with zipfile.ZipFile(in_zip, "w") as zf:
        zf.writestr("README.txt", "Exported archive")
        zf.writestr(
            "upload_metadata.json",
            json.dumps(
                {
                    "participant_full_name": "Alice Johnson",
                    "participant_email": "alice@example.com",
                    "schema_version": 1,
                }
            ),
        )

    summary = redact_zip(in_zip, out_zip, CombinedDetector([_RegexStubDetector()]))
    assert summary["files_found"] == 1
    assert summary["files_processed"] == 1
    assert summary["errors"] == []

    with zipfile.ZipFile(out_zip, "r") as zf:
        assert zf.read("README.txt").decode("utf-8") == "Exported archive"
        meta = json.loads(zf.read("upload_metadata.json").decode("utf-8"))
        assert meta["participant_full_name"] == "[PERSON]"
        assert meta["participant_email"] == "[EMAIL_ADDRESS]"
        assert meta["schema_version"] == 1
