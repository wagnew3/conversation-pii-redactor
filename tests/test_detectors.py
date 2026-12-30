"""Unit tests for span merging, text redaction, and detector wrappers."""

from conversation_pii_redactor.detectors import (
    CombinedDetector,
    PiiSpan,
    PresidioDetector,
    PrivacyFilterDetector,
    merge_spans,
    redact_text,
)


class _StubDetector:
    def __init__(self, name: str, spans: list[PiiSpan]) -> None:
        self.name = name
        self._spans = spans

    def detect(self, text: str) -> list[PiiSpan]:
        return list(self._spans)


def test_merge_spans_combines_overlapping_detections():
    spans = [
        PiiSpan(start=11, end=22, entity_type="PERSON", score=0.85, source="presidio"),
        PiiSpan(start=11, end=22, entity_type="NAME", score=0.92, source="privacy-filter"),
        PiiSpan(start=35, end=52, entity_type="EMAIL_ADDRESS", score=0.95, source="presidio"),
    ]
    merged = merge_spans(spans)
    assert len(merged) == 2
    assert merged[0].source == "presidio+privacy-filter"
    assert merged[0].entity_type == "NAME"
    assert merged[1].entity_type == "EMAIL_ADDRESS"


def test_combined_detector_redacts_union_of_both_engines():
    text = "My name is Alice Smith and email is alice@example.com."
    d1 = _StubDetector("presidio", [PiiSpan(36, 53, "EMAIL_ADDRESS", 0.99, "presidio")])
    d2 = _StubDetector("privacy-filter", [PiiSpan(11, 22, "PERSON", 0.91, "privacy-filter")])
    combined = CombinedDetector([d1, d2])
    redacted, records = combined.redact(text)
    assert redacted == "My name is [PERSON] and email is [EMAIL_ADDRESS]."
    assert len(records) == 2


def test_privacy_filter_detector_normalizes_bio_labels_and_thresholds():
    detector = PrivacyFilterDetector(score_threshold=0.5)
    detector._pipe = lambda chunk: [
        {"entity_group": "B-PERSON", "score": 0.94, "start": 0, "end": 5},
        {"entity_group": "O", "score": 0.99, "start": 6, "end": 10},
        {"entity_group": "EMAIL", "score": 0.20, "start": 11, "end": 20},
    ]
    spans = detector.detect("Alice said a@b.co")
    assert len(spans) == 1
    assert spans[0].entity_type == "PERSON"
    assert spans[0].source == "privacy-filter"


def test_redact_text_handles_empty_and_no_spans():
    assert redact_text("hello", []) == ("hello", [])
    assert redact_text("", [PiiSpan(0, 1, "PERSON", 0.9, "presidio")]) == ("", [])


def test_presidio_detector_clear_error_when_spacy_model_missing(monkeypatch):
    import spacy

    monkeypatch.setattr(spacy.util, "is_package", lambda name: False)
    det = PresidioDetector(spacy_model="nonexistent_model")
    try:
        det.detect("Alice Smith")
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "en_core_web_sm" in str(exc)
