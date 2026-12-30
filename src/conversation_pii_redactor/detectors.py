"""PII detectors powered by Microsoft Presidio and Hugging Face openai/privacy-filter."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, List, Optional, Protocol, Sequence, Tuple


@dataclass(frozen=True)
class PiiSpan:
    """A single detected PII character span in a string."""

    start: int
    end: int
    entity_type: str
    score: float
    source: str


class Detector(Protocol):
    """Protocol implemented by PII span detectors."""

    name: str

    def detect(self, text: str) -> List[PiiSpan]:
        ...


def normalize_entity_label(label: str) -> str:
    """Normalize BIO tags or mixed-case entity labels into uppercase tag names."""
    cleaned = re.sub(r"^(?:B|I)-", "", str(label or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned).strip("_").upper()
    return cleaned or "PII"


def merge_spans(spans: Iterable[PiiSpan]) -> List[PiiSpan]:
    """Sort and merge overlapping PII spans, preferring wider then higher-scoring spans."""
    ordered = sorted(
        (s for s in spans if s.end > s.start),
        key=lambda s: (s.start, -(s.end - s.start), -s.score),
    )
    merged: List[PiiSpan] = []
    for span in ordered:
        if not merged:
            merged.append(span)
            continue
        prev = merged[-1]
        if span.start < prev.end:
            new_end = max(prev.end, span.end)
            # Keep the label of the higher-scoring or wider span; track combined source.
            best = span if (span.end - span.start, span.score) > (prev.end - prev.start, prev.score) else prev
            sources = "+".join(sorted(set(prev.source.split("+") + span.source.split("+"))))
            merged[-1] = PiiSpan(
                start=prev.start,
                end=new_end,
                entity_type=best.entity_type,
                score=max(prev.score, span.score),
                source=sources,
            )
        else:
            merged.append(span)
    return merged


def redact_text(text: str, spans: Sequence[PiiSpan]) -> Tuple[str, List[dict]]:
    """Replace merged PII spans in text with `[ENTITY_TYPE]` placeholders."""
    if not text or not spans:
        return text, []
    merged = merge_spans(spans)
    parts: List[str] = []
    records: List[dict] = []
    cursor = 0
    for span in merged:
        if span.start < cursor or span.end > len(text):
            continue
        parts.append(text[cursor:span.start])
        placeholder = f"[{normalize_entity_label(span.entity_type)}]"
        parts.append(placeholder)
        records.append(
            {
                "entity_type": normalize_entity_label(span.entity_type),
                "placeholder": placeholder,
                "start": span.start,
                "end": span.end,
                "score": round(float(span.score), 4),
                "source": span.source,
            }
        )
        cursor = span.end
    parts.append(text[cursor:])
    return "".join(parts), records


class PresidioDetector:
    """Microsoft Presidio PII detector with lazy model initialization."""

    name = "presidio"

    def __init__(
        self,
        language: str = "en",
        score_threshold: float = 0.35,
        spacy_model: Optional[str] = None,
        entities: Optional[List[str]] = None,
    ) -> None:
        self.language = language
        self.score_threshold = score_threshold
        self.spacy_model = spacy_model
        self.entities = entities
        self._analyzer = None

    def _ensure_analyzer(self):
        if self._analyzer is not None:
            return self._analyzer
        import spacy
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        candidates = [self.spacy_model] if self.spacy_model else ["en_core_web_lg", "en_core_web_sm"]
        chosen = None
        for model_name in candidates:
            if model_name and spacy.util.is_package(model_name):
                chosen = model_name
                break
        if not chosen:
            raise RuntimeError(
                "No spaCy English model found for Presidio. Install one with:\n"
                "  python -m spacy download en_core_web_sm"
            )
        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": self.language, "model_name": chosen}],
            }
        )
        self._analyzer = AnalyzerEngine(
            nlp_engine=provider.create_engine(),
            supported_languages=[self.language],
        )
        return self._analyzer

    def detect(self, text: str) -> List[PiiSpan]:
        if not text or not text.strip():
            return []
        analyzer = self._ensure_analyzer()
        results = analyzer.analyze(
            text=text,
            language=self.language,
            entities=self.entities,
            score_threshold=self.score_threshold,
        )
        return [
            PiiSpan(
                start=int(r.start),
                end=int(r.end),
                entity_type=normalize_entity_label(r.entity_type),
                score=float(r.score),
                source=self.name,
            )
            for r in results
            if r.end > r.start
        ]


def _resolve_device(device: str) -> int | str:
    if device != "auto":
        if device == "cpu":
            return -1
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return -1


class PrivacyFilterDetector:
    """Hugging Face openai/privacy-filter token-classification PII detector."""

    name = "privacy-filter"

    def __init__(
        self,
        model_id: str = "openai/privacy-filter",
        score_threshold: float = 0.35,
        device: str = "auto",
        chunk_chars: int = 24000,
        chunk_overlap: int = 200,
    ) -> None:
        self.model_id = model_id
        self.score_threshold = score_threshold
        self.device = device
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap
        self._pipe = None

    def _ensure_pipeline(self):
        if self._pipe is not None:
            return self._pipe
        from transformers import pipeline

        self._pipe = pipeline(
            task="token-classification",
            model=self.model_id,
            aggregation_strategy="simple",
            device=_resolve_device(self.device),
        )
        return self._pipe

    def _iter_chunks(self, text: str) -> Iterable[Tuple[int, str]]:
        if len(text) <= self.chunk_chars:
            yield 0, text
            return
        step = max(1, self.chunk_chars - self.chunk_overlap)
        for offset in range(0, len(text), step):
            yield offset, text[offset : offset + self.chunk_chars]

    def detect(self, text: str) -> List[PiiSpan]:
        if not text or not text.strip():
            return []
        pipe = self._ensure_pipeline()
        spans: List[PiiSpan] = []
        for offset, chunk in self._iter_chunks(text):
            outputs = pipe(chunk)
            for item in outputs:
                raw_label = item.get("entity_group") or item.get("entity") or ""
                label = normalize_entity_label(raw_label)
                if label in {"", "O"}:
                    continue
                score = float(item.get("score", 1.0))
                if score < self.score_threshold:
                    continue
                start = item.get("start")
                end = item.get("end")
                if start is None or end is None:
                    continue
                s_idx, e_idx = int(start), int(end)
                while s_idx < e_idx and chunk[s_idx].isspace():
                    s_idx += 1
                while e_idx > s_idx and chunk[e_idx - 1].isspace():
                    e_idx -= 1
                if e_idx <= s_idx:
                    continue
                spans.append(
                    PiiSpan(
                        start=offset + s_idx,
                        end=offset + e_idx,
                        entity_type=label,
                        score=score,
                        source=self.name,
                    )
                )
        return spans


class CombinedDetector:
    """Runs Presidio and/or openai/privacy-filter and merges overlapping spans."""

    def __init__(self, detectors: Sequence[Detector]) -> None:
        if not detectors:
            raise ValueError("At least one detector must be configured.")
        self.detectors = list(detectors)

    def detect(self, text: str) -> List[PiiSpan]:
        all_spans: List[PiiSpan] = []
        for detector in self.detectors:
            all_spans.extend(detector.detect(text))
        return merge_spans(all_spans)

    def redact(self, text: str) -> Tuple[str, List[dict]]:
        spans = self.detect(text)
        return redact_text(text, spans)
