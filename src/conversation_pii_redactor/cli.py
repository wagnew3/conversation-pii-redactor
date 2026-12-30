"""Command-line interface for redacting PII from downloaded conversation JSON folders or ZIPs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .detectors import CombinedDetector, Detector, PresidioDetector, PrivacyFilterDetector
from .json_redactor import redact_folder, redact_zip


def build_detector(
    *,
    engine: str,
    threshold: float,
    device: str,
    spacy_model: Optional[str],
    language: str,
    model_id: str,
) -> CombinedDetector:
    detectors: List[Detector] = []
    if engine in ("both", "presidio"):
        detectors.append(
            PresidioDetector(
                language=language,
                score_threshold=threshold,
                spacy_model=spacy_model,
            )
        )
    if engine in ("both", "privacy-filter"):
        detectors.append(
            PrivacyFilterDetector(
                model_id=model_id,
                score_threshold=threshold,
                device=device,
            )
        )
    return CombinedDetector(detectors)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="redact-conversations",
        description="Redact PII from downloaded JSON conversation folders or ZIP archives using Presidio and openai/privacy-filter.",
    )
    parser.add_argument("input_path", type=Path, help="Input folder containing JSON files, or a .zip archive.")
    parser.add_argument("output_path", type=Path, help="Output folder or .zip path for redacted conversations.")
    parser.add_argument(
        "--engine",
        choices=["both", "presidio", "privacy-filter"],
        default="both",
        help="Which PII detector(s) to run (default: both).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Minimum confidence score for PII detections (default: 0.35).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device for openai/privacy-filter: auto, cpu, mps, or cuda (default: auto).",
    )
    parser.add_argument(
        "--spacy-model",
        default=None,
        help="spaCy model name for Presidio (default: tries en_core_web_lg then en_core_web_sm).",
    )
    parser.add_argument("--language", default="en", help="Language code for Presidio (default: en).")
    parser.add_argument(
        "--model-id",
        default="openai/privacy-filter",
        help="Hugging Face model ID (default: openai/privacy-filter).",
    )
    parser.add_argument(
        "--redact-all-strings",
        action="store_true",
        help="Redact every string leaf in JSON files instead of only conversation text/title/participant keys.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to write a JSON summary report of redaction counts.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.input_path.exists():
        print(f"Error: input path does not exist: {args.input_path}", file=sys.stderr)
        return 2

    detector = build_detector(
        engine=args.engine,
        threshold=args.threshold,
        device=args.device,
        spacy_model=args.spacy_model,
        language=args.language,
        model_id=args.model_id,
    )

    if args.input_path.is_file() and args.input_path.suffix.lower() == ".zip":
        summary = redact_zip(
            args.input_path,
            args.output_path,
            detector,
            redact_all_strings=args.redact_all_strings,
        )
    elif args.input_path.is_dir():
        summary = redact_folder(
            args.input_path,
            args.output_path,
            detector,
            redact_all_strings=args.redact_all_strings,
        )
    else:
        print(f"Error: input_path must be a directory or .zip file: {args.input_path}", file=sys.stderr)
        return 2

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
