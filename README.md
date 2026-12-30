# Conversation PII Redactor

Redact personally identifiable information (PII) from downloaded JSON conversation folders (or `.zip` exports) using **both**:
1. **[Microsoft Presidio](https://microsoft.github.io/presidio/)** (`presidio-analyzer` + spaCy NER/regex recognizers)
2. **[OpenAI `privacy-filter`](https://huggingface.co/openai/privacy-filter)** (Hugging Face `token-classification` model)

Overlapping detections from both engines are merged into a single clean `[ENTITY_TYPE]` placeholder pass while preserving conversation metadata (`role`, `order`, `created_at`, `source_platform`, `schema_version`, etc.).

## Installation

```bash
# 1. Clone and install (or install directly via pip + git)
git clone https://github.com/<YOUR_ORG_OR_USER>/conversation-pii-redactor.git
cd conversation-pii-redactor
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Download the English spaCy model required by Presidio
python -m spacy download en_core_web_sm
```

Direct `pip` install from GitHub:

```bash
pip install "git+https://github.com/<YOUR_ORG_OR_USER>/conversation-pii-redactor.git"
python -m spacy download en_core_web_sm
```

> **Note on `openai/privacy-filter`:** The first run downloads `openai/privacy-filter` from Hugging Face Hub (`transformers`). If the model is gated or you hit Hub rate limits, run `huggingface-cli login` first.

## Usage

### Redact a downloaded folder of conversation JSONs

```bash
redact-conversations ./downloaded_chats ./redacted_chats
```

### Redact a downloaded `.zip` archive directly

```bash
redact-conversations ./participant_export.zip ./participant_export_redacted.zip
```

### Useful options

```bash
# Save a summary report of entity counts by detector
redact-conversations ./downloaded_chats ./redacted_chats --report ./redaction_report.json

# Run only Presidio or only openai/privacy-filter
redact-conversations ./downloaded_chats ./redacted_chats --engine presidio
redact-conversations ./downloaded_chats ./redacted_chats --engine privacy-filter

# Redact every string value in arbitrary JSON files (not just message/title keys)
redact-conversations ./downloaded_chats ./redacted_chats --redact-all-strings

# Force CPU or Apple Silicon MPS
redact-conversations ./downloaded_chats ./redacted_chats --device cpu
```

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -v
```
