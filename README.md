# Multi-Model AI Chat Backend (Week 2 Mini-Lab)

## Overview
An interactive command-line chat backend supporting explicit provider selection (`openai` or `gemini`), bounded per-session conversation history (maximum 5 turns), input validation, normalized response envelopes, hypothetical token cost estimation, and an offline `mock` mode alongside an optional single-provider live hook.

## Folder Structure (`week-02/`)
- `chat_backend.py`: Interactive CLI chat loop, provider selector, prompt validator, bounded `Conversation` class, credential inspector, hypothetical cost estimator, and async stream generator.
- `week2_exercises.py`: Executable demonstrations for Independent Implementation Sequence Steps 1–8.
- `evaluation.csv`: Test and evidence record (`T01`–`T03`) for recording actual execution results.
- `README.md`: Setup, execution commands, execution mode details, and known limitations.
- `.gitignore`: Excludes `.env`, virtual environments, `__pycache__/`, model caches, and private data.

## Setup & Execution Commands
- **Dependencies:** Python 3.10+ standard library only (`os`, `sys`, `time`, `asyncio`, `dataclasses`, `json`, `typing`). No external packages or API keys are required for `mock` mode.
- **Execution Mode:** `mock` (offline deterministic simulation; zero network calls or exposed credentials).

Run the interactive command-line chat:
```bash
python chat_backend.py
```

Run the 8 independent implementation exercises and boundary tests:
```bash
python week2_exercises.py
```

## Optional Live Single-Provider Mode
If an approved provider key is available in your local environment (never committed to Git):
```bash
export GEMINI_API_KEY="your-approved-key"
```
Inspect configuration locally via `inspect_credentials("gemini", mode="live")` before enabling one provider and a supported model from your account documentation.

## Known Limitations
1. **Character-Based Token Approximation:** `estimate_usage()` estimates token counts using a `len(text) // 4` heuristic and explicitly hypothetical example rates rather than a model-specific BPE tokenizer.
2. **In-Memory Session Storage:** `Conversation` objects store up to 5 turns in RAM for the active process and do not persist across CLI restarts.
