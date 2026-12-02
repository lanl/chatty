# ADR 0004: Single-Command Corpus Indexing and Diagnostics for Non-Developers

- **Status:** Proposed
- **Date:** 2026-12-01
- **Affected Repositories:** `lanl/chatty` (`src/chatty/cli.py`, `src/chatty/rag/models.py`, `src/chatty/diagnostics.py`, `docs/laptop-quickstart.md`)

## Context

The current laptop workflow documented in [docs/laptop-quickstart.md](../laptop-quickstart.md) requires users to run six commands across three separate CLIs and manually pass environment variables and low-level FAISS index flags:

```bash
workspace="$(chatty workspace --example)"
export LITKIT_WORKSPACE="$workspace"
export LITKIT_FORCE_DEVICE=cpu
chatty models --download
text-fetch corpus import "$workspace/example/documents" --out "$workspace/example/tars/sample.tar.gz"
litkit --build-only --faiss-writer --tar-dir "$workspace/example/tars" --papers-index flat --chunks-index flat
chatty doctor --retrieval
```

For non-developer users (physicists, policy analysts, domain researchers) who simply have a folder of PDFs on their laptop, this creates severe cognitive overhead:
- Having to understand three separate tool names (`text-fetch`, `litkit`, `chatty`) and intermediate tar archives (`sample.tar.gz`).
- Having to remember `LITKIT_WORKSPACE`, `--build-only --faiss-writer`, and FAISS index types (`flat` vs. `ivfpq`).
- Having no single command to see whether OCR, PDF/equation models, embedding models, indices, and LLM endpoints are ready.

## Decision

### 1. Add a high-level `chatty index` command for non-developers
Expose a single orchestration command in `chatty` that wraps `chatty models`, `text-fetch corpus import`, and `litkit` inside the configured workspace:

```bash
# Default: index a folder of PDFs/Markdown/TXT (auto-OCRs scanned pages)
chatty index ~/Documents/PolicyDocs

# Rich/scientific mode: use IBM Granite-Docling for equations, tables, and scans
chatty index ~/Documents/PhysicsPapers --rich

# Explicit overrides when needed
chatty index ~/Documents/Mixed --pdf-backend fast --ocr-engine tesseract
chatty index ~/Documents/NewPapers --update
```

Under the hood, `chatty index <source>`:
1. Resolves the workspace automatically from `~/.config/chatty/config.toml` / `CHATTY_RAG_WORKSPACE` (default `~/Chatty/workspace`)—no manual `export LITKIT_WORKSPACE` needed.
2. Checks required Hugging Face models (`SPECTER2`, `all-mpnet-base-v2`, plus `Granite-Docling` when `--rich` / `--pdf-backend docling` is used) and prompts/downloads any missing models into `<workspace>/hf_cache`.
3. Invokes `text-fetch corpus import` into `<workspace>/tars/` with fault-tolerant batch reporting.
4. Invokes `litkit` incremental index build, automatically choosing `flat` indices for laptop-sized corpora (<10,000 docs) and `ivfpq` for large corpora, and selecting the best safe local device (`mps`/`cuda`/`cpu` with automatic CPU fallback).
5. Prints a plain-English summary and next step:
   ```text
   Indexed 47 documents into ~/Chatty/workspace
     PDFs:    35 digital, 12 scanned (OCR), 0 failed
     Index:   47 documents, 1,284 searchable passages
   Next: run `chatty retrieve "<question>"` or `chatty chat`
   ```

### 2. Preserve standalone `text-fetch` and `litkit` CLIs
`chatty index` is a thin orchestrator, not a rewrite:
- `text-fetch` remains the standalone ingestion engine (used directly by power users, PMC OA mirrors, and HPC scripts).
- `litkit` remains the standalone indexing/retrieval engine (used directly by multi-node SLURM/HPC builds).
- `docs/ARCHITECTURE.md` scope should be updated to note that `chatty index` delegates conversion to `text-fetch` and indexing to `litkit` rather than duplicating their logic.

### 3. Extend `chatty models` and `chatty doctor` to cover ingestion
- **`chatty models`:** Add optional PDF/equation model management (`chatty models --download --with-pdf` or automatic download on `chatty index --rich`) using the existing integrity-verified Hugging Face cache in `src/chatty/rag/models.py`.
- **`chatty doctor`:** Add an **Ingestion Capabilities** section showing:
  - Available OCR engines (`Apple Vision: ready`, `Tesseract 5.x: ready`, or `missing`)
  - Scientific PDF/equation model (`ibm-granite/granite-docling-*: ready | not downloaded`)
  - Optional GROBID endpoint status (only if configured)
  - Embedding models (`SPECTER2`, `all-mpnet-base-v2`) and workspace index status
  - LLM endpoint connectivity

### 4. Simplify `docs/laptop-quickstart.md`
Rewrite the primary laptop quickstart around three commands:
1. Install the suite (one command for macOS/Linux/Windows, per ADR 0001).
2. `chatty index <your-folder>` (or `chatty index --example`).
3. `chatty retrieve "..."` / `chatty chat`.

Move low-level `text-fetch` + `litkit` commands into an "Advanced / Custom Pipelines" section.

## Consequences

### Positive
- Cuts non-developer onboarding from 6 multi-tool commands down to 2 intuitive commands (`chatty index`, `chatty chat`).
- Gives users a single diagnostic command (`chatty doctor`) to troubleshoot OCR, equation models, indices, and LLM endpoints.
- Keeps clean separation of concerns: conversion stays in `text-fetch`, vector indexing stays in `litkit`, orchestration and UI stay in `chatty`.

### Trade-offs & Follow-Up Work
- Adds a lightweight dependency on `text-fetch` (already installed together in the laptop suite; if `text-fetch` is absent in a base source install, `chatty index` prints a clear message explaining how to install it).
- Requires updating `ci/check_quickstart.py` and `release/verify.py` to test both `chatty index` and direct `text-fetch`/`litkit` usage.
