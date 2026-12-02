# ADR 0003: JATS XML Contract for Equations, Tables, and Non-Academic Documents

- **Status:** Proposed
- **Date:** 2026-12-01
- **Affected Repositories:** `lanl/litkit` (`src/litkit/ingest/ingest.py`, `src/litkit/retrieval/`), `lanl/text-fetch` (`src/text_fetch/corpus.py`, `src/text_fetch/data/tei2jats.xsl`), `lanl/chatty`

## Context

`litkit` uses JATS/NXML inside tar archives as its canonical ingestion format. This design originated with PubMed Central Open Access (PMC OA) articles and works well for streaming HPC builds, checkpointing, and deduplication.

Reviewing `lanl/litkit`'s `src/litkit/ingest/ingest.py` (`parse_jats()`) shows two gaps as the stack expands to **physics papers** and **policy documents**:

1. **Equations and tables are currently dropped during JATS parsing:**
   `parse_jats()` only selects `<body>//<p>` elements while explicitly excluding ancestors `<ref-list>`, `<table-wrap>`, `<fig>`, and `<caption>`:
   - Display equations represented as `<disp-formula><tex-math>...</tex-math></disp-formula>` directly under `<sec>` (standard JATS) are **silently ignored**.
   - Policy and scientific tables inside `<table-wrap>` (and figure captions inside `<caption>`) are **silently ignored**, even though key numeric thresholds, requirements, and experimental parameters frequently live in tables.
2. **Stage-1 retrieval assumes academic abstracts:**
   `litkit` Stage 1 embeds `title + abstract` with `allenai/specter2_base` (trained on scientific paper titles and abstracts) and shortlists `top_papers` (default 500 in `chatty`). For small personal collections (<500 documents), Stage 1 passes every document through anyway; for larger collections of non-academic policy PDFs that lack abstracts (relying on a 100-word opening excerpt), SPECTER2 shortlisting can miss relevant documents whose key topic appears later in the document.

## Decision

### 1. Formalize the `text-fetch` → `litkit` JATS contract
Keep JATS XML as the single interchange format across PMC OA, local Markdown/TXT, `fast`+OCR PDFs, `Granite-Docling` PDFs, and optional GROBID PDFs, with the following standardized elements:

- **Document identity:** `<article-id pub-id-type="publisher-id" specific-use="corpus-source">relative/path.pdf</article-id>` for local files (alongside `pmid`/`pmcid` when present).
- **Physical page tracking:** Wrap page content in `<sec sec-type="page" id="page-N"><label>N</label>...</sec>` so `litkit` records `chunks.page` and `chatty` cites `relative/path.pdf, p. N`.
- **Title & summary:**
  - `<article-title>` from document heading/title metadata (falling back to filename stem).
  - `<abstract>` from labeled abstract when present; otherwise `<abstract abstract-type="excerpt">` built from substantive opening prose or section headings (suitable for policy PDFs).
- **Equations:**
  - Inline math: `<inline-formula><tex-math>$...$</tex-math></inline-formula>` inside `<p>`.
  - Display math: `<disp-formula><tex-math>$$...$$</tex-math></disp-formula>` inside `<sec>` (or `<p>`).
- **Tables:**
  - Standard `<table-wrap>` containing either JATS `<table>` cells or a clean linearized text/Markdown representation inside `<table-wrap>` / `<alternatives>` with optional `<caption>`.

### 2. Update `litkit`'s `parse_jats()` to index equations and tables
Update `parse_jats()` in `litkit/src/litkit/ingest/ingest.py` to:
- Walk body content in document order for `<p>`, `<disp-formula>`, and `<table-wrap>` (while continuing to skip `<ref-list>`).
- Extract `<tex-math>` text from `<disp-formula>` and `<inline-formula>` cleanly (preserving LaTeX delimiters so both the chunk embedder and the downstream LLM see readable math).
- Linearize `<table-wrap>` rows/headers (e.g., Markdown pipe rows or `Header: Value` lines) into indexable body text associated with its enclosing `<sec sec-type="page">` physical page number.
- **HPC / PMC OA scale guardrails (ADR 0005):** Implement extraction in a single-pass `lxml` traversal (zero per-article XPath overhead), keep existing SQLite shard-merge and `.npz` segment formats unchanged, and make `<table-wrap>` indexing configurable and size-bounded (enabled by default for local `chatty index` corpora, opt-in or capped for 3.4M-article PMC OA cluster builds so supplementary tables do not unexpectedly multiply FAISS memory or GPU build time).
- Make table/formula inclusion backward-compatible with existing PMC OA archives (existing `.nxml` files continue to parse cleanly; existing indices remain readable without migration).

### 3. Handle non-academic / policy collections cleanly in Stage 1
- **Short-term (zero breaking change):** When a workspace contains fewer than `top_papers` documents (true for most laptop collections), ensure Stage 1 trivially includes all documents without dropping policy PDFs due to weak abstract similarity.
- **Medium-term:** Make the Stage-1 strategy configurable per workspace (e.g., `stage1_mode = "specter2" | "mpnet" | "none"` stored in SQLite workspace metadata) so large non-academic policy corpora can search chunks directly or shortlist with a general-domain embedder without breaking PMC OA workflows.

## Consequences

### Positive
- Physics equations (LaTeX) and policy document tables become searchable and retrievable with exact physical PDF page citations.
- PMC OA, GROBID, `Granite-Docling`, and `fast`+OCR all share one clean, testable XML contract.
- Existing SQLite/FAISS workspaces remain backward-compatible.

### Trade-offs & Follow-Up Work
- Adding tables and formulas increases chunk counts slightly on dense documents; chunk packing (`pack_paragraphs`) should keep small display equations attached to their surrounding explanatory paragraph rather than isolating them into tiny standalone chunks.
- Requires coordinated unit/integration tests across `text-fetch` (JATS emission) and `litkit` (`parse_jats` extraction + physical page attribution).
