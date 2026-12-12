# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2026-12-12

### Added

- Laptop suite 2026.12.6 ships this release, with the changes in 0.8.0, which no released suite contained. The suite also publishes requirements files for installing it into an existing CPython 3.14 on Linux x86_64 and arm64, such as a container image's Python; see "Existing Python 3.14 on Linux" in the README.
- The offline wheelhouse carries tiktoken's `o200k_base` and `cl100k_base` vocabularies, so chat on an air-gapped install counts tokens with tiktoken instead of estimating. `scripts/build-wheelhouse.sh` downloads them from `openaipublic.blob.core.windows.net`, or warns if it can't, and `scripts/install-offline.sh` installs them in `.venv/share/chatty/tiktoken`. `chatty` reads vocabularies from `share/chatty/tiktoken` in its Python environment unless `TIKTOKEN_CACHE_DIR` is set, so other installations, such as a container image's virtual environment, can be seeded the same way. `DATA_GYM_CACHE_DIR` also takes precedence. `chatty ask`, extractive answers and the MCP `ask` tool still estimate when `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` or the HPC profile's `offline = true` is set. [Offline install](README.md#offline-air-gapped-hpc)

### Changed

- tiktoken 0.5.1 or later is required, up from 0.5.

### Fixed

- Without network access, Chatty tries to download each of tiktoken's vocabularies once per process instead of at every token count. tiktoken waits on that download with no time limit, so behind a firewall that drops packets, each count in chat, conversation compression and RAG passage budgets could take minutes. Now only the first count with each vocabulary can.
- When tiktoken can't load its vocabulary, `chatty ask` and extractive answers again size their prompts at about one token per byte. Since 0.8.0, without network access they used about four characters per token unless `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` or the HPC profile's `offline = true` was set, which could overflow a small model context. A passage or question containing a special token's text, such as `<|endoftext|>`, is now counted with tiktoken as ordinary text rather than at four characters per token.
- When tiktoken isn't installed or can't load its vocabulary, chat with RAG sizes its passages and the conversation at about one token per byte, as `chatty ask` does, and truncates a passage to that many bytes. It used about four characters per token, which undercounts numbers and tables two to three times and CJK text four to six times, and could overflow a small model's context. A byte count runs about four times high for English prose, so fewer passages fit, and a long conversation can leave room for none. For exact counts, install the vocabularies in advance, in `share/chatty/tiktoken` as described above or in a folder named by `TIKTOKEN_CACHE_DIR`. Chat with RAG, and the token savings shown before conversation compression, now count a special token's text, such as `<|endoftext|>`, with tiktoken as ordinary text.
- Streamed chat replies now ask the endpoint for its token count with `stream_options.include_usage`. The status bar then shows the endpoint's count when streaming too, and chat RAG's passage budget can use it. The budget takes the smaller of the endpoint's count and Chatty's own, because the endpoint's count also includes the last turn's passages and any reasoning tokens. Without tiktoken's vocabulary, Chatty's own count is in bytes, so a long conversation left no room for passages much sooner than with the vocabulary. In a simulated conversation in English, this happened after about a fifth as many exchanges. With the endpoint's count, it lasts about as long as with the vocabulary, and regenerating a reply keeps that count. If an endpoint fails the request with 400 or 422, Chatty sends it once more without the option. If that succeeds, Chatty stops asking for the count until it restarts. A reply without a count, or undoing a compression, now clears the previous count rather than keeping one that no longer matches the history.
- When retrieval finds passages but none fit in the context window the conversation leaves, the chat shows this where the sources would be. It suggests compressing the conversation (Ctrl+J) or starting a new one (Ctrl+N). Before, the reply came without passages and without a notice.

## [0.8.0] - 2026-12-12

### Added

- RAG on Python 3.13 and 3.14. The `rag` extra installs NumPy 2 and FAISS 1.9 or later there; Python 3.12 keeps NumPy 1 and FAISS 1.8. The locked LitKit 0.6.0 and text-fetch 0.6.0 install on the same Pythons.
- `chatty corpus create NAME --from-folder DIR` builds a searchable named corpus from a local folder. An incomplete import names the sources that failed and prints a command to retry them.
- `chatty census` sweeps every exact-match passage for a term into a resumable, verified JSONL ledger and reports coverage and recall against a known list. Inclusion criteria you supply are passed to passage screening and kept in the checkpoint.
- Exact retrieval reports `total_matches` and `next_offset`, so the CLI and MCP can page through every match. Semantic and hybrid searches label their results as ranked shortlists.
- `chatty context` and the MCP context tool open cited passages and physical pages directly. A page handle paired with an ordinal from a different page reports where the ordinal belongs.
- The agent guide lists the exit status and recovery action for every structured CLI error in Chatty, text-fetch and LitKit.
- Agent benchmark results grouped by workflow, led by a three-model comparison of Gemma 4, GPT-OSS 20B and Glimmer and a 72-trial study of the released laptop installer. Historical pilots are listed separately. [Benchmark index](benchmarks/README.md)
- `chatty mcp --allow-ask` serves an `ask` tool that runs `chatty ask`, with `extractive` for verified source excerpts. It sends retrieved passages to Chatty's configured chat endpoint, so it is off by default and the desktop extension doesn't include it. The agent guide describes `chatty ask` and its report.

### Changed

- **Breaking:** `confirmation_required` now exits 8 instead of 2, so that each structured error code exits with the same status in Chatty, text-fetch and LitKit. Among structured errors, exit 2 now means only that the arguments need correcting. A refusal to delete a managed corpus whose directory resolves outside `corpora_dir` now reports `corrupt_corpus` instead of `invalid_argument`, still with exit 1. Scripts that branch on the old numbers should read `error.code` from the JSON error, or use the table in the agent guide (`chatty skill`). The bundled text-fetch and LitKit move to the same table.
- **Breaking:** `chatty doctor` exits with the suite's status for each failure: 10 (`auth_required`) instead of 2 for an authentication failure, 11 (`network_error`) instead of 3 for a connection, TLS or unexpected failure, and 12 (`endpoint_incompatible`, a new status) instead of 4 when the test request to `/chat/completions` returns 404 or another HTTP error. Exits 0 and 1 are unchanged. Scripts that check doctor's exit status or the `exit_code` in its `--json` report need the new numbers.
- Piped CLI JSON is compact. `corpus create`, `corpus status` and passage context return smaller responses by default: pass `--provenance` for the document manifest and its page mappings, and `--abstract` for the parent paper's abstract. The MCP read tools take the same options.
- Model calls no longer stop after an implicit 60 seconds. They wait for the model to finish or for the caller to cancel. Set `timeout_s` or `CHATTY_TIMEOUT` to bound unattended jobs, or `chatty mcp --timeout` to bound MCP `ask`. A request without a reasoning effort lets the endpoint choose its default, and an explicit setting is forwarded for streaming and non-streaming calls.
- A question that names a local file reads that file's passages within the retrieval and model budgets, and the report records which passages reached the model.

### Fixed

- Citation checks verify table cells and equivalent units against their row and column headers. Repairing a cited answer keeps its verified claims and unresolved parts.
- Without network access, chat with RAG and conversation compression no longer fail when tiktoken has not cached its vocabulary. They estimate and truncate at about four characters per token instead.

## [0.7.0] - 2026-12-09

### Added

- `chatty ask` answers one question with numbered citations and verifies quotations locally. With `--extractive`, it returns source sentences or labeled table cells, checks relevance with the model, and reports verified answers and missing parts separately for multipart questions.
- `chatty verify` checks table row and column labels and measurement conditions. Its citation context identifies indexed references for the matched passage.
- Newly created named corpora include an `AGENTS.md` with a search command for that corpus. The laptop quickstart walks through an offline passage, an extractive answer and indexing your own folder.
- Laptop evaluations of cited answers, evidence coverage and optional MCP retrieval with Gemma 4 and GPT-OSS. [Methods and aggregate results](benchmarks/series/2026-12-08-laptop-followups/)

### Changed

- When retrieved passages exceed the character or model context budget, Chatty reserves space for complete lower-ranked passages and keeps citation handles with the selected text.

### Fixed

- Extractive report selection includes the leading retrieved passage in its preview. After indexing a named corpus, the suggested search and chat commands use that corpus.
- On Windows, the laptop suite installer's `-Uninstall` and `-Clean` wait up to 90 seconds for Chatty programs running from the files they remove, such as the search worker, to exit, and otherwise stop without changing anything. First shipped in laptop suite 2026.12.4.

## [0.6.0] - 2026-12-04

### Added

- Build a literature corpus from a topic or from seed papers. `chatty corpus create NAME --topic "..."` or `--seed PMCID` collects papers with text-fetch from the `--sources` given (default `europepmc`), following references and citations with `--expand` and `--depth`, within a `--max-papers` budget (default 25). `--dry-run` previews the selection and `--yes` downloads and indexes it. `chatty corpus add` collects more papers into an existing corpus, and `chatty corpus index` indexes the documents in a corpus's `sources` folder.
- Follow citations inside a corpus. `chatty refs` lists the references of a paper, passage or physical page, and `--missing --fetch` collects the ones the corpus lacks. `chatty cited-by` finds the papers that cite a paper, with their citing passages, and `chatty corpus graph` exports the citation graph page by page as JSON or CSV.
- `chatty verify` checks a quotation, and a claimed value and unit, at its cited location. `--claims FILE` checks a JSONL file of claims. An unsupported claim exits 7 (`claim_not_supported` in the `--json` report).
- Save a passage's `evidence_handle` with a citation. After a later index, `context` and `paper` check it against the stored passage and return `stale_handle` when the text changed, with a replacement when the passage moved.
- `chatty retrieve --queries FILE` runs a JSONL batch of queries. The first hybrid or semantic search starts a private local worker that keeps the embedding models loaded for later searches of the same corpus. Set `CHATTY_RETRIEVAL_SERVICE=0` to run each command in a fresh process instead.
- `chatty index --background` returns as soon as the imported text can be searched exactly, and hybrid retrieval uses exact matches until the vectors are built. `chatty corpus status` reports exact, semantic and hybrid readiness and vector progress. `chatty index --ocr force` re-reads scans with an unreliable text layer.
- `chatty corpus create NAME --example` installs a prepared index of public-domain Los Alamos history excerpts, so a first search works offline.
- `chatty mcp` serves Chatty to desktop MCP clients such as Claude Desktop over stdio. `--corpus` limits which corpora it can see, `--timeout` limits each call (default 120 seconds), and `--allow-writes` exposes corpus creation, collection, indexing and deletion. `integrations/chatty.mcpb` is a desktop extension with the read-only tools. Install the `mcp` extra.
- SLURM builds. With `executor = "slurm"` in `~/.config/chatty/hpc.toml` (a site default can go in `/etc/chatty/hpc.toml`, and `CHATTY_HPC_CONFIG` names a profile that overrides both), `chatty index` and confirmed collections run as single-node jobs in a Charliecloud image, using node-local scratch and local safetensors weights only. `chatty index --dry-run` previews the job and `chatty job status` reports its progress.
- `chatty skill` prints the agent guide for the installed version, and `--out PATH` writes it to a file. Named corpora record their mode. Existing corpora default to `research`, and `chatty skill --mode research` prints the research guidance.
- `chatty corpus list --only NAME` lists only the named corpora.
- With `--json`, errors include suggested remedies. An invalid argument exits 2 with `invalid_argument`, and an unknown corpus, paper or passage exits 3 with close matches.

### Changed

- Local `chatty index` builds include extracted table headers and cells by default, so a table value can be retrieved with its source page. Rebuild an index to add the tables it left out.
- `chatty index --example` builds its index from public-domain Los Alamos history excerpts, including OCR of a scanned history. `chatty workspace --example` copies them into `example/los-alamos` instead of `example/documents`.
- On Apple Silicon, indexing embeds eight passages at a time.
- Source installs pin text-fetch 0.5.0 and LitKit 0.5.0.

### Fixed

- `chatty doctor` checks that the passage tables can be read before reporting retrieval ready.
- On Windows, a query against a corpus with its own model cache releases the model files when it finishes, and piped JSON output stays readable on non-UTF-8 code pages.
- The chat UI ignores a context-window response that arrives after it starts shutting down.
- On a Linux NFS home directory, the laptop suite installer's lifecycle commands take an exclusive lock, so two clients can't install, upgrade or uninstall at once.

## [0.5.0] - 2026-12-03

### Added

- `chatty index FOLDER` (or `chatty index --example`) indexes a document folder with one command. It prepares the local models, imports the documents with text-fetch and builds the active workspace with LitKit. `--update` appends new documents offline, and `--rich` converts scientific PDFs with Granite-Docling. Install the `index` extra to use it from a checkout. `chatty doctor` reports whether OCR, the embedding models and the scientific PDF model are ready.
- Named corpora: `chatty corpus list|create|attach|status|delete`, and `--corpus` on `chat`, `index`, `retrieve`, `search papers`, `context`, `paper`, `doctor` and `workspace`. `attach --read-only` uses an index built elsewhere, such as on a cluster.
- Structured retrieval for scripts and agents: `search papers`, `retrieve`, `context` and `paper` with `--json`, citation handles and fixed exit codes. The wheel bundles an agent `SKILL.md`.
- The laptop suite supports glibc-based Linux x86_64 and arm64 workstations with a per-user installer, CPU-only PyTorch and the same lifecycle commands as macOS. First shipped in laptop suite 2026.12.2.

### Changed

- `chatty retrieve` combines semantic search with exact matches inside the shortlisted papers by default, so a query can return different passages than in 0.4.8. Pass `--mode semantic` for the previous behavior. New options: `--mode`, `--section`, `--limit` and `--max-chars`.
- Models now live in one shared cache, `~/.cache/chatty-suite/hf_cache`, unless `HF_HOME` is set. A workspace indexed by an earlier release keeps using its own `hf_cache` folder until the shared cache exists, so upgrading doesn't download the models again.
- On Linux and macOS, the laptop suite installer uses the standard XDG layout (`~/.local/bin` and `~/.local/share/chatty-suite`) and migrates installs from `~/Library/Application Support/ChattySuite`. It prunes older runtimes, adds `--status`, `--clean` and `--uninstall`, leaves unrelated shell startup files alone, checks for Rosetta and free disk space first, and is distributed from a pinned Git revision. On Windows, `-Status`, `-Clean` and `-Uninstall` do the same, and older runtimes are pruned too. First released for macOS and Windows in laptop suite 2026.12.1 (prerelease).

## [0.4.8] - 2026-11-30

- The laptop quickstart imports a folder of Markdown, TXT and searchable PDFs before building the two-stage index. It includes a mixed-format example and retrieves a short instruction from the second page of a manual.
- Local passage citations in `chatty retrieve`, chat context and the citation panel include the corpus-relative filename and physical PDF page when available. Rebuild older indexes from their source archives to populate these fields.

## [0.4.7] - 2026-11-25

### Changed

- Multi-query paper searches reuse the LitKit models and indexes across query variants.
- Server-requested retry delays longer than 60 seconds now return an error immediately.

### Fixed

- Paper searches use the selected model's reported context window, including on the first query and after a model switch. A question that changes the subject starts a fresh paper search.
- Switching or reopening sessions preserves conversation history and citation numbering. Regenerating an answer keeps citations consistent.
- The chat UI preserves literal text in messages, search results, citations, and dialogs.
- Chatty honors the documented configuration aliases and reports where settings came from.
- The air-gapped wheelhouse includes base Chatty and its hash-locked dependencies.

## [0.4.5] - 2026-01-24

### Added

**Phase 1: Query Expansion with Domain Synonyms**
- New `REWRITE_PROMPT_WITH_EXPANSION` prompt for improved retrieval recall
- Expands common acronyms with full forms (HIV → HIV human immunodeficiency virus)
- Adds domain synonyms for medical/scientific terms
- Keeps expanded queries under 200 words to avoid noise
- Example: "HIV treatments" → "HIV human immunodeficiency virus treatments therapies antiretroviral medications ART"

**Phase 2: LLM Reranking (opt-in)**
- `_rerank_chunks()` method uses LLM to score chunks 1-5 for relevance
- Batch scoring: all chunks scored in single LLM call for efficiency
- `_parse_rerank_scores()` handles JSON array parsing with fallback
- Graceful fallback to original retrieval order on LLM error
- Expected precision improvement: +20-30%
- Latency: +1 LLM call when enabled

**Phase 3: Multi-Query Retrieval (opt-in)**
- `generate_query_variants()` creates diverse search queries
- `_multi_query_retrieve()` runs retrieval for original + N variants
- `_deduplicate_by_chunk_id()` unions results, keeps highest score per chunk
- `MULTI_QUERY_PROMPT` generates N query variants via LLM
- Expected recall improvement: +20-30%
- Latency: +1 LLM call + 2-3x retrieval when enabled

**New Config Options**
- `rag_expand_synonyms` — Enable/disable synonym expansion (default: `true`)
- `rag_rerank` — Enable LLM reranking (default: `false`, opt-in)
- `rag_rerank_top_n` — Chunks to keep after reranking (default: `10`)
- `rag_multi_query` — Enable multi-query retrieval (default: `false`, opt-in)
- `rag_multi_query_count` — Number of query variants (default: `3`)
- Environment variables: `CHATTY_RAG_EXPAND_SYNONYMS`, `CHATTY_RAG_RERANK`, `CHATTY_RAG_RERANK_TOP_N`, `CHATTY_RAG_MULTI_QUERY`, `CHATTY_RAG_MULTI_QUERY_COUNT`

**QueryRewriter Enhancements**
- `expand_synonyms` parameter in `QueryRewriter.__init__()`
- `generate_query_variants()` method for multi-query retrieval
- `_parse_query_variants()` parses LLM JSON response
- Selects appropriate prompt template based on setting

### Changed

- `LitkitProvider.__init__()` accepts `expand_synonyms`, `rerank`, `rerank_top_n`, `multi_query`, `multi_query_count` parameters
- `LitkitProvider.augment()` integrates reranking after retrieval
- `LitkitProvider.augment()` integrates multi-query before reranking
- RAG factory passes all new config options to provider
- ~30 new tests for reranking and multi-query functionality

### Performance Impact (Expected)

| Feature | Recall | Precision | Latency | Default |
|---------|--------|-----------|---------|---------|
| Synonyms | +10-20% | Neutral | Minimal | ON |
| Reranking | Neutral | +20-30% | +1 LLM call | OFF |
| Multi-query | +20-30% | -5% | 2-3x | OFF |

### Developer Notes

- 87 rewriter tests (was 70)
- 66 litkit_provider tests (was 40)
- All phases complete: synonym expansion, LLM reranking, multi-query retrieval
- Each feature can be enabled independently
- Pre-commit hooks pass

---

## [0.4.4] - 2026-01-24

### Added

**RAG Metadata in Transcripts**
- User messages in transcript JSONL now include RAG metadata:
  - `query_mode` — Classification (NEW_TOPIC, FOLLOWUP, REFERENCE)
  - `rewritten_query` — Expanded query if rewritten
  - `retrieval_time_s` — Time spent on retrieval
  - `chunk_count` — Number of chunks retrieved
- `log_message()` accepts optional `rag_metadata` parameter
- User message logging moved from app.py to workers.py (after RAG augment)

**Improved Query Rewriting Prompt**
- Enhanced `REWRITE_PROMPT` with critical rules for better domain term handling
- Preserves domain-specific terms, acronyms, and scientific terminology
- Prevents invention of constraints (dates, authors, exclusions) not mentioned
- Only expands abbreviations when context unambiguously provides full form

**Query Mode Classification**
- `classify_mode()` method classifies queries into three modes:
  - `NEW_TOPIC` — Fresh question with no prior context needed
  - `FOLLOWUP` — Follow-up about the current discussion topic
  - `REFERENCE` — Reference to a specific cited paper/source
- Pattern-based detection for each mode type
- Mode logged for debugging and stored in `RAGMetadata.query_mode`

**Structured Rewrite Output**
- `RewriteResult` dataclass with fields:
  - `rewritten_query` — The expanded query for retrieval
  - `original_query` — User's original input
  - `mode` — Query intent classification
  - `was_rewritten` — False if fell back to original
  - `entities` — Extracted entities (for logging)
- `rewrite_structured()` method returns `RewriteResult`
- Original `rewrite()` method preserved for backward compatibility
- `RAGMetadata.query_mode` field added

**New Exports**
- `RewriteResult`, `MODE_NEW_TOPIC`, `MODE_FOLLOWUP`, `MODE_REFERENCE` exported from `chatty.rag`

### Changed

- `LitkitProvider.augment()` now uses `rewrite_structured()` internally
- Query mode always classified, even when rewriting is skipped
- 12 new tests for mode classification and structured output

### Developer Notes

- 625 total tests (was 623)
- Phase 3 (shortlist reuse) deferred to v0.4.5
- Phase 5 (lexical boost config) deferred — litkit API in flux
- Pre-commit hooks pass

---

## [0.4.1] - 2026-01-22

### Added

**Citations Display**
- `RAGSource` dataclass for structured source information (title, PMID, PMCID, snippet, full_text, score)
- `CitationsWidget` for bibliography-style display after RAG-augmented responses
- **Expandable citations** — Click to reveal full chunk text
- Collapsible sections for long source lists (>5 sources)
- Retrieval time displayed in citations header
- Citation title format: `[N] PMID:xxx | Paper Title` (PMID first for visibility)

**Progress Feedback**
- "Searching corpus..." status during RAG retrieval with spinner and elapsed timer
- Retrieval timing tracked and displayed

**RAG-Aware System Prompt**
- System prompt now instructs LLM to cite sources by bracketed number `[N]`
- Instructions for `[1, 3]` syntax when citing multiple sources
- Encourages citing ALL relevant chunks

**Chunk Deduplication**
- `LitkitProvider._deduplicate_chunks()` removes duplicate passages by text content
- Same passage won't appear twice even with different chunk IDs

### Changed

- `RAGMetadata` enhanced with `retrieval_time_s` and `chunk_count` fields
- `RAGMetadata.sources` now uses `list[RAGSource]` instead of `list[dict[str, str]]`
- `LitkitProvider._build_metadata()` now populates `RAGSource` objects with full text
- `workers.py` shows "Searching corpus..." status for RAG providers before "Thinking..."
- Citations widget mounted after assistant responses when RAG sources available
- `extract_cited_indices()` function parses citation numbers from LLM responses (for future use)

### Developer Notes

- 525 total tests (was 488)
- `CitationsWidget.from_metadata()` factory returns `None` for empty sources
- CSS styling in `app.tcss` for `.citations-container`, `.citations-header`, `.citation`
- All acceptance criteria for v0.4.1 met
- Pre-commit hooks pass

---

## [0.4.0] - 2026-01-21

### Added

**Core Litkit Integration (RAG)**
- `LitkitProvider` implementation for corpus-grounded responses
- Two-stage retrieval: paper shortlisting → chunk search
- Automatic context injection with source citations
- Token budget fitting to prevent context overflow

**New Config Options**
- `rag_workspace` — Path to litkit workspace (FAISS indices + SQLite DB)
- `rag_top_papers` — Number of papers to shortlist (default: 500, range: 1-5000)
- `rag_top_chunks` — Number of chunks to retrieve (default: 30, range: 1-100)
- Environment variables: `CHATTY_RAG_WORKSPACE`, `LITKIT_WORKSPACE`, `CHATTY_RAG_TOP_PAPERS`, `CHATTY_RAG_TOP_CHUNKS`

**New Files**
- `rag/litkit_provider.py` — LitkitProvider class with retrieval, token budget, and context formatting
- `tests/test_litkit_provider.py` — 32 tests for LitkitProvider

**Error Handling**
- Clear error messages for missing litkit, missing indices, missing database
- Graceful fallback to NullProvider if RAG initialization fails
- RAG errors displayed inline in chat with actionable hints

**New Dependencies**
- `litkit>=0.0.1` as optional dependency (`uv sync --extra litkit`)

### Changed

- RAG provider factory (`get_provider()`) now supports `"litkit"` option
- `ConfigurationError` added to `chatty.rag` exports
- App shows warning on startup if RAG provider fails to initialize (falls back to NullProvider)
- Updated `chatty.toml.example` with comprehensive RAG documentation

### Developer Notes

- 488 total tests (was 447)
- litkit retrieval runs in isolated subprocess via `subprocess.run(close_fds=True)` for Textual compatibility
- Token estimation uses tiktoken with character-based fallback
- All acceptance criteria for v0.4.0 met
- Pre-commit hooks pass

---

## [0.3.0] - 2026-01-20

### Added

**Context Compression (`Ctrl+J`)**
- LLM-based context compression to reduce token usage in long conversations
- `Ctrl+J` opens preview modal showing proposed summary before applying
- Preview displays token savings (e.g., "85,000 → 12,000 (save 86%)")
- Warning shown when code blocks detected that may be lost
- Cancel button focused by default (safer UX)
- User can cancel after seeing preview — never compresses automatically

**Undo Compression (`Ctrl+Y`)**
- `Ctrl+Y` restores pre-compression conversation state
- Single undo level (stores one pre-compression state)
- Undo state is session-specific (cleared on load/new session)

**New Files**
- `core/compression.py` — Compression utilities (build_compression_prompt, detect_code_blocks, estimate_tokens)
- `CompressionPreviewModal` in `modals.py` — Preview modal with summary, savings, and warning

**New Tests**
- `tests/test_compression.py` — 18 tests for compression utilities and integration
- 8 new tests in `tests/test_modals.py` for CompressionPreviewModal

### Changed

- Help modal (`F1`) now shows `^J Compress context` and `^Y Undo compression`
- `app.py` adds compression state tracking (`_pre_compression_state`, `_compression_available`, `_pending_summary`)

### Developer Notes

- Compression uses non-streaming LLM call (summary is short)
- Pre-compression state is in-memory only (lost on app exit)
- All acceptance criteria met
- Pre-commit hooks pass

---

## [0.2.15] - 2026-01-19

### Added

**Unsaved Session Warning**
- `UnsavedChangesModal` warns when loading would discard unsaved changes
- `_session_dirty` flag tracks whether current session has unsaved work
- Three choices: "Save & Load", "Load Anyway", "Cancel"
- Cancel button focused by default (safer UX)
- Modal only shown when there are actual unsaved changes
- 6 new tests for `UnsavedChangesModal`
- 5 new tests for dirty flag tracking

### Changed

- `action_browse_sessions()` now checks dirty flag before showing browser
- `action_new_session()` clears dirty flag when starting fresh
- `save_current_session()` clears dirty flag after successful save
- `handle_session_load()` clears dirty flag after loading session
- `send_message()` sets dirty flag after successful LLM response

### Developer Notes

- 421 total tests (was 410)
- All acceptance criteria met

---

## [0.2.14] - 2026-01-19

### Added

**Test Coverage Improvements**
- Overall coverage improved from 80% to 88%
- `session_handlers.py` coverage: 46% → 94% (+48%)
- `workers.py` coverage: 52% → 100% (+48%)
- `cli.py` coverage: 64% → 82% (+18%)
- `modals.py` coverage: 66% → 85% (+19%)

### Tests Added

**New Test Files**
- `tests/test_session_handlers.py` — 27 tests for session management functions
- `tests/test_workers.py` — 22 tests for async worker functions

**Extended Test Files**
- `tests/test_cli.py` — CLI argument tests (--query-file, --session, --model, etc.)
- `tests/test_modals.py` — Session browser rename/delete action tests

### Developer Notes

- 410 total tests (was 351)
- 88% coverage target exceeded (goal was 83%)
- All acceptance criteria met
- Pre-commit hooks pass

---

## [0.2.13] - 2026-01-19

### Changed

**Workers Extraction**
- Extracted async worker logic to `ui/workers.py` (236 lines)
- `app.py` reduced from 932 to 760 lines (-172 lines)

### Extracted Functions

| Function | Description |
|----------|-------------|
| `fetch_context_window()` | Fetch context window from /models endpoint |
| `fetch_and_show_models()` | Fetch models and show picker modal |
| `send_message()` | Main LLM call with streaming support |

### Developer Notes

- Completes the original v0.2.11 extraction goals
- Uses `TYPE_CHECKING` guards to avoid circular imports
- Functions receive `ChatApp` instance to access state
- Coverage maintained at 80%
- All 351 tests pass

---

## [0.2.12] - 2026-01-19

### Changed

**Session Handlers Extraction**
- Extracted session management logic to `ui/session_handlers.py` (251 lines)
- `app.py` reduced from 1075 to 932 lines (-143 lines)

### Extracted Functions

| Function | Description |
|----------|-------------|
| `load_session_file()` | Load session from file on startup |
| `load_and_submit_query_file()` | Load query file on startup |
| `handle_session_load()` | Handle session selected from browser |
| `handle_first_save()` | Handle first-save modal result |
| `save_current_session()` | Save current session to disk |
| `handle_file_path()` | Handle file path modal result |

### Developer Notes

- Uses `TYPE_CHECKING` guards to avoid circular imports
- Functions receive `ChatApp` instance to access state
- Coverage maintained at 80%
- All 351 tests pass

---

## [0.2.11] - 2026-01-19

### Changed

**Partial Refactoring**
- Extracted clipboard logic to `ui/clipboard.py` (59 lines)
- `app.py` now delegates `_copy_to_clipboard()` to clipboard module
- `app.py` reduced from 1102 to 1075 lines (-27 lines)

### Developer Notes

- Clipboard module has `copy_to_clipboard()` and `write_copy_file()` functions
- Workers and session handlers remain in app.py (future extraction deferred)
- Coverage maintained at 80%

---

## [0.2.10] - 2026-01-19

### Added

**Test Coverage Improvements**
- Overall coverage improved from 78% to 80%
- `app.py` coverage: 62% → 64% (+2%)
- `modals.py` coverage: 63% → 66% (+3%)
- `widgets.py` coverage: 90% → 93% (+3%)
- `search.py` coverage: 74% → 77% (+3%)

### Tests Added

- Help modal integration tests (open/close)
- Search bar integration tests
- Submit whitespace handling tests
- Streaming toggle status bar tests
- First save flow tests (_handle_first_save)
- ModelPickerModal selection tests
- ModelInputModal enter key submission tests
- SearchBar.set_matches tests
- MessageWidget.count_occurrences tests
- ChatLog.total_occurrences tests

### Changed

- `pyproject.toml` and `__init__.py` version updated to 0.2.10

### Developer Notes

- 351 total tests (was 331)
- 80% coverage target achieved

---

## [0.2.9] - 2026-01-19

### Added

**Color Accessibility**
- System messages now have `ℹ` icon prefix (U+2139)
- System messages have left border for shape distinction
- Colorblind users can distinguish message types without relying on color
- Uses Unicode symbols (not emoji) for HPC terminal compatibility

### Changed

- System messages: `System` → `ℹ System`
- `pyproject.toml` and `__init__.py` version updated to 0.2.9

### Developer Notes

- Added 4 tests for ROLE_PREFIXES in `test_widgets.py`
- CSS: `.system-message` now has `border-left: thick $accent`

---

## [0.2.8] - 2026-01-19

### Added

**Session Deletion**
- `d` key in session browser deletes selected session
- `SessionDeleteConfirmModal` for delete confirmation
- Delete button in red `variant="error"` for visual warning
- "This cannot be undone" warning text
- Cancel button focused by default (safer UX)
- `delete_session()` function in `session.py`
- If deleting currently-loaded session, clears app state
- Hint text updated: `r rename d delete Enter load`
- 7 new tests for deletion functionality

### Changed

- `pyproject.toml` version updated to 0.2.8

---

## [0.2.7] - 2026-01-19

### Added

**Session Naming Improvements**
- First `Ctrl+S` prompts for session name with auto-generated default
- `r` key in session browser renames selected session
- `SessionRenameModal` for name input with cancel/rename buttons
- `rename_session()` function in `session.py`
- Hint text in session browser showing `r rename Enter load`
- 17 new tests for rename functionality

### Changed

- Session browser refreshes list after rename, preserving selection
- `action_save()` now uses `_handle_first_save()` and `_save_current_session()`

---

## [0.2.6] - 2026-01-19

### Added

**Help Widget**
- `F1` opens in-app help modal
- Displays all keyboard shortcuts with descriptions
- Shows current configuration (model, streaming, context window, transcript)
- Quick tips section for common workflows
- Version information with diagnostic hint
- `ui/help.py` — new HelpModal component (210 lines)
- `F1 Help` added to footer (visible before Quit)
- 21 new tests in `tests/test_help.py`

### Changed

- Footer now includes `F1 Help` binding before `^Q Quit`
- Updated `__version__` in `src/chatty/__init__.py` to "0.2.6"

---

## [0.2.5] - 2026-01-13

### Added

**Context Window Configuration**
- `context_window` config option: `"auto"` (default) or integer
- `CHATTY_CONTEXT_WINDOW` environment variable
- Auto-detect from `/models` endpoint when set to `"auto"`
- Clear error message if auto-detection fails
- `chatty.toml.example` — sanitized example config for version control

**New Methods**
- `OpenAIClient.get_model_context_length()` — fetch context_length from endpoint
- `Conversation.set_context_window()` — update context window at runtime

### Changed

- Context window now resolved on startup (async worker)
- Status bar displays actual context limit from endpoint or config
- Default context_window changed from hardcoded 128K to `"auto"`

---

## [0.2.4] - 2026-01-13

### Added

**Search Conversation (`Ctrl+F`)**
- `Ctrl+F` opens inline search bar
- `Ctrl+F` again advances to next match (while search is open)
- Case-insensitive search through chat history
- Word-level highlighting for matching terms
- Match counter ("3/12 matches")
- `Esc` closes search and clears highlights
- Auto-scroll to matched message
- During search: assistant messages temporarily render as plain text (enables word highlighting)
- `ui/search.py` — new SearchBar widget with input and match counter

**MessageWidget Highlights**
- `contains_query()` method for searching
- `set_highlight()` / `clear_highlight()` for search highlighting
- `.search-match` and `.current-match` CSS classes
- `_apply_highlight()` adds `[reverse]` markup for word-level highlighting

**ChatLog Search**
- `search()` method finds matching messages
- `next_match()` / `prev_match()` for navigation
- `clear_search()` to remove highlights

### Changed

- Test count: 261 → 281 (+20)
- `^F Find` now visible in footer

---

## [0.2.3] - 2026-01-12

### Added

**Test Coverage & Validation**
- `pytest-textual-snapshot` for visual regression tests
- Widget unit tests (StatusBar, ChatInput, MessageWidget, ChatLog)
- Footer tests (click detection, width truncation, binding positions)
- Modal tests (FileInputModal, SessionBrowserModal, ModelPickerModal, ModelInputModal)
- Integration tests (app launch, actions, conversation flow)
- Session round-trip tests (save/load/export)
- Config validation tests (temperature, timeout bounds)
- app.py coverage tests (action handlers, callbacks, startup flows)

**Config Validation**
- Pydantic validators for `temperature` (0.0–2.0 range)
- Pydantic validators for `timeout_s` (positive integer)

### Changed

- Test count: 160 → 261 (+101)
- Coverage: 41% → 80% (+39%)
- app.py: 0% → 61%

---

## [0.2.2] - 2026-01-12

### Added

**Custom Footer Widget**
- New `ui/footer.py` with `ChattyFooter` widget
- Clickable keybindings with position tracking
- Width-aware truncation (fewer bindings on narrow terminals)
- Priority bindings preserved (Submit, Stop, Quit always visible)

### Changed

**Keyboard Bindings**
- `Ctrl+E` → `Ctrl+P` for Submit ("P for Prompt")
- `Ctrl+Y` → `Ctrl+C` for Copy
- `Ctrl+B` → `Ctrl+E` for Export
- Command palette (`Ctrl+P`) disabled to avoid conflict

### Removed

- Dependency on Textual's built-in Footer widget

---

## [0.2.1] - 2026-01-12

### Changed

**Code Refactoring**
- Split `ui/app.py` (~1600 lines) into smaller modules:
  - `ui/widgets.py` — ChatLog, MessageWidget, StatusBar, ChatInput (357 lines)
  - `ui/modals.py` — FileInputModal, SessionBrowserModal, ModelPickerModal, ModelInputModal (477 lines)
  - `ui/app.tcss` — Extracted stylesheet (65 lines)
  - `ui/app.py` — ChatApp class, bindings, main entry (918 lines)

**Code Cleanup**
- Removed duplicate defaults in `config.py` (now uses `_CONFIG_FIELDS` list)
- Removed unused `ConfigSource` dataclass
- Fixed tiktoken hardcode in `conversation.py` (now uses model attribute with cl100k_base fallback)

### Fixed

- Resolved `# type: ignore` comments (fixed with `thread=True` worker)

---

## [0.2.0] - 2026-01-09

### Added

**RAG Provider Integration**
- `rag_provider` config option (`"none"` default, `"litkit"` in v0.3)
- `CHATTY_RAG_PROVIDER` environment variable
- `get_provider()` factory function in `chatty.rag`
- `UnknownProviderError` for invalid provider names
- `RAGProvider.augment()` now called in chat flow (NullProvider passthrough)
- `last_rag_metadata` stored for future citation display

**Session Save/Load**
- `Ctrl+S` saves current conversation to JSON file
- `--session` CLI option loads a saved session on startup
- `session_path` config option (default: `~/.config/chatty/sessions`)
- `CHATTY_SESSION_PATH` environment variable
- Auto-generated session names from first user message
- Session format: JSON with version field for future compatibility

**Session History Browser**
- `Ctrl+L` opens modal to browse saved sessions
- OptionList displays session name, date, message count
- Enter or double-click to load, Escape to cancel
- Empty state shows helpful hint to save with Ctrl+S

**Copy to Clipboard**
- `Ctrl+Y` copies last assistant response to system clipboard
- Toast notification confirms copy action
- `copy_fallback_path` config for headless HPC (default: `./copies`)
- `CHATTY_COPY_FALLBACK_PATH` environment variable
- Falls back to timestamped file when clipboard unavailable

**Model Picker**
- `Ctrl+G` opens model picker modal
- Fetches available models from `/models` endpoint
- Falls back to manual entry when endpoint unavailable
- Current model marked with bullet (●) in list
- Updates status bar when model changes
- Runtime-only change (config file not modified)

**Export to Markdown**
- `Ctrl+B` exports conversation to readable Markdown file
- `export_path` config option (default: `./exports`)
- `CHATTY_EXPORT_PATH` environment variable
- Session name and model included in header
- System messages excluded from export

### Changed

- Chat flow now uses `RAGProvider.augment()` instead of building messages directly
- User messages added to conversation after successful LLM response (enables query rewriting in v0.3)
- `action_regenerate()` updated to work with deferred message flow
- `Ctrl+N` (new session) now resets session tracking

### Known Limitations

- **Reasoning/thinking models** — Models that expose chain-of-thought (DeepSeek R1, QwQ, Apriel Thinker) output their reasoning inline. Chatty does not filter this; use non-reasoning variants for cleaner output.

### Developer Notes

- v0.2 acceptance criterion: `RAGProvider.augment()` called on every user message
- v0.2 acceptance criterion: `NullProvider` produces identical behavior to v0.1
- Session module: `SessionMetadata`, `Session`, `save_session()`, `load_session()`, `list_sessions()`
- Model picker modals: `ModelPickerModal`, `ModelInputModal`

## [0.1.0] - 2026-01-09

Initial release of chatty — a terminal UI chatbot for OpenAI-compatible endpoints.

### Added

**Core Features**
- Full-screen TUI built with Textual
- OpenAI-compatible async client with SSE streaming
- Markdown rendering with syntax-highlighted code blocks
- Configuration via TOML file, environment variables, and CLI flags
- `chatty chat` — Launch interactive chat UI
- `chatty doctor` — Diagnose configuration and connectivity
- `chatty print-config` — Display resolved configuration (secrets redacted)

**HPC & Institutional Network Support**
- TLS/CA bundle configuration (`ca_bundle`, `verify_tls`)
- Secure API key storage via `api_key_file` (chmod 600)
- HTTP proxy support (`http_proxy`, `no_proxy`)
- Offline installation via wheelhouse for air-gapped systems
- Scripts: `build-wheelhouse.sh`, `install-offline.sh`

**Input & Interaction**
- Keyboard shortcuts (Ctrl+E submit, Ctrl+Q quit, Ctrl+N new session, etc.)
- Load queries from files (`Ctrl+O` or `--query-file`)
- Multi-line paste support
- Interrupt generation with `Esc`

**Context & Session Management**
- In-memory conversation history
- Context window tracking (server-reported or tiktoken estimate)
- New session (`Ctrl+N`) clears history

**Feedback & Polish**
- Color-coded messages (user/assistant/system)
- "Thinking..." spinner with elapsed time
- Response time shown after generation
- Inline error display with actionable hints
- Auto-retry with countdown on transient failures

**Transcript Logging**
- JSONL transcript files with timestamps
- Optional metadata: model, response_time_s, tokens
- Configurable via `transcript_enabled` and `transcript_path`

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Ctrl+E` | Submit query |
| `Ctrl+Q` | Quit |
| `Ctrl+N` | New session |
| `Ctrl+O` | Load file |
| `Esc` | Interrupt generation |
| `Enter` | Insert newline |
| `Ctrl+R` | Regenerate last response |
| `Ctrl+T` | Toggle streaming mode |

### Configuration

Config file search order:
1. `CHATTY_CONFIG` environment variable
2. `./chatty.toml` (repo-local)
3. `~/.config/chatty/config.toml` (user default)

### Notes

- **UI test coverage deferred** — Requires `pytest-textual-snapshot` setup; will be addressed when UI stabilizes.
- **RAGProvider protocol exists** — `NullProvider` implemented as passthrough; wiring into chat flow deferred to v0.2.
- **tiktoken is optional** — Token counting degrades gracefully if unavailable.

[0.2.0]: https://github.com/your-org/chatty/releases/tag/v0.2.0
[0.1.0]: https://github.com/your-org/chatty/releases/tag/v0.1.0
