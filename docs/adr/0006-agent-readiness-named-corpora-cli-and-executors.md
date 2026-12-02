# ADR 0006: AI-Agent Readiness, Named Corpora, Structured CLI, and Execution Backends

- **Status:** Proposed
- **Date:** 2026-12-01
- **Affected Repositories:** `lanl/chatty` (`src/chatty/cli.py`, `src/chatty/corpora/`, `docs/agent-skill/`), `lanl/litkit` (`src/litkit/db/schema.py`, `src/litkit/retrieval/`), `lanl/text-fetch` (`src/text_fetch/cli/`, `src/text_fetch/workspace.py`)

## Context

In addition to interactive human use via `chatty chat`, researchers increasingly drive literature workflows through shell-capable AI coding agents (e.g., Claude Code, Codex, Gemini CLI, Antigravity) to build mechanistic models (such as BioNetGen/SBML/ODE models of mutant KRAS signaling, TCR/PD-1 co-receptor pathways, or HIV dynamics).

In an agent-driven research session, the user asks the coding agent to assemble a topic-specific corpus, retrieve primary biochemical/mechanistic evidence (rate constants, binding affinities, mutation effects, assay conditions, tables, equations), follow citations to missing primary papers, and produce auditable models where every rule and parameter traces back to a verifiable passage in the local corpus.

Across the three repositories today, five architectural gaps prevent clean agent operation across **laptops**, **connected HPC clusters**, and **air-gapped sensitive enclaves**:

1. **Single global workspace:** `chatty` and `litkit` assume one `rag_workspace` (`~/Chatty/workspace`), and `text-fetch` uses a separate workspace format. Switching daily between `kras-signaling`, `pd1-tcr`, `hiv`, and a read-only `pmc-oa` index is error-prone and duplicates Hugging Face model caches unless `HF_HOME` is manually managed.
2. **Human-centric CLI & TUI only:** `chatty chat` is an interactive Textual TUI; `chatty retrieve` emits unstructured prose rather than JSON; some `text-fetch` and `litkit` commands prompt interactively on stdin or lack dry-run hit-count previews and budget caps.
3. **No progressive-disclosure retrieval:** Agents need more than top-k chunks—they need exact lexical/FTS5 token search (`G12C`, `SOS1`, `SHP-2`, `Kd`), neighbor chunk window expansion (`ord ± N`), section/full-paper reading (`Methods`, `Results`), table/equation retrieval, and structured paper metadata (`doi`, `year`, `authors`, `section`).
4. **No execution abstraction between laptop and HPC SLURM:** Heavy builds (`litkit --build-only`, large `Granite-Docling` PDF runs) must run locally on a laptop but **must** submit via SLURM GPU batch jobs (`sbatch` + Charliecloud `.sqfs`) on HPC—never on a login node. Today site paths and cluster flags are hand-edited inside 500-line `.sbatch` scripts.
5. **Air-gapped & sensitive-topic safeguards:** On air-gapped enclaves, online fetch commands must fail fast when offline, the CLI must run cleanly inside the Charliecloud `.sqfs` container with a verified offline `.safetensors` model pack, and shared-node scratch staging must enforce strict `umask 077` isolation and guaranteed cleanup.

## Decision

### 1. Make Structured `--json` CLIs + a Companion `SKILL.md` the Primary Agent Interface
Shell-capable coding agents do **not** need an MCP server. A well-designed `--json` CLI paired with a short `SKILL.md` has zero startup context-window overhead, zero extra SDK/transport dependencies in laptop wheels or Charliecloud containers, composes naturally with Python scripts and Unix tools, and works identically on laptops, over SSH, and inside air-gapped containers (`ch-run ... $IMG -- chatty ... --json`).

All agent-callable commands across `chatty`, `text-fetch`, and `litkit` must support:
- `--json` structured stdout with stable schemas and structured JSON errors on stderr (`not_found`, `offline_mode`, `index_not_built`, `rate_limited`, `auth_required`).
- `--yes` / non-interactive execution (never block waiting for stdin).
- `--dry-run --json` hit-count previews before fetching online literature and hard budget caps (`--max-papers`, `--max-expansion`) so broad queries (e.g., `"HIV"`, `"immunology"`) cannot trigger runaway downloads.
- `--limit` and `--max-chars` payload bounds to protect agent context windows.
- Deterministic exit codes and resumable job status files (`job_status.json`) for long-running builds.

Ship a concise companion **`SKILL.md`** teaching coding agents safe suite workflows (preview before fetch, reuse existing named corpora, expand chunk context and inspect `Methods`/tables before citing kinetic constants, and attach verifiable citation handles to every model rule or parameter).

### 2. Introduce a unified Named Corpus Registry + shared global model cache
- **Shared model cache:** Default Hugging Face cache to a single user/site location (`${HF_HOME:-~/.cache/chatty-suite/hf_cache}`) shared across all corpora so `SPECTER2`, `all-mpnet-base-v2`, and `Granite-Docling` are stored once.
- **Named corpora layout:** Store mutable local corpora under `~/Chatty/corpora/<name>/` (configurable via `corpora_dir`), unifying `text-fetch` metadata (DOI index, search provenance, tar shards) and `litkit` artifacts (`sqlite/litkit.sqlite3`, `indices/*.faiss`) alongside a `corpus.json` manifest:
  ```text
  ~/Chatty/corpora/kras-signaling/
  ├── corpus.json        # name, description, provenance, read_only, schema_version
  ├── sources/           # text-fetch DOI index, query history, expansion plans
  ├── tars/              # uncompressed .tar (or .tar.gz) JATS shards
  ├── sqlite/            # litkit.sqlite3
  └── indices/           # papers.faiss, chunks.faiss
  ```
- **CLI management:**
  ```bash
  chatty corpus list --json
  chatty corpus create kras-signaling --description "Mutant KRAS MAPK/PI3K signaling"
  chatty corpus attach pmc-oa --path /mnt/pmc-oa --read-only
  chatty corpus status kras-signaling --json
  ```
- **Strict isolation:** Each corpus has completely separate files, SQLite DB, and FAISS indices so sensitive-topic corpora never mix with open-science corpora.

### 3. Add progressive-disclosure retrieval & rich metadata in `litkit` (surfaced in `chatty`)
Extend `litkit`'s SQLite schema backward-compatibly (`ensure_in_index_columns()`) and expose read-only CLI/Python query operations (all supporting `--corpus <name>` and `--json`):
- **Optional metadata columns:** Add `doi`, `year`, `authors`, `journal` on `papers`, and `section` (e.g., `Methods`, `Results`, `Table 2`) on `chunks`. Existing databases without these columns remain readable.
- **Progressive retrieval commands:**
  - `chatty search papers <query> [--corpus NAME] [--year-from Y] [--limit N] --json` — Stage-1 / metadata search returning ranked titles, abstracts, years, DOIs/PMCIDs, and chunk counts.
  - `chatty retrieve <query> [--corpus NAME] [--mode hybrid|semantic|exact] [--section Methods] [--limit N] --json` — Semantic + exact lexical/FTS5 search (for exact gene/mutation/kinetic tokens like `G12C`, `pTyr`, `k_off`) returning scored passages and verifiable citation handles (`pmcid:PMC...#chunk:14` or `file:paper.pdf#p:6`).
  - `chatty context <paper-id> <chunk-ord> [--window 2] [--corpus NAME] --json` — Expand neighboring chunks (`ord - window .. ord + window`) using the existing `chunks(paper_id, ord)` index.
  - `chatty paper <paper-id-or-pmcid> [--corpus NAME] [--section Methods] [--tables] --json` — Retrieve full metadata, abstract, requested sections, and extracted tables/equations (ADR 0003).

### 4. Separate execution backends (`local` vs. `slurm`) via declarative `hpc.toml`
- **Reads always run locally/lightweight** (safe on laptops and HPC login/interactive nodes).
- **Heavy builds and large PDF conversions route through an executor** configured in `~/.config/chatty/hpc.toml` (or site-wide `/etc/chatty/hpc.toml`):
  - `executor = "local"` (default on laptops): runs directly in a local process with resumable status written to `corpus/job_status.json`.
  - `executor = "slurm"` (HPC clusters): generates a site-configured `sbatch` script using `hpc.toml` (`container_image`, `cdi_spec_dir`, `cuda_lib_a/b`, `hf_cache`, `local_ssd`, `partition`, `gpus_per_node`), supports `--dry-run --json` preview of the generated script and resource request, submits the multi-node producer/consumer or PDF-array job, and exposes `chatty job status <job-id> --json` (`squeue`/`sacct` + `litkit` checkpoints).

### 5. Enforce air-gapped & sensitive-topic security controls
- **Strict offline mode:** When `offline = true`, `HF_HUB_OFFLINE=1`, or `TRANSFORMERS_OFFLINE=1` is set, online literature fetch/expansion commands fail fast with a structured `offline_mode` JSON error without attempting any outbound network request; local PDF/JATS ingestion, SLURM/local indexing, and retrieval continue normally.
- **Air-gapped delivery:** Distribute a reproducible Charliecloud `.sqfs` container (`litkit` + `text-fetch[docling,ocr]` + `chatty` + Debian `tesseract-ocr`, per ADR 0005) paired with a versioned, SHA-256-verified `.safetensors` model pack (`SPECTER2`, `all-mpnet-base-v2`, `Granite-Docling`)—plus an optional all-in-one baked `.sqfs` flavor for single-file transfer.
- **Shared-node privacy:** Enforce `umask 077` on all corpus workspaces, OCR temp files, and `LOCAL_SSD` staging directories, and guarantee cleanup traps purge node-local `/local/scratch` on job exit or abort.

## Alternatives Considered

### Dedicated MCP Server (`chatty mcp serve`) — *Deferred / Optional Future Layer*
An MCP server was evaluated and intentionally **deferred**:
- Shell-capable coding agents (Claude Code, Codex, Gemini CLI, Antigravity) already execute CLI commands directly; MCP adds dependency weight (`mcp` SDK), transport/container plumbing, and upfront prompt-token overhead from tool schemas.
- MCP only adds meaningful value for **no-shell GUI clients** (e.g., Claude Desktop) or strictly sandboxed read-only chat interfaces. Because the Python/CLI retrieval and corpus APIs defined above are cleanly decoupled, a thin ~100-line MCP wrapper can be added later as an optional extra (`chatty[mcp]`) with zero rework if no-shell clients are ever required.

## Consequences

### Positive
- Researchers can direct any shell-capable coding agent to create, expand, index, and interrogate multiple isolated topic corpora (`kras`, `pd1`, `hiv`, `pmc-oa`) with auditable literature citations and zero MCP setup overhead.
- The exact same corpus format and `--json` CLI contract work across laptops (small/medium corpora), connected HPC clusters (immunology / PMC OA scale), and air-gapped sensitive enclaves (Charliecloud `.sqfs` + offline model pack).
- Protects HPC login nodes from accidental heavy builds and removes hand-editing of 500-line `.sbatch` files.
- Lab co-workers can interactively query any agent-built corpus via `chatty chat --corpus <name>`.

### Trade-offs & Follow-Up Work
- No-shell GUI chat clients (e.g., Claude Desktop) will not have direct tool integration until/unless the optional thin MCP wrapper is added later.
- Requires coordinated implementation across `litkit` (schema additions + `get_chunk_context`/`get_paper`/exact search), `text-fetch` (`--json`, `--dry-run --json`, `--yes`, unified corpus manifest), and `chatty` (corpus registry, structured retrieval CLI, `SKILL.md`, `local`/`slurm` executors, and `hpc.toml`).
