# Search and retrieval

Use [Getting started](laptop-quickstart.md) to build a collection or search
the bundled example. Exact search uses the indexed text in SQLite. For
semantic search and retrieval-augmented generation (RAG), the suite includes
[LitKit](https://github.com/lanl/litkit) and builds vector indexes for you.
For a custom pipeline, follow the [standalone LitKit instructions](#building-a-vector-store).

The command reference follows the development branch. Check `chatty --version`,
`chatty skill` and each command’s `--help` for your installed version.

With a SLURM profile, a confirmed literature collection acquires its JATS files
on the submitting host and queues the index build. The collection preview includes
the batch script and resource request. The confirmed result includes the scheduler
job ID. Check `chatty job status JOB --json` or `chatty corpus status NAME --json`;
exact searches become available when the compute job finishes importing text.
The scheduler holds the job until Chatty records it against the corpus. Resubmitting
the same active collection returns its job ID.

## Installing RAG Dependencies

The [full suite](install.md) includes these dependencies whether you use
the managed installer or PyPI. The commands below are for development.

RAG works on Python 3.12, 3.13 and 3.14. Python 3.12 keeps NumPy 1 and FAISS 1.8,
as the suite installers do. Python 3.13 and later install NumPy 2 and FAISS 1.9 or
later, which need macOS 15 or later on a Mac and glibc 2.28 or later on Linux.
Run this command from your chatty checkout, or change `--python` to use 3.13 or 3.14.

```bash
uv sync --python 3.12 --extra rag --extra litkit
```

For litkit development, install a local clone in editable mode.

```bash
git clone https://github.com/lanl/litkit.git ~/Code/litkit
uv sync --python 3.12 --extra rag
uv pip install --python .venv -e ~/Code/litkit
```

## Configuring RAG

Add to your `chatty.toml`:

```toml
rag_provider = "litkit"
rag_workspace = "~/litkit/workspace"
rag_top_papers = 500
rag_top_chunks = 30
```

Or use environment variables:

```bash
export CHATTY_RAG_PROVIDER="litkit"
export CHATTY_RAG_WORKSPACE="~/litkit/workspace"
```

## Building a Vector Store

For a named collection, use `chatty corpus create NAME --from-folder ./papers`.
Chatty imports the documents and builds the index in that collection’s workspace.

For standalone indexes, follow the [custom pipeline example](laptop-quickstart.md#advanced-custom-pipelines).
It sets `LITKIT_WORKSPACE`, converts two PDFs to archives in that workspace,
builds the indexes and verifies retrieval. To use your own JATS archives,
point `--tar-dir` at their containing directory. Use the same workspace path
for `LITKIT_WORKSPACE` during the build and `rag_workspace` in Chatty.

- [LITKIT_MAC_GUIDE.md](https://github.com/lanl/litkit/blob/main/LITKIT_MAC_GUIDE.md) — Mac/workstation setup
- [LITKIT_CLUSTER_GUIDE.md](https://github.com/lanl/litkit/blob/main/LITKIT_CLUSTER_GUIDE.md) — HPC cluster deployment

## Using RAG

Once configured, chatty automatically retrieves relevant documents for each query:

```bash
chatty chat
# Or target a specific named corpus directly:
chatty chat --corpus kras-signaling
```

## Named Corpora & Structured `--json` CLI (AI-Agent Ready)

Manage multiple isolated topic corpora under `~/Chatty/corpora/<name>/` (configurable via `corpora_dir` / `CHATTY_CORPORA_DIR`) while sharing a single global Hugging Face model cache (`~/.cache/chatty-suite/hf_cache`, unless `HF_HOME` is explicitly set):

Choose a new collection name and put your documents in `./papers`. Check
the result of each step before continuing. If the name is already in use,
choose another name or inspect the existing collection first.

```bash
chatty corpus create kras-signaling --from-folder ./papers --json
```

```bash
chatty corpus list --json
chatty corpus status kras-signaling --json
```

To add documents later, use `chatty index ./more-papers --corpus kras-signaling --json`.
For a shared index, attach its directory with `chatty corpus attach pmc-oa --path /mnt/pmc-oa --read-only`.

**Removing a collection** is a separate operation. Run `chatty corpus delete NAME`
interactively and check the name and path before confirming. Deleting a managed
collection removes its workspace and files. Detaching an external collection
leaves its files in place.

Use the exact spelling of a managed corpus name. If you rename its directory by hand,
`corpus list` skips the mismatched entry and `corpus status` on the new name reports
`corrupt_corpus`. Restore the directory name recorded in `corpus.json` to use it again.

A local build waits for indexing and reports paper and passage counts and hybrid readiness. A SLURM build returns the submitted job ID.

For a local build, add `--background` to `chatty index` to return when the imported text is searchable. The response gives the job ID and passage count. Check `chatty corpus status NAME --json` for exact, semantic and hybrid readiness and vector progress. Hybrid retrieval uses exact matches while the vectors build. The workspace's `job_status.json` records completion or an error. Repeat the indexing command after an interruption to resume the existing batches.

All progressive-disclosure retrieval commands support `--corpus <name>` and `--json` (with deterministic exit codes and structured JSON errors on stderr):

```bash
chatty search papers "KRAS G12C" --corpus kras-signaling --limit 20 --json
chatty retrieve "KRAS G12C k_off" --corpus kras-signaling --mode hybrid --section Methods --limit 10 --max-chars 8000 --json
chatty context 'paper:1#chunk:14' --window 2 --corpus kras-signaling --json
chatty paper pmcid:PMC1234567 --corpus kras-signaling --section Methods --tables --json
chatty doctor --retrieval --corpus kras-signaling --json
```

When a command returns a JSON error, branch on `error.code`. See the [suite exit statuses](agent-skill/SKILL.md#suite-exit-statuses) for Chatty, text-fetch and LitKit.

Chatty CLI JSON reports, structured errors and MCP structured results carry `response_schema_version`. The [version 1 JSON Schema](https://github.com/lanl/chatty/blob/main/src/chatty/response-v1.schema.json) ships in the Python package. Its definitions describe the core fields of each response. Each MCP tool advertises its own report and the shared error format in `outputSchema`. Clients should accept additional fields within a version. Removing a required field or changing its type requires a new version. A missing version indicates a legacy response. The separate `schema_version` in corpus metadata describes the on-disk manifest.

Run `chatty workspace --corpus NAME --json` for the absolute workspace path or `chatty print-config --json` for redacted display values in `config` and their origins in `sources`.

The CLI and MCP default to 8,000 characters of passage text for `retrieve` and `context`, 8,000 across titles and abstracts for `search papers`, and 16,000 of chunk text for `paper`. Metadata and JSON formatting add to these sizes. Set a larger `--max-chars` for longer excerpts. For exact retrieval, follow `next_offset` with `--offset` to read the remaining matches.

With indices present but LitKit unavailable, hybrid `retrieve` and `search papers` return exact matches and a warning. Check `effective_mode` before interpreting the result. Explicit semantic searches still require LitKit. If `paper --section` matches no passages, check `warnings` and `paper.available_sections`.

Pass a chunk or evidence handle directly to `context` to read its neighbors. A physical page handle such as `file:report.pdf#p:6` returns the indexed passages on that page. Include an ordinal to read a window centered on a passage from the page.

Piped JSON output uses one compact line. Add `--provenance` to `corpus status --json` or `corpus create --json` for the document manifest. For local folder imports, `provenance.documents` lists relative filenames and paper IDs from the index, including later additions. Check readiness separately in `modes`. For large manifests that exceed the MCP limit of 64 KiB, use `chatty corpus status NAME --json --provenance`. With `context --json`, request the paper abstract with `--abstract`.

When an MCP `ask` report would exceed 64 KiB, Chatty can omit the individual
passage handles and lengths. If `coverage.visible_passages_omitted` is true,
`visible_passages` is empty and the coverage counts still describe what the
model saw. Check verification and citations even when MCP marks the result
as an error. For the full list, run `chatty ask QUESTION --corpus NAME --json`
with the same mode, source budget and `--extractive` setting. This runs a new
inference. An answer that still exceeds the limit returns `output_too_large`.

Save the passage's `evidence_handle` with a citation. On a later index, `context` and `paper` check it against the full stored passage. A `stale_handle` error includes a replacement when the same passage moved to a unique new ordinal.

Ask the configured model one question with `chatty ask 'What were the Black Beauties?' --corpus demo --json`. The command sends the question and numbered passages to the configured endpoint, then checks each returned quotation locally against its cited passage. It accepts a bare JSON object or a single JSON Markdown block. An invalid reply or citation gets one correction attempt with the same evidence if it fits. The correction requests schema-constrained JSON when the endpoint supports it. When you set an endpoint timeout, both attempts share it. The usual output limit is a quarter of the context window, capped at 2,048 tokens. If the model uses that allowance without returning any text, Chatty spends its one retry on the same prompt with up to twice the allowance (at most 4,096 tokens), provided the context window has room. The JSON contains the numbered answer, its citations, and the same literal verification report used by `chatty verify`. Exit status 7 means a quotation failed verification or the retrieved passages supplied insufficient evidence. Scripts can read the report on stdout in either case. Use `--mode exact` for a keyword search or `--max-chars` to adjust the passage text budget. Each object in `citations` can be saved as one JSONL record for `chatty verify --claims`.

When a citation needs repair, Chatty retains the verified statements and asks the model to correct the citations for the remaining statements. The `repair.retained_supported_claims` list contains their original verified citation numbers. Read `verification.claims` for individual verdicts if a repair leaves any citation unresolved. For a table measurement, quote the cell value and copy its row and column labels. When a unit comes from the column heading, the report sets `measurement_unit_in_column` to true.

For factual questions that can be answered with source text, use `chatty ask 'Which instrument measured the primary outcome?' --corpus trial --extractive --json`. Chatty asks the model to select the original report for each question part, offers numbered excerpts from those reports, and copies the selected sentences or labeled table cells. A separate model call checks relevance and coverage. Chatty then resolves each citation against the current index and checks the exact text locally. Abstract-only papers are eligible when their abstracts are indexed as passages.

In extractive mode, exit 0 means every identified part passed both checks. Exit 7 can include verified excerpts for answered parts. Read `parts` for their citation numbers and `missing_parts` for what still needs evidence. Invalid model replies and endpoint failures have separate error codes. The local check establishes that a passage contains the quotation. The model still judges which population, outcome and time point answer the question.

For a short named file, extractive mode offers excerpts throughout the document when the character and context budgets allow. On success or exit 7, `coverage.status` reports `full`, `partial` or `unknown`. For one resolved file, compare `passages_shown_in_full` with `indexed_passages` and check `abstract_only`. Each entry in `visible_passages` counts the quotation characters offered for one evidence handle. Previews and table labels do not count. Even full coverage describes only the indexed text. The original may contain additional material.

Chatty waits for inference until the model finishes or you cancel. The endpoint chooses its reasoning level unless you set `reasoning_effort` or `CHATTY_REASONING_EFFORT`. To bound a job, set `timeout_s` in your configuration or `CHATTY_TIMEOUT_S` in its environment. For ordinary and extractive `ask`, the model calls share that deadline. For `census`, it applies per passage. Interactive chat uses the configured timeout between response reads. Connections, writes, pool acquisition and model metadata requests retain finite timeouts.

When the ranked passages exceed `retrieve --max-chars`, Chatty reserves up to half the text budget for complete passages below the first hit. It considers them in rank order, skipping those too long for the reserve. It spends the rest from the top of the ranking and can include a prefix of one passage. Results retain their original ranks and citation handles. `chatty ask` also applies this policy when fitting the evidence to the model context, after accounting for instructions and space for the reply.

Run `chatty census "Which widths were measured?" --corpus manuals --terms terms.txt --schema fields.json --out census --json` to screen every exact match. The command records verified extractions and exclusions in `census/ledger.jsonl` and coverage in `census/report.json`. Repeat it to resume or include newly indexed documents. Use `--dry-run` for candidate counts, `--max-passages N` to cap new decisions, or `--candidates-only` to export the passages for a calling agent. [Census recipe and input formats](recipes/census.md)

Check a quotation with `chatty verify HANDLE --quote 'Level the base.' --corpus manuals --json`. For many quotations, use `--claims claims.jsonl` and supply one object per line, for example `{"handle":"file:manuals/gauge.pdf#p:2","quote":"Level the base."}`. Optional `value` and `unit` fields check the stated measurement within the quote. The report identifies exact and normalized matches with half-open character offsets into the original chunk. Verification runs offline on SQLite and exits 7 if any claim lacks support.

For table measurements, add `--table-row North --table-column Wet` to check the quoted cell against the indexed row label and column heading. Repeat `--condition '20 °C'` for each condition you want located in the passage or its immediate neighbors in the same paper. The JSONL fields are `table_row`, `table_column`, and `conditions` (a list of strings). Missing conditions or a mismatched cell make the claim unsupported.

For matched quotes, `citation_context` lists the indexed bibliography entries for the passage. It reports indexed references in a single-sentence passage. For a multi-sentence passage, it marks the attribution as inferred when a visible bracketed bibliography label occurs only within the matched sentence. Other markers remain at passage scope, since the index records cited IDs per chunk. A citation marker invites a check of the original source. The report checks literal evidence and leaves its interpretation to the reader.

When the index marks a paper as retracted, its records in `retrieve`, `search papers`, `context`, `paper`, `refs`, `cited-by`, `verify` and the `census` ledger carry `"retracted": true`. References in `citation_context` carry it when they resolve to such a paper in the corpus, and `ask` adds a warning naming the affected citations. The flag does not change `supported`, which only says that the quotation is in the source. LitKit records the status when it indexes the paper, so a later retraction appears only after the updated record is collected and indexed. A missing flag does not establish that a paper stands. `corpus graph` and interactive chat do not report the status.


`search papers` also takes `--year-from` and `--year-to`. Use them when the index contains publication years. Check `metadata_columns.papers` in the corpus status report. Older indexes without a `year` column return an empty result and a warning for year filters.

With `--json`, invalid command arguments exit 2 and write an `invalid_argument` error to stderr. For example, `--mode exakt` reports the supplied value and the allowed modes. An unknown corpus, paper or passage exits 3 and includes `error.details.close_matches`. Inspect `error.remedies` for suggested option values, corpus names or passage identifiers before retrying.

New named corpora default to `research`. Set it explicitly with `chatty corpus create NAME --mode research`, inspect it with `chatty corpus status NAME`, and use `chatty skill --mode research` for its paper workflow. Older corpora use the same default.

Starting with Chatty 0.7.0, `chatty corpus create` places an `AGENTS.md` in the new workspace with a search command for that corpus, including corpora created with `--example`.

Run `chatty skill --recipes` for the [recipe menu](recipes/SKILL.md). Export the complete offline library with `chatty skill --recipes --out ~/.agents/skills/chatty-recipes`. Choose a new directory to preserve existing guides. Use `chatty skill --recipes --check DIR` to check a saved library. These options require a build that lists them in `chatty skill --help`.

Run `chatty skill` to print the agent guide for your installed version, or write it to a skill directory with `chatty skill --out ~/.claude/skills/chatty-corpus/SKILL.md`. Chatty Suite 2026.12.3 lacks this command. For that release, read the [bundled guide](https://github.com/lanl/chatty/blob/laptop-2026.12.3/docs/agent-skill/SKILL.md).

### Shell tool example

Run `chatty skill --shell-hint --corpus demo` with your corpus name to get a single
bounded search command. It validates the name and prints the hint without opening
the corpus or writing any files. Give the agent access to the same corpus registry.

In a Python host using the Chat Completions tools format, append the hint to the
existing shell function description before sending the tools to the model.

```python
import subprocess

hint = subprocess.check_output(
    ["chatty", "skill", "--shell-hint", "--corpus", "demo"], text=True
).strip()
shell = next(tool["function"] for tool in tools if tool["function"]["name"] == "shell")
shell["description"] += "\n" + hint
```

If the client fixes its shell description, paste the output into its project
instructions or your question. The example asks for one passage. Refine the
terms or follow the evidence handle with `chatty context` to check nearby text.

With `chatty retrieve --mode exact --json`, `total_matches` counts every matching passage. Pass `next_offset` as `--offset` until it is null. Semantic and hybrid searches return ranked shortlists.

## Warm retrieval across commands

The first hybrid or semantic search starts a private local worker for the corpus.
Paper search and passage retrieval reuse its embedding models. The worker exits
after 60 seconds idle. An index change, a different corpus, or a different model
environment starts a fresh retrieval context. Exact search reads SQLite directly.

The worker uses authenticated loopback connections. Its private discovery
directory is outside the corpus, including for read-only attachments. Requests
and retrieved passages stay in memory. Set `CHATTY_RETRIEVAL_SERVICE=0` to use
a fresh isolated child process for each command. Chatty also uses that path if
the host cannot start the worker. On Windows, a corpus with its own model cache
also uses a fresh process so it can be moved or deleted immediately after a
query. A shared model cache keeps the usual warm behavior. Set
`CHATTY_RETRIEVAL_SERVICE=1` to keep a corpus-local cache warm until the worker
exits.

**RAG Keyboard Shortcuts (v0.4+):**

| Key | Action |
|-----|--------|
| `Ctrl+I` | Toggle inspect mode (preview context before LLM) |

---

Use `chatty corpus index NAME --dry-run --json` to preview local documents placed
in that corpus’s `sources` directory. Supply `--yes` to append them to the index.

## Follow citations

Use `chatty refs HANDLE --corpus NAME --json` on a paper or passage. Use
`chatty cited-by HANDLE --corpus NAME --json` to find citing papers and their
evidence handles. Export directed edges with `chatty corpus graph NAME --format csv`.
To add identifiable missing papers, preview
`chatty refs HANDLE --missing --fetch --max-papers 5 --corpus NAME --dry-run --json`
and repeat with `--yes`. The collection reports ambiguous, unresolved, and over-budget references.

All three read commands accept `--limit` and `--offset`. The bibliography state
identifies older indexes or sources with missing reference data.
