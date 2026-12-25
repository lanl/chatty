---
name: chatty-corpus
description: Use this guide when a question depends on documents in a Chatty corpus, before reading its PDFs, XML or index files directly. Search with Chatty's JSON CLI, inspect passages and tables, and verify citations. Also use it to build a corpus from papers or local documents.
---

# Search and cite a corpus with Chatty

For the installed suite, use the Chatty commands below with `--json`. They resolve the named corpus and return passages in the format used by this guide. LitKit also provides lower-level commands for direct workspace access. Except for `chatty ask`, they work without a chat endpoint or API key. The corpus names, paper ID and chunk ordinal in the examples are illustrative. Substitute names from your registry and identifiers from your own search results.

## Choose a corpus

For an offline first session, run `chatty corpus create demo --example --json`. Search Gosling’s account of Los Alamos housing with `chatty retrieve '"Black Beauties"' --mode exact --corpus demo --json`, or search Truslow’s account of recreation for `"ice skating pond"`. The passages are on physical pages 26 and 59 of the respective bundled PDFs. The Truslow passages were recovered from the page images with OCR. The corpus manifest maps each excerpt page to the original report and its printed page number.

```bash
chatty corpus list --json
chatty corpus status kras-signaling --json
chatty doctor --retrieval --corpus kras-signaling --json
```

Status reports the corpus mode, workspace path, row counts, index readiness and metadata columns. Add `--abstract` to `context --json` to include the paper abstract. The retrieval diagnostic also checks the embedding models. Exact search needs only the corpus SQLite database, so it can still work when that diagnostic reports missing models or FAISS files.

Build a named corpus from a folder of local PDFs, Markdown or text files. Indexing needs the suite's indexing tools and embedding models. A local build waits for completion. Check the returned `papers`, `chunks` and `modes.hybrid`. On SLURM, follow the returned job ID.

```bash
chatty corpus create field-manuals --from-folder ./documents --json
```

To check which files were imported, run `chatty corpus status field-manuals --json --provenance`. You can also add `--provenance` to local creation. For folder imports, `provenance.documents` gives each recorded relative filename (`file`) and its `paper_id`. Use `paper:ID` to distinguish duplicate names. The bundled example includes attribution and page mappings. For a submitted SLURM job, check status after indexing. In MCP request `corpus_status` with `provenance=true`. If the list exceeds 64 KiB, export it with the CLI command above.

To append another folder to an existing corpus, use `chatty index ./more-documents --corpus field-manuals --json`.

Managed corpora live under `~/Chatty/corpora` by default (override with `CHATTY_CORPORA_DIR`). For a shared index, use the corpus `attach` subcommand with `--path` and `--read-only`. Confirm the selected name before deleting a corpus with `--yes`. Deletion removes a managed workspace and detaches an attached workspace.

## Research mode

### Collect publications into a named corpus

Preview the source counts, paper budget, titles, and number selected through citations with `chatty corpus create software --seed PMC5480810 --expand references --depth 1 --max-papers 3 --dry-run --json`. Replace `--dry-run` with `--yes` to download and index. For a topic use `--topic "scientific computing"`. Use `chatty corpus add software` with the same selection options to add publications to an existing corpus.

Europe PMC is the default and supplies native full-text JATS. For topic searches, `--sources europepmc,arxiv` takes candidates from each source in turn. The other text-fetch sources are `pmc`, `osti`, `biorxiv`, `medrxiv`, and `chemrxiv`. Their usual credentials and PDF converter settings apply. `--max-papers` covers the whole operation. Topic searches with citation expansion initially reserve half the slots for references or citations. Source match counts can overlap. Explicit seeds use PMC IDs.

A confirmed run saves its selected papers and citation edges in the corpus’s `sources/` directory before downloading JATS. Rerun an interrupted command to finish the saved plan. Check `modes.exact.state` in the result to begin searching while embeddings build. In offline mode (`HF_HUB_OFFLINE=1`), collection returns `offline_mode` with exit 6 before contacting any source.

### Follow a paper claim to its evidence

Survey titles and abstracts, then retrieve passages. Use year filters only when `metadata_columns.papers` includes `year` and the records have publication years.

```bash
chatty search papers "KRAS G12C SOS1 nucleotide exchange" \
  --corpus kras-signaling --limit 20 --json
chatty retrieve "KRAS G12C k_off GDP" \
  --corpus kras-signaling --mode exact --section Methods --limit 10 --max-chars 8000 --json
```

Exact retrieval scans all passages and works well for literal terms such as `k_off`. Hybrid retrieval (the default) combines lexical and semantic matches within a semantic paper shortlist. Check `warnings` and `effective_mode` for a fallback to exact matches, including when LitKit is missing. Use `--mode exact --offset N` with the returned `next_offset` to keep paging. The default text budget is 8,000 characters for search, retrieval and context, and 16,000 for a paper. Adjust it with `--max-chars`. If a section matches nothing, inspect `paper.available_sections` before concluding the evidence is absent.

Pass an `evidence_handle` or `#chunk:N` handle to `context` to read neighboring passages. A bare paper handle needs a separate ordinal. A `#p:N` handle on its own returns the passages on that physical page. To center a window on one passage from the page, add its ordinal. Before quoting a rate or binding affinity, check the conditions, units and table headers, and whether the paper reports the measurement or cites another source.

```bash
chatty context 'pmcid:PMC1234567#chunk:2' --window 2 --corpus kras-signaling --json
chatty paper pmcid:PMC1234567 --corpus kras-signaling --section Methods --tables --max-chars 16000 --json
```

To check which earlier study a passage cites, use `chatty refs HANDLE --corpus NAME --json`. Follow the returned paper handle and inspect its evidence. Preview missing full text with `chatty refs HANDLE --corpus NAME --missing --fetch --max-papers 3 --dry-run --json`. Replace `--dry-run` with `--yes` to acquire the selected references.

For a saved citation, copy the passage’s `evidence_handle` exactly. Its `evidence:v1:` prefix distinguishes it from a location in older readers. It contains the ordinal and a 96-bit SHA-256 digest of the full stored text, even when a response truncates it. An ordinary `handle` such as `pmcid:PMC1234567#chunk:2` names a location in the current index. If a legacy index has missing or repeated ordinals, `context` gives those rows a `#chunk_id:N` handle for lookup and verification in that index. Other article handles can start with `pmid:` or `paper:`. A DOI may be shared by several records. If a DOI lookup returns `ambiguous_identifier`, inspect the candidate paper IDs before citing one.

On a later index, `context` and `paper` check the saved digest. If the passage moved, a `stale_handle` error carries a `use_handle` remedy when exactly one other ordinal contains the original text. If the passage changed, retrieve the source again before citing it. A numeric paper ID also carries a fingerprint of its document metadata so a reassigned row cannot silently change sources. Physical page numbers remain available in the result.

An abstract can have ordinal -1. Read it with `chatty context 'pmcid:PMC1234567#chunk:-1' --window 0 --corpus kras-signaling --json`.

Hybrid and semantic commands reuse the corpus’s model worker across calls. It expires after 60 seconds idle. For several independent questions, put one JSON object such as `{"query":"gauge calibration"}` on each line of a UTF-8 file. Run `chatty retrieve --queries queries.jsonl --corpus kras-signaling --json`. Its `results` array contains the usual response for each query in input order. Limits and text budgets apply to each query. Semantic and hybrid batches load each embedding model once.

Check a quoted claim with `chatty verify HANDLE --quote TEXT --corpus NAME --json`. For several claims, pass `--claims FILE` with one JSON object per line containing `handle`, `quote`, and optionally `value` and `unit`. Inspect the complete report on stdout even on exit 7. Confirm interpretation and attribution against the source.

A result with `"retracted": true` comes from a paper the index marks as retracted. `verify` can still report its quotation as `supported`. Tell the user about the retraction and do not present the finding as current evidence. A missing flag does not establish that a paper stands.

### Trace a citation and check a quotation

In this example, the `optics` corpus contains a review and a lens study. Copy each handle from the JSON into the indicated shell variable.

1. `chatty corpus graph optics --limit 10 --json` — In `edges`, choose a bibliography edge with `in_corpus` true. The review (`citing`) points to the study (`cited`). Save the `cited` handle as `study` (here `study='file:bench.xml'`).
2. `chatty cited-by "$study" --corpus optics --json` — Match `cited_by[].paper.handle` to `citing`. Save a handle from that entry’s `passages` as `mention`. Stop if none is available.
3. `chatty context "$mention" --window 0 --corpus optics --json` — The review says “A short focal length was reported [1].”
4. `chatty refs "$mention" --corpus optics --json` — Confirm that a `references[].paper_handle` matches `$study` before following the citation.
5. `chatty paper "$study" --section Results --corpus optics --json` — Read the original measurement. Save its `chunks[].evidence_handle` as `evidence`.

Check the study’s words, then change one number. Read stdout on both exits.

- `chatty verify "$evidence" --quote 'The focal length was 38 mm.' --corpus optics --json` exits 0. Expect `ok` and `claims[0].supported` true and `quote_match` equal to `exact`.
- `chatty verify "$evidence" --quote 'The focal length was 83 mm.' --corpus optics --json` exits 7. Expect `code` equal to `claim_not_supported`, `supported` false and `missing_numbers` equal to `["83"]`.

When checking a review quotation, `claims[0].citation_context.status` of `passage_only` means the reference is linked to the passage. Inspect the marker in context before attributing a particular sentence to that source.

### Ask for a verified answer

`chatty ask QUESTION --corpus NAME --json` retrieves passages, has Chatty's configured chat model answer from them, and checks every quotation locally. It needs the endpoint that `chatty doctor` checks, and it sends the retrieved passage text to that endpoint. Each entry in `citations` gives the `quote` and the `handle` it rests on, normally an `evidence:v1:` handle, and `verification.claims` gives its verdict in the same order. Add `--extractive` to answer with source sentences or labeled table cells instead of model prose. A multipart question then reports the parts without evidence in `missing_parts`. `--mode` and `--max-chars` (default 16000) bound the passages sent to the model. For a named local file, `coverage` reports how many of its indexed passages reached the model in full and whether the index holds only an abstract. An empty answer still means insufficient evidence.

For `--extractive` or MCP `ask` with `extractive=true`, check `coverage.status` even on exit 7. For one named file, `full` means selectable excerpts covered all indexed text and `partial` means some was missing. `unknown` means coverage could not be established. Check `abstract_only` and `passages_shown_in_full`. Full indexed coverage cannot establish that a fact is absent from the original document.

Exit 7 means a claim failed verification or the passages could not answer. The complete report is still on stdout. Treat the answer as a draft. Before citing it, open each handle with `context` or `paper` and confirm the conditions, units and attribution yourself.

For each unsupported claim, compare the citation with the passage. A missing
`quote_match` calls for the source's exact words. If `table_cell_match` is false,
check the row and the full column heading. A percentage sign in the heading
belongs in `unit`, while `quote` can be just the printed cell. An empty
`conditions[].chunk_ords` means the condition was not found nearby. Copy its
wording from the source and keep the value and condition together. Even a
verified quote can omit a condition the question asked for.

## Handle JSON results and errors

Expect `response_schema_version` 1 on Chatty CLI reports and errors. Older installations omit it. The separate `schema_version` on a corpus identifies its file format. For MCP, read each tool's `outputSchema` and check `isError` even when the result includes an answer or verification report.

Searches with zero matches succeed and report `total_returned: 0`. When a command returns a JSON error, branch on `error.code` and read `error.message` on stderr. Several codes share an exit status.

### Suite exit statuses

Chatty, text-fetch and LitKit use these statuses for their structured CLI errors. Each tool emits the codes relevant to its commands.

| Exit | Error codes | Action |
|---|---|---|
| 1 | `error`, `internal_error`, `checkpoint_unreadable`, `collection_failed`, `corrupt_corpus`, `corrupt_job_record`, `dependency_missing`, `endpoint_error`, `invalid_config`, `invalid_model_response`, `job_record_failed`, `output_too_large`, `scheduler_error`, `scheduler_unavailable`, `source_error` | Read the message and remedies. For an endpoint or model error, run `chatty doctor`. |
| 2 | `invalid_argument`, `usage_error`, `cap_required`, `context_too_small` | Correct the arguments. Supply a fetch cap when required. For a short model context, shorten the question or use a model with a larger context window. |
| 3 | `not_found` | Check the corpus, path, paper handle or chunk ordinal. |
| 4 | `index_not_built` | Build the missing index. |
| 5 | `already_exists`, `ambiguous_identifier`, `collection_in_progress`, `index_in_progress`, `read_only`, `stale_handle`, `stale_job` | Check the target's state. For a stale citation, follow a supplied replacement handle or retrieve and verify the passage again. |
| 6 | `offline_mode` | Use cached models, passages and indices. |
| 7 | `claim_not_supported` | Read the per-claim verdict on stdout. For insufficient evidence, search further or report the gap. |
| 8 | `confirmation_required` | Confirm the intended operation with the user, then rerun with `--yes`. |
| 9 | `rate_limited` | Wait before retrying the service. |
| 10 | `auth_required` | Check the API key and credentials. |
| 11 | `network_error` | Check connectivity, the endpoint URL and TLS settings before retrying. |
| 12 | `endpoint_incompatible` | Read the failed check in the doctor report. |
| 130 | `interrupted` | The operation was interrupted. Check saved progress before resuming. |

The doctor command writes its report to stdout even when `ok` is false, and exits with the status of the code its failure matches: 0 when the checks pass, 1 for missing configuration or retrieval setup, 10 for an authentication failure, 11 for a connection, TLS or other unexpected failure and 12 when the endpoint rejects the test chat request (404 or another HTTP error). The failed check in the report says which. An unknown corpus produces a `not_found` error on stderr.

## Local document examples

Retrieve the historical passage about household stoves, then read the physical page returned by retrieval.

```bash
chatty retrieve '"Black Beauties"' --corpus demo --mode exact --limit 3 --json
chatty context 'file:gosling-los-alamos-excerpt.pdf#p:26' --corpus demo --json
```

The page handle `file:gosling-los-alamos-excerpt.pdf#p:26` opens physical page 26 of the bundled Gosling excerpt. That is physical page 77 of the original report. For a citation that must survive reindexing, keep the returned `evidence_handle`.

```bash
chatty verify 'file:gosling-los-alamos-excerpt.pdf#p:26' --quote 'used hotplates instead' --corpus demo --json
```

For a Markdown policy, inspect the heading that sets the prerequisites or exceptions. For example, if the corpus also contains `field-policy.md` with an `## Installation` heading, read that section and cite its returned `#chunk:` handle. Omit the section filter to discover headings in `paper.available_sections`.

```bash
chatty paper file:field-policy.md --corpus field-manuals --section Installation --max-chars 4000 --json
```
