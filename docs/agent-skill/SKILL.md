---
name: chatty-corpus
description: Build and search local corpora of scientific papers, manuals, policies and procedures. Use Chatty's JSON CLI to find passages, inspect sections and tables, and cite a source page or chunk.
---

# Search and cite a corpus with Chatty

Use the non-interactive commands below with `--json`. They work without a chat endpoint or API key. The corpus names, paper ID and chunk ordinal in the examples are illustrative. Substitute names from your registry and identifiers from your own search results.

## 1. Choose a corpus

```bash
chatty corpus list --json
chatty corpus status kras-signaling --json
chatty doctor --retrieval --corpus kras-signaling --json
```

Status reports the workspace path, row counts, index readiness and metadata columns. The retrieval diagnostic also checks the embedding models. Exact search needs only the corpus SQLite database, so it can still work when that diagnostic reports missing models or FAISS files.

For a new collection of local PDFs, Markdown or text files, create a named corpus and index the folder. Indexing needs the suite's indexing tools and embedding models.

```bash
chatty corpus create field-manuals --json
chatty index ./documents --corpus field-manuals --json
```

Managed corpora live under `~/Chatty/corpora` by default (override with `CHATTY_CORPORA_DIR`). For a shared index, use the corpus `attach` subcommand with `--path` and `--read-only`. Confirm the selected name before deleting a corpus with `--yes`. Deletion removes a managed workspace and detaches an attached workspace.

## 2. Preview online paper fetches

With text-fetch 0.4.0 or later, preview a search with `text-fetch fetch` and `--dry-run --json`. Inspect the matched and selected counts and sample titles. Set a positive `--max-papers` per source and `--max-expansion` for citation expansion. To download the selected papers, repeat the capped fetch without `--dry-run` and pass `--yes --json`. On older releases, check `text-fetch fetch --help` for supported preview options.

Set `HF_HUB_OFFLINE=1` for offline work. Network fetches then report `offline_mode` (text-fetch exit 4). Local indexing can use previously downloaded models in the shared cache (`HF_HOME`, default `~/.cache/chatty-suite/hf_cache`).

## 3. Follow a paper claim to its evidence

Survey titles and abstracts, then retrieve passages. Use year filters only when `metadata_columns.papers` includes `year` and the records have publication years.

```bash
chatty search papers "KRAS G12C SOS1 nucleotide exchange" \
  --corpus kras-signaling --limit 20 --json
chatty retrieve "KRAS G12C k_off GDP" \
  --corpus kras-signaling --mode exact --section Methods --limit 10 --max-chars 8000 --json
```

Exact retrieval scans all passages and works well for literal terms such as `k_off`. Hybrid retrieval (the default) combines lexical and semantic matches within a semantic paper shortlist. Bound responses with `--limit` and `--max-chars`.

Use the returned `handle` and `chunk_ord` to read neighboring passages. Before quoting a rate or binding affinity, check the conditions, units and table headers, and whether the paper reports the measurement or cites another source.

```bash
chatty context pmcid:PMC1234567#chunk:2 2 --window 2 --corpus kras-signaling --json
chatty paper pmcid:PMC1234567 --corpus kras-signaling --section Methods --tables --max-chars 16000 --json
```

Cite the exact handle from the evidence, such as `pmcid:PMC1234567#chunk:2`. Other article handles can start with `pmid:` or `doi:`.

## 4. Find an instruction in a manual or policy

Retrieve a distinctive instruction, then inspect its section for prerequisites and exceptions. For example, a gauge installation procedure can span several physical pages.

```bash
chatty retrieve "level the base" --corpus field-manuals --mode exact --limit 3 --max-chars 2000 --json
chatty paper file:manuals/gauge.pdf --corpus field-manuals --section Installation --max-chars 4000 --json
```

Copy the passage's returned `handle`, for example `file:manuals/gauge.pdf#p:2`, so the reader can open the cited page. Use the returned `#chunk:` handle for a passage without a recorded page. Choose a section heading from the document's `available_sections`; when headings are unavailable, expand the retrieved chunk with its ordinal.

## 5. Handle JSON results and errors

Searches with zero matches succeed and report `total_returned: 0`. For a failed corpus or retrieval command, read `error.code` and `error.message` from JSON on stderr.

| Chatty exit | Code | Action |
|---|---|---|
| 1 | `internal_error`, `dependency_missing`, `corrupt_corpus` | Inspect the message. Exact mode can query a valid database without LitKit. |
| 2 | `invalid_argument`, `confirmation_required` | Correct the arguments or confirm the intended operation. |
| 3 | `not_found` | Check the corpus, paper handle or chunk ordinal. |
| 4 | `index_not_built` | Index the source documents in the named corpus. |
| 5 | `already_exists`, `read_only` | Reuse the existing corpus or select a writable one. |
| 6 | `offline_mode` | Use cached models and local indices. |

The doctor command writes its report to stdout even when `ok` is false. Its diagnostic exit codes are 0 for success, 1 for missing configuration or retrieval setup, 2 for authentication, 3 for connectivity and 4 for API incompatibility. An unknown corpus produces a `not_found` error on stderr.
