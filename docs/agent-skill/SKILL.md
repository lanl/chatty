---
name: chatty-corpus
description: Build and search local corpora of scientific papers, manuals, policies and procedures. Use Chatty's JSON CLI to find passages, inspect sections and tables, and cite a source page or chunk.
---

# Search and cite a corpus with Chatty

For the installed suite, use the Chatty commands below with `--json`. They resolve the named corpus and return passages in the format used by this guide. LitKit also provides lower-level commands for direct workspace access. They work without a chat endpoint or API key. The corpus names, paper ID and chunk ordinal in the examples are illustrative. Substitute names from your registry and identifiers from your own search results.

## Choose a corpus

For an offline first session, run `chatty corpus create demo --example --json`. The four bundled documents have source and license records in `corpus.json`. Use `chatty retrieve '"numerical value and the unit symbol"' --mode exact --corpus demo --json` to find the NIST spacing rule at `file:nist-sp811.pdf#p:28`. Search for `"a README file"` to find Wilson and colleagues' advice in PMC5480810.

```bash
chatty corpus list --json
chatty corpus status kras-signaling --json
chatty doctor --retrieval --corpus kras-signaling --json
```

Status reports the corpus mode, workspace path, row counts, index readiness and metadata columns. The retrieval diagnostic also checks the embedding models. Exact search needs only the corpus SQLite database, so it can still work when that diagnostic reports missing models or FAISS files.

For a new collection of local PDFs, Markdown or text files, create a named corpus and index the folder. This example uses searchable PDFs, so the fast PDF backend is sufficient. Indexing needs the suite's indexing tools and embedding models.

```bash
chatty corpus create field-manuals --json
chatty index ./documents --corpus field-manuals --pdf-backend fast --json
```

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

Exact retrieval scans all passages and works well for literal terms such as `k_off`. Hybrid retrieval (the default) combines lexical and semantic matches within a semantic paper shortlist. Bound responses with `--limit` and `--max-chars`.

Use the returned `handle` and `chunk_ord` to read neighboring passages. Before quoting a rate or binding affinity, check the conditions, units and table headers, and whether the paper reports the measurement or cites another source.

```bash
chatty context pmcid:PMC1234567#chunk:2 2 --window 2 --corpus kras-signaling --json
chatty paper pmcid:PMC1234567 --corpus kras-signaling --section Methods --tables --max-chars 16000 --json
```

To check which earlier study a passage cites, use `chatty refs HANDLE --corpus NAME --json`. Follow the returned paper handle and inspect its evidence. Preview missing full text with `chatty refs HANDLE --corpus NAME --missing --fetch --max-papers 3 --dry-run --json`. Replace `--dry-run` with `--yes` to acquire the selected references.

For a saved citation, copy the passage’s `evidence_handle` exactly. Its `evidence:v1:` prefix distinguishes it from a location in older readers. It contains the ordinal and a 96-bit SHA-256 digest of the full stored text, even when a response truncates it. An ordinary `handle` such as `pmcid:PMC1234567#chunk:2` names a location in the current index. Other article handles can start with `pmid:` or `paper:`. A DOI may be shared by several records. If a DOI lookup returns `ambiguous_identifier`, inspect the candidate paper IDs before citing one.

On a later index, `context` and `paper` check the saved digest. If the passage moved, a `stale_handle` error carries a `use_handle` remedy when exactly one other ordinal contains the original text. If the passage changed, retrieve the source again before citing it. A numeric paper ID also carries a fingerprint of its document metadata so a reassigned row cannot silently change sources. Physical page numbers remain available in the result.

An abstract can have ordinal -1. Put options first and use the end-of-options marker before its handle and ordinal, for example `chatty context --window 0 --corpus kras-signaling --json -- 'pmcid:PMC1234567#chunk:-1' -1`.

Hybrid and semantic commands reuse the corpus’s model worker across calls. It expires after 60 seconds idle. For several independent questions, put one JSON object such as `{"query":"gauge calibration"}` on each line of a UTF-8 file. Run `chatty retrieve --queries queries.jsonl --corpus kras-signaling --json`. Its `results` array contains the usual response for each query in input order. Limits and text budgets apply to each query. Semantic and hybrid batches load each embedding model once.

Check a quoted claim with `chatty verify HANDLE --quote TEXT --corpus NAME --json`. For several claims, pass `--claims FILE` with one JSON object per line containing `handle`, `quote`, and optionally `value` and `unit`. Inspect the complete report on stdout even on exit 7. Confirm interpretation and attribution against the source.

## Handle JSON results and errors

Searches with zero matches succeed and report `total_returned: 0`. For a failed corpus or retrieval command, read `error.code` and `error.message` from JSON on stderr.

| Chatty exit | Code | Action |
|---|---|---|
| 1 | `internal_error`, `dependency_missing`, `corrupt_corpus` | Inspect the message. Exact mode can query a valid database without LitKit. |
| 2 | `invalid_argument`, `confirmation_required` | Correct the arguments or confirm the intended operation. |
| 3 | `not_found` | Check the corpus, paper handle or chunk ordinal. |
| 4 | `index_not_built` | Index the source documents in the named corpus. |
| 5 | `already_exists`, `read_only`, `ambiguous_identifier` | Use an existing or writable corpus as appropriate. Resolve an ambiguous identifier before citing. |
| 6 | `offline_mode` | Use cached models and local indices. |
| 7 | `claim_not_supported` | Read the per-claim verdict and correct the citation before reporting. |

The doctor command writes its report to stdout even when `ok` is false. Its diagnostic exit codes are 0 for success, 1 for missing configuration or retrieval setup, 2 for authentication, 3 for connectivity and 4 for API incompatibility. An unknown corpus produces a `not_found` error on stderr.

## Local document examples

Retrieve a distinctive instruction and expand it using the returned handle and chunk ordinal. In the laptop quickstart's `manuals/gauge.pdf`, “Level the base.” is on physical page 2.

```bash
chatty retrieve "level the base" --corpus field-manuals --mode exact --limit 3 --max-chars 2000 --json
chatty context file:manuals/gauge.pdf#p:2 1 --window 1 --corpus field-manuals --json
```

Copy `file:manuals/gauge.pdf#p:2` from the matching passage so the reader can open the cited page. PDFs can have page numbers even when their headings were not indexed.

Before reporting a quotation, check it at the cited location. Prefer the saved `evidence_handle` for citations that must survive reindexing. This example checks the physical page directly.

```bash
chatty verify 'file:manuals/gauge.pdf#p:2' --quote 'Level the base.' --corpus field-manuals --json
```

For a Markdown policy, inspect the heading that sets the prerequisites or exceptions. For example, if the corpus also contains `field-policy.md` with an `## Installation` heading, read that section and cite its returned `#chunk:` handle. Omit the section filter to discover headings in `paper.available_sections`.

```bash
chatty paper file:field-policy.md --corpus field-manuals --section Installation --max-chars 4000 --json
```
