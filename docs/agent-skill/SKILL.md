---
name: chatty-literature
description: Safe, auditable scientific literature search, named corpus management, and progressive evidence retrieval using the chatty-suite structured --json CLI.
---

# Chatty Suite Literature & Corpus Workflow

Use this skill whenever you need to inspect local scientific corpora, index new literature, or cite primary mechanistic/biochemical evidence (rate constants, binding affinities, mutations, assay conditions, equations, tables) with verifiable handles.

Always pass `--json` for machine-readable stdout. Never run interactive `chatty chat` inside an automated agent session.

## 1. Reuse Existing Corpora First

Before creating a corpus or fetching new papers, inspect what is already available:

```bash
chatty corpus list --json
chatty corpus status <name> --json
chatty doctor --retrieval --corpus <name> --json
```

- All corpora share one Hugging Face model cache (`${HF_HOME:-~/.cache/chatty-suite/hf_cache}`), so models are downloaded once.
- Local corpora live under `~/Chatty/corpora/<name>/` (configurable via `corpora_dir` / `CHATTY_CORPORA_DIR`) with strict on-disk isolation (`corpus.json`, `sources/`, `tars/`, `sqlite/`, `indices/`).
- Attached corpora (`chatty corpus attach <name> --path <dir> --read-only`) point to shared or HPC-built indices. Never attempt to write to or index into a `read_only` corpus.
- Always pass `--yes` with `chatty corpus delete <name> --yes --json` (without `--yes`, non-interactive invocations fail fast with `confirmation_required`). Deleting an attached corpus only detaches it and preserves external files.

## 2. Dry-Run & Cap Online Fetches Before Downloading

When acquiring online literature with `text-fetch` into a corpus's `sources/` or `tars/` directory:

1. **Always preview first** with `--dry-run --json` and inspect matched paper counts and sample titles before downloading.
2. **Enforce hard caps** (`--max-papers`, `--max-expansion`) so broad queries (e.g., `"HIV"`, `"immunology"`) never trigger runaway downloads.
3. **Pass `--yes`** for non-interactive confirmation when downloading after a verified dry-run.

`--json` and `--max-papers` arrive with lanl/text-fetch#70. Check `text-fetch fetch --help` first. Older releases cap downloads with `--max-results` and `--max-expansion`, and preview only Europe PMC citation expansion with `--dry-run`.
4. **Respect air-gapped / offline environments:** if `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` is set, network fetches and `chatty models --download` fail fast with an `offline_mode` error (exit code `6`). Local `chatty index` (with cached models), `chatty search`, `chatty retrieve`, `chatty context`, and `chatty paper` remain fully operational offline.

## 3. Progressive-Disclosure Evidence Retrieval

Do **not** cite kinetic parameters, equations, or experimental claims from a single short snippet. Follow this four-stage drill-down:

### Stage 1 — Survey Candidate Papers
```bash
chatty search papers "KRAS G12C SOS1 nucleotide exchange" \
  --corpus kras-signaling --limit 20 --json
```

`--year-from` and `--year-to` need publication years in the index, which LitKit records once lanl/litkit#46 lands. Check `metadata_columns` in `chatty corpus status <name> --json`: without a `year` column the filters match no papers and say so in `warnings`.

### Stage 2 — Retrieve Scored Passages (Hybrid or Exact)
Use `--mode exact` for biochemical/physics tokens (`G12C`, `SOS1`, `SHP-2`, `k_off`, `Kd`, `pTyr`) or when running without FAISS/LitKit; use `--mode hybrid` (the default) for combined semantic + lexical recall. Hybrid ranks exact matches only within the semantic paper shortlist; `--mode exact` scans every passage, which is slow on very large corpora. Bound payloads with `--limit` and `--max-chars`:

```bash
chatty retrieve "KRAS G12C k_off GDP" \
  --corpus kras-signaling --mode hybrid --section Methods \
  --limit 10 --max-chars 8000 --json
```

### Stage 3 — Expand Neighboring Chunk Context
Before quoting a number or claim, inspect surrounding chunks (`ord - window .. ord + window`) to check assay conditions, temperature, buffer, cell line, or caveats:

```bash
chatty context <paper-id-or-handle> <chunk-ord> \
  --window 2 --corpus kras-signaling --json
```

### Stage 4 — Inspect Full `Methods` and Extracted Tables
Before citing kinetic constants, parameter values, or equations in a model (e.g., BioNetGen, SBML, ODEs), inspect the paper's `Methods` section and tables directly:

```bash
chatty paper pmcid:PMC1234567 \
  --corpus kras-signaling --section Methods --tables --max-chars 16000 --json
```

## 4. Verifiable Citation Handles

Every chunk returned by `retrieve`, `context`, and `paper` carries a stable `handle`:
- Published articles: `pmcid:PMC...#chunk:<ord>`, `pmid:<pmid>#chunk:<ord>`, or `doi:<doi>#chunk:<ord>`
- Local documents/PDFs: `file:<relative/path.pdf>#p:<page>` (or `file:<path>#chunk:<ord>`)

Citation rules:
- Attach the exact returned `handle` to every quantitative parameter, biochemical rule, or factual claim in your output or model annotations.
- Never invent or guess handles; copy them verbatim from JSON output.
- Verify whether a cited parameter comes from primary experimental measurements in that paper or is quoted from an earlier reference (check the expanded context and `Methods` / tables).

## 5. Error Handling & Deterministic Exit Codes

In `--json` mode, errors are emitted on **stderr** as:

```json
{"error": {"code": "<error_code>", "message": "...", "details": {}}}
```

| Exit Code | Error Code(s) | Meaning / Action |
|---|---|---|
| `0` | — | Success (empty search results return `0` with `total_returned: 0`) |
| `1` | `internal_error`, `dependency_missing`, `corrupt_corpus` | Runtime or missing optional package error (use `--mode exact` if `litkit` is absent) |
| `2` | `invalid_argument`, `confirmation_required` | Fix flags or supply `--yes` |
| `3` | `not_found` | Corpus, paper, or chunk ordinal does not exist |
| `4` | `index_not_built` | Run `chatty index <folder> --corpus <name> --json` first |
| `5` | `already_exists`, `read_only` | Reuse existing corpus or select a writable corpus |
| `6` | `offline_mode` | Network operation blocked while offline; use local cached models/indices |

> **Note (`chatty doctor`):** `chatty doctor --json` emits its full diagnostic report on stdout (even when `"ok": false`) and uses diagnostic exit codes (`0` = ok, `1` = missing config/retrieval setup, `2` = auth failure, `3` = network failure, `4` = API incompatible). Corpus-resolution errors (e.g., unknown `--corpus`) still emit a structured JSON error on stderr with exit code `3` (`not_found`).
