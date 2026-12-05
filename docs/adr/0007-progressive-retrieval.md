# ADR 0007 — Progressive retrieval in the Chatty suite

## Decision

Agents using the installed suite use `chatty search papers`, `retrieve`, `context` and `paper` with a named corpus and `--json`. Chatty resolves the registry, selects the workspace and owns these commands' result envelopes, text budgets, exit status and remedies. The installed agent guide documents this surface.

LitKit owns the on-disk schema, vector indices, embedding and search primitives. Applications with a workspace path can use its Python APIs or standalone CLI directly. A user of either surface can pass a returned paper or passage handle into the other against the same database. Compare the paper ID, ordinal, physical page and source text when checking that contract.

## Compatibility

Use PMCID, PMID, unique corpus-relative source path, then numeric paper ID for records with a known local ID. Use `#chunk:N` for an ordinal (including an abstract at -1) or `#p:N` for a physical page in a local file. When several papers share a path or the path contains a literal `#`, emit a numeric paper handle and keep the path and page as metadata. More than one chunk can occupy a page. Keep the ordinal returned with a passage when requesting an exact context. A DOI remains searchable. An ambiguous lookup requires the caller to identify the intended row. Numeric paper IDs and chunk ordinals refer to the selected index revision.

Chatty retains its dependency-free SQLite reads for exact retrieval, paper inspection and context. Semantic and hybrid retrieval use the LitKit provider. Calling the four high-level LitKit APIs in place of the existing Chatty commands would change published behavior, including shortlist ranking, section filtering and how tables and abstracts count toward a response budget. Keep those adapters while the public contracts differ. When moving a primitive into LitKit, exercise the installed pair on a common corpus before changing Chatty's implementation.

The installed quickstart tests the common evidence contract against the locked LitKit release. LitKit 0.4.0, in laptop suite 2026.12.3, can emit the same file handle for two different records and truncates filenames at the first literal `#`. When consuming its output, use `paper:<paper_id>` with the returned ordinal to reopen these cases. Both fields appear in every LitKit passage result. LitKit 0.5.0, in laptop suite 2026.12.4, follows the contract above: when several papers share a path or the path contains a literal `#`, it returns `paper:<paper_id>`, with `#chunk:N` for a passage, and keeps the path and page as metadata. A change to a handle or source location must include a cross-package check. Each package's own tests cover its ranking, response budgets and errors.
