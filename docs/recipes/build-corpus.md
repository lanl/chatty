# Build a corpus

**Job:** build a topic corpus on demand, for questions or for another recipe.

**Needs the suite because:** it requires searching literature sources with previews and caps, growing the corpus along citations, indexing locally, and keeping a named corpus that can be rebuilt or updated later.

## Ask the user

- The topic, in a sentence.
- Seed papers, if any.
- Date range.
- How far to follow citations: references, citing papers, or both.
- Size cap.
- Optional: favor reviews; authors to include; sources beyond Europe PMC (arXiv, bioRxiv, OSTI, local PDFs).

## Route

1. **Preview** each search with `--dry-run --json`, including the citation expansion options (`--expand`, `--expand-references`, `--expand-citations`) and `--max-expansion`. Expansion works on Europe PMC results only. Report the matches, a sample of titles, and what the caps cut. A preview with expansion saves its plan.
2. **Agree** the caps and expansion with the user before fetching.
3. **Fetch** exactly what was previewed: pass the saved plan to `--from-plan` with `--yes --json`. A search without expansion is fetched by repeating it without `--dry-run`, with `--yes --json`.
4. **Index** into a named corpus.

## Deliverable

A named corpus, and a short record of its sources, queries, caps and counts, so it can be rebuilt or updated later.

## Done when

- The corpus indexes cleanly.
- A few test questions return relevant passages.

## Pitfalls

- Broad queries that grow out of control after citation expansion.
- Author searches that pick up other people with the same name.
- Papers without open full text, which arrive as abstracts or not at all.
