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

1. Check `chatty corpus list --json` for a suitable starting point. Preview a new collection with `chatty corpus create NAME --topic "TOPIC" --max-papers 25 --dry-run --json`. For known papers replace the topic with one or more `--seed PMCID` options. To extend an existing corpus use `chatty corpus add NAME` with the same selection flags.
2. Set a total paper budget. To follow citations add `--expand references,citations --depth 1` or choose a single direction. Review the returned source counts, titles and expansion with the user. Record any requested filters that need manual screening.
3. Once approved, repeat with `--yes` in place of `--dry-run` to collect and index. Online results can change between preview and confirmation. Retain the actual selection and sources. For a local folder use `chatty corpus create NAME --from-folder DIR --dry-run --json` and remove `--dry-run` after approval.
4. Check `chatty corpus status NAME --json` and test retrieval. Follow any scheduled job to completion.

## Deliverable

A named corpus, and a short record of its sources, queries, caps and counts, so it can be rebuilt or updated later.

## Done when

- The corpus indexes cleanly.
- A few test questions return relevant passages.

## Pitfalls

- Broad queries that grow out of control after citation expansion.
- Author searches that pick up other people with the same name.
- Papers without open full text, which arrive as abstracts or not at all.
