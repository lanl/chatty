# Census

**Job:** find every instance of something in the literature, such as every model of a system or every reported value of a quantity, and tabulate it.

**Needs the suite because:** it requires completeness (exact search over every passage), full text and tables, the citation graph, and a checkable citation for every entry.

## Ask the user

- What to find, and where the scope ends.
- How to categorize the results.
- What to record for each entry.
- Which corpus: an existing one (such as a PMC OA index) or a new topic corpus.
- Optional: a known list (a review's table, papers the user knows are in scope) to measure recall.

## Route

1. For a new corpus, follow [build-corpus](build-corpus.md). Write one exact search per line in `terms.txt`, including synonyms and notation. Write `fields.json` as an object mapping each field name to a description. Each extracted field must occur in its supporting quote. Use the names `value` and `unit` for measurement checks.
2. Count unique candidate passages and papers before screening.

   ```sh
   chatty census "QUESTION" --corpus NAME --terms terms.txt --schema fields.json --out census --dry-run --json
   ```

3. Repeat without `--dry-run` to send each matching passage to the configured model. Supply the screening scope with `--include-rule`, for example `--include-rule "Include author-measured slit widths and aperture widths. Exclude measurements quoted from other reports."` Search terms find candidates. The inclusion rule tells the screener which candidates qualify. The rule is recorded in `report.json` for external reviewers as well. Use a fresh output directory when changing the rule. Add `--max-passages N` to cap new screening decisions per invocation. The command pages each exact search to completion, merges overlapping hits, verifies quotations, values and units, and keeps exclusions and failed extractions with reasons. Rerunning with the same question, terms, fields and directory resumes the sweep. After indexing new documents, rerun to include new or changed evidence.
4. Without an endpoint, or with `--candidates-only`, read pending passages from `census/ledger.jsonl`. For each passage, write one line to a separate decisions JSONL with its `evidence_handle`, a `reason`, and a `rows` list. Each extracted row has a `quote` and a `fields` object. An empty list records an exclusion. A row with `"retracted": true` comes from a paper the index marks as retracted, so say in the reason how you treated it. Repeat the command with `--decisions decisions.jsonl --candidates-only` to verify and record the decisions. A `needs_decision` passage had an interrupted model request and needs the same manual resolution.
5. Supply `--known known.txt` with one distinct paper handle or expected `value` per line. The report credits exact matches in accepted rows. Use `chatty refs` and `chatty cited-by` to check whether a reported value originated in another paper.

## Deliverable

A table with a handle in every cell, sorted into the user's categories, and a short report: the corpus and search terms used, recall, exclusions with reasons, and blind spots.

## Done when

- Every row has a handle showing that the paper contains the instance.
- Recall is reported, or the report says why it could not be measured.

## Pitfalls

- Look-alike hits: the same word or symbol meaning something else.
- Duplicates: one model or value reported under different names, or repeated by later papers.
- Values copied from another paper counted as new ones.
- What the corpus cannot see: papers outside it, supplements, figures.
