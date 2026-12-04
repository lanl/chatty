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

1. **Gather candidates.** For a new corpus, follow [build-corpus](build-corpus.md), expanding along references. Then search with `--mode exact` and several phrasings, including notation and synonyms. Do not rely on the default hybrid mode: it searches only a shortlist of papers.
2. **Screen.** Sort candidates into real instances and papers that only mention one, first by title and abstract, then by full text for the survivors.
3. **Tabulate.** Fill each row from the paper's Methods, Results or tables. Give each cell a handle. Record whether a value was measured or estimated in the paper, or taken from another paper.
4. **Check recall** against the known list, if there is one.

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

## Needs

- Batch screening with a model from an OpenAI-compatible endpoint (a future ADR).
- Export of every match from exact search, not only the top `--limit`.
- A "papers that cite X" query, and a LitKit release with the bibliography index.
