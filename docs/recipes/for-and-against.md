# For and against

**Job:** the user gives a claim; return the evidence for it and against it, as the literature stands.

**Needs the suite because:** it requires full text (Results and Methods, not abstracts), searching a whole corpus rather than the first few web results, the citation graph (how later papers received a result), and a checkable citation for every piece of evidence.

## Ask the user

- The claim, in one sentence.
- Scope: which organisms, systems or conditions matter.
- Which corpus: an existing one, or a topic corpus built now (see [build-corpus](build-corpus.md)).
- Optional: key papers the user already knows.

## Route

1. **Search** the corpus for experiments that test the claim, using exact and hybrid search over Results and Methods, with several phrasings. Search explicitly for failures, null results and "in contrast" passages, not only for support.
2. **Follow reception:** if key papers are known, read every passage in the corpus that cites them, to see how later work confirmed, qualified or disputed them.
3. **Sort** each piece of evidence into supports, contradicts or qualifies, and record its method and conditions.

## Deliverable

- **The claim.**
- **Evidence for:** each piece with a handle, method and conditions.
- **Evidence against:** the same.
- **Verdict:** a short paragraph on where the evidence agrees, where it conflicts, and whether different conditions explain the conflicts.

## Done when

- Every piece of evidence has a handle.
- The report names the corpus and search terms, so the user knows what was not searched.

## Pitfalls

- Counting one result many times because many papers repeat it.
- Treating a mention as evidence: "X is thought to…" is not an experiment.
- A one-sided search that finds only support.
- A corpus too narrow to contain the counter-evidence.

## Needs

- Retrieval output that shows which references each passage cites.
- A query for every passage in the corpus that cites a given paper, and a LitKit release with the citation index.
