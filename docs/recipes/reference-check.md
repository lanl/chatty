# Reference check

**Job:** before submission, verify every reference in a manuscript: it exists, its bibliographic details are correct, and it is relevant to the sentence that cites it.

**Needs the suite because:** it requires the full text of cited papers, a checkable citation for every relevance verdict, the citation graph (for suggestions), and local processing for unpublished manuscripts.

## Ask the user

- The manuscript (PDF, LaTeX or Word), and its `.bib` file if there is one.
- The citation style.
- Whether the manuscript may be sent to an external LLM endpoint, or must stay local.
- Optional: whether to suggest references.

## Route

1. **Extract** the references and the sentences that cite each one.
2. Compare each reference manually with a supplied record or, with permission, look up its identifiers in Crossref, PubMed or Europe PMC. Keep manuscript text private. Compare authors, title, year, journal, volume, pages and DOI. Check retraction status separately. Mark unavailable checks as unverified. The suite has no automated authoritative resolver.
3. **Fetch** the open-access full text of the cited papers into a corpus. For suggestions, add a topic corpus on the manuscript's subject (see [build-corpus](build-corpus.md)).
4. Search the cited paper for evidence for each citing sentence. Inspect the surrounding text with `chatty context`. Use `chatty verify` for quotations and judge relevance separately.
5. **Suggest** (optional):
   - **Replacement:** a cited paper does not support its sentence, and another paper in the corpus does.
   - **Citation needed:** a sentence makes a factual claim without a citation, and a paper in the corpus supports it.
   - **Possibly missed:** compare the manuscript bibliography with each paper’s outgoing edges from `chatty corpus graph NAME --json`, following `next_offset` with `--offset`. Look for uncited papers sharing many references.

## Deliverable

One row per reference:

- **Status:** verified, corrected (with each wrong field shown), not found, or unverified with a reason.
- **Relevance:** supported (with a handle), not supported, or abstract only when the full text is not open access.

Suggestions, if requested, follow in a separate section, each with a handle and its own verification status.

## Done when

- Every reference marked verified cites an authoritative record ID.
- Every relevance verdict has a handle or a stated reason why there is none.
- Every suggested reference has passed the same verification as the author's references.

## Pitfalls

- Legitimate variants in bibliographic details: online-first year and issue year, article numbers instead of pages, abbreviated and full journal names, name spellings and initials. Flag a difference as an error only when no authoritative record supports the author's version.
- One reference cited in several places for different reasons. Judge each citing sentence on its own, and accept every legitimate purpose: support for a claim, a method or software used, a data source, background or a review, an example ("e.g."), a contrasting view ("in contrast to"), or credit for an idea. A group citation ("[3–7]") can support a sentence together, without each paper supporting all of it.
- Preprint and published versions of the same paper.
- Books, software and datasets without DOIs.
- Different papers with the same title.
- Treating "not found" as fabricated. The reference may just be obscure; flag it for the author.
- Suggesting a reference from memory instead of from the corpus. Never do this: it is how fabricated references get into papers.
- Mixing suggestions into the check. Keep the verification result separate so the author can act on it alone.
