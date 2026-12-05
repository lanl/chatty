# ADR 0009: Chatty Recipes, a Library of Agent Job Guides

- **Status:** Proposed
- **Date:** 2026-12-03
- **Affected Repositories:** `lanl/chatty` (`docs/recipes/`, `src/chatty/cli.py`, `pyproject.toml`, `CONTRIBUTING.md`), `lanl/litkit` (retrieval queries), `lanl/text-fetch` (reference resolution)

## Context

ADR 0006 made the suite usable by AI coding agents: JSON commands, named corpora, and the `chatty-corpus` skill, which teaches an agent *how* to call the tools. It does not tell an agent *what to do* for a user who arrives with a goal such as "I'm reviewing this grant" or "find every model of X".

Users who are not developers do not know what to tell a tool. The agent has to ask the right questions, choose a route through the suite, and know when the job is done. Writing that guidance once, per kind of job, makes common work easy and repeatable.

Many tasks people bring to an agent do not need this suite. A plain agent can summarize one paper or draft prose. The library must show what the suite adds: the work an agent cannot do with web search alone.

## Decision

### 1. One skill, `chatty-recipes`, plus a library of recipes

- A **recipe** is a short guide for one kind of job. The library lives in `docs/recipes/`, one Markdown file per recipe, with `TEMPLATE.md` for new ones.
- `docs/recipes/SKILL.md` defines the `chatty-recipes` skill. It is a menu: one line per recipe saying when to use it. The agent opens a recipe only when the user's goal matches it, so the library can grow without crowding the agent's context.
- Recipes refer to the `chatty-corpus` skill for command details instead of repeating them.

### 2. Recipes are guidelines, not scripts

A recipe tells the agent what to ask, which route usually works, what to deliver, and what goes wrong. The agent adapts it to the user. Every recipe has the same short sections:

| Section | Content |
|---|---|
| Job | One sentence: what the user wants |
| Needs the suite because | The suite capabilities the job depends on (section 3) |
| Ask the user | The few things the agent needs before starting |
| Route | The usual path through the suite |
| Deliverable | What the user gets |
| Done when | Checks the agent can run itself |
| Pitfalls | What usually goes wrong |
| Needs | Suite features the recipe relies on that are not yet released, if any |

Demos are not part of a recipe. A recipe stays generic; a worked demonstration lives in `docs/demos/`, which is created with the first demonstration.

### 3. A recipe must need the suite

A recipe is admitted when its job depends on at least one of these capabilities:

1. **Completeness:** exact search over every passage of a corpus, up to all of PMC OA, so the agent can count and can show that something is absent.
2. **Full text:** sections, tables and equations, not only abstracts.
3. **Citation graph:** corpora grown along references and citations, and passages that record which references they cite.
4. **Checkable citations:** a handle for every passage (`pmcid:PMC…#chunk:N`, `file:…#p:N`).
5. **Private and offline use:** local indexing and retrieval with no LLM endpoint, OCR, offline operation on air-gapped systems (LitKit's Charliecloud container today; a suite container is proposed in ADR 0005), and OSTI technical reports.
6. **Lasting, shared corpora:** named corpora that persist, can be attached read-only by a group, and can be rebuilt or updated from saved plans.

A few everyday recipes that use only some of these are welcome, to show the range of documents the suite handles, including manuals, policies and procedures.

### 4. Three featured recipes

The library starts with three recipes, each with a planned demonstration. Others can be added later under the rules above.

They rest on a foundation recipe, **`build-corpus`**, which builds a topic corpus on demand: it asks for the topic, seeds, date range, citation depth and size cap, previews the search before fetching, expands along citations and indexes a named corpus. The featured recipes use it when no suitable corpus exists, and two of their demonstrations start by building one.

- **`census`** finds every instance of something in a corpus, such as every model of a system or every reported value of a quantity, and tabulates it with a handle in every cell. Demonstration: every within-host viral dynamics model in PMC OA, sorted by virus and formalism, together with every reported estimate of the virion clearance rate constant *c*.
- **`reference-check`** checks a manuscript's reference list before submission: every reference exists, its bibliographic details are correct and verified against authoritative records, and it is relevant to the sentence that cites it. Fabricated or garbled references in a submitted paper or preprint now carry real consequences for authors. Demonstration: a draft preprint on a network simulator, checked against a corpus built on demand from its references and from papers on SBML, BioNetGen, PEtab and other simulators.
- **`for-and-against`** takes a claim and returns the evidence for it and against it as the literature stands, with a handle for each piece of evidence and the conditions under which it was obtained. Demonstration: the claim that follicular dendritic cells, or latently infected cells, are the key viral reservoir preventing a cure for HIV.

### 5. Recipes ship with Chatty

The recipes are installed with Chatty, like `chatty-corpus`, so an agent on an air-gapped machine has them. `chatty skill` gains a way to write the `chatty-recipes` skill folder (its `SKILL.md` and recipe files) to a path the user chooses.

### 6. Outside contributors can add recipes

`CONTRIBUTING.md` explains how to propose a recipe: copy the template, show that the job needs the suite, test the intake with an agent on a small public corpus, and sign off commits.

## Feature gaps found by the recipes

The table distinguishes commands available on `main` from work still needed for the recipes.

| Gap | Repository | Recipe and reason | Status |
|---|---|---|---|
| Batch screening: run a model from an OpenAI-compatible endpoint, such as an open-weight model on a GPU node, over a list of candidate papers with written criteria | `chatty` | `census`: screening tens of thousands of abstracts is the costly step. A batch command keeps it out of the agent's own loop and off a commercial model. | Open; to be decided in its own ADR |
| Export every match from exact and lexical search, not a capped top list | `chatty`, `litkit` | `census`: a census needs the full candidate list. Current commands return at most `--limit` results with no paging. | Open |
| Find the papers that cite a given paper, and every passage that cites it | `chatty`, `litkit` | `census`: finds papers that cite a field's foundational work without using its keywords. `for-and-against`: shows how later papers received a key result. | `chatty cited-by` is on `main` (#113, #125) |
| Show each passage's citations, resolved to the cited paper's identifiers and to its handle when that paper is in the corpus | `chatty`, `litkit` | `for-and-against`: tells a passage reporting its own result from one repeating another paper's, and lets the agent follow it. | `chatty refs` is on `main` (#113, #125). Adding citations to `retrieve` output is still open. |
| Find papers that share many references with a given list | `chatty`, `litkit` | `reference-check`: finds closely related papers the manuscript does not cite. | The overlap can be computed from `chatty corpus graph` on `main` (#113, #125). |
| Resolve a list of references against authoritative records (Crossref, PubMed, Europe PMC), reporting field-by-field differences and retraction status | `text-fetch` | `reference-check`: verifying bibliographic details is the core of the recipe. | Open |
| Build a topic corpus with one Chatty command | `chatty`, `text-fetch` | `build-corpus`: one budget across sources and citation expansion, with a preview. | `chatty corpus create --topic` is on `main` (#108, #125) |
| A LitKit release that includes the bibliography and citation-marker index | `litkit` | All three recipes: the index was merged after LitKit 0.4.0. | Released in LitKit 0.5.0, in laptop suite 2026.12.4 (lanl/litkit#63) |
| A PMC OA index | infrastructure | `census`: the demonstration runs over all of PMC OA, built with LitKit's multi-node SLURM build (ADR 0005). | Open |

## Consequences

### Positive

- Users get guided through common jobs without knowing the suite's commands.
- Each recipe states what the suite adds, which keeps the library focused and makes the case for the suite in talks and documentation.
- Recipes expose missing features early, as the `census` recipe did.

### Trade-offs and follow-up work

- Recipes can drift from the CLI. Each recipe's commands should be checked in CI the way the `chatty-corpus` examples are.
- Recipe quality depends on review. The template and contribution rules keep recipes short and comparable.
- Gaps marked open become issues under lanl/chatty#65; the others are tracked by their pull requests.
