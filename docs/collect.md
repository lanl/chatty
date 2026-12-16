# Collect papers

![text-fetch — greater roadrunner with a gold heartline](assets/text-fetch-card.svg)

## Start a collection with Chatty

To search and cite papers, start with a named collection. Preview a small
search on Europe PMC. This contacts the catalog and shows candidates
before you commit to downloading papers.

```sh
chatty corpus create optics --topic "adaptive optics" --max-papers 5 --dry-run --json
```

Inspect the titles and limits. When ready, replace `--dry-run` with `--yes`
to download and index the papers. The first build can also download
embedding models. Review the saved papers before drawing conclusions about
coverage. A five-paper sample can miss relevant work.

```sh
chatty corpus create optics --topic "adaptive optics" --max-papers 5 --yes --json
chatty corpus status optics --json
chatty retrieve "adaptive optics" --corpus optics --mode exact
```

If you already have PDFs or notes, [index a folder](laptop-quickstart.md#index-your-own-folder)
instead. To expand a collection from a paper’s references, follow the
[research guide](agent-skill/SKILL.md#collect-publications-into-a-named-corpus).

## Use text-fetch directly

Use `text-fetch` for source-specific queries, downloads or conversion to
JATS XML, the format LitKit reads. For example, preview up to five
preprints in a date range on bioRxiv.

```sh
text-fetch biorxiv fetch --start-date 2024-01-01 --end-date 2024-01-31 --max-papers 5 --out ./papers --dry-run --json
```

The live preview queries the source. For a fully local workflow, follow
the [worked conversion and indexing example](laptop-quickstart.md#advanced-custom-pipelines).
Some PDF workflows use an external GROBID service. Check where your
documents will be sent before choosing a backend.

[Source options and commands](https://github.com/lanl/text-fetch#commands) ·
[Python API](https://github.com/lanl/text-fetch/blob/main/docs/API_REFERENCE.md)
