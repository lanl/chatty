# Use LitKit directly

![LitKit — great horned owl with a gold heartline](assets/litkit-card.svg)

For a named collection, use [Chatty search](retrieval.md). LitKit is
useful when you want to manage the underlying workspace yourself. Its
semantic search ranks papers first and then finds passages within the
shortlist. Exact search examines the indexed text for literal terms.

## Search an existing workspace

Run `chatty workspace --corpus demo` to find the directory of the
[example collection](laptop-quickstart.md). Replace `PATH` below with
the printed directory. Quote it if it contains spaces.

```sh
litkit search-passages "hotplates" --workspace "PATH" --mode exact --max-chars 2000 --json
```

Take `evidence_handle` and `ord` from the same hit and use them for
`HANDLE` and `ORD`. Check the neighboring passages before quoting.

```sh
litkit chunk-context "HANDLE" ORD --workspace "PATH" --window 2 --json
```

If the text changes, a saved handle can become stale. Check the replacement
passage and surrounding text before reusing a citation.

## Build a custom index

The [standalone pipeline](laptop-quickstart.md#advanced-custom-pipelines)
imports two PDFs with text-fetch, builds a LitKit index and checks it with
Chatty. For larger jobs see the [cluster guide](https://github.com/lanl/litkit/blob/main/LITKIT_CLUSTER_GUIDE.md).
Remove duplicate documents before indexing your own archives.

[Command reference](https://github.com/lanl/litkit#cli-reference) ·
[Python retrieval API](https://github.com/lanl/litkit#progressive-retrieval)
