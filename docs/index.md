# Chatty Suite

![Chatty Suite. Collect, index, and search documents with citations.](assets/chatty-suite-card.svg)

Search a folder of documents or collect papers from the literature. Open
the page behind a result, read the surrounding paragraphs, and check a
quotation before you cite it. You can do all three without a chat model.

[Install Chatty Suite](install.md){ .md-button .md-button--primary }
[Try the offline example](laptop-quickstart.md){ .md-button }

## Start with a question

What did Los Alamos residents call the *Black Beauties*? The suite includes
excerpts from two history books in a small, pre-indexed collection. Run these commands
after installation.

```sh
chatty corpus create demo --example
chatty retrieve '"Black Beauties"' --corpus demo --mode exact
```

The kitchen photograph’s caption on page 26 of the Gosling PDF identifies the stoves.
[Open the page and check the caption](laptop-quickstart.md#find-a-passage-offline),
then [index your own folder](laptop-quickstart.md#index-your-own-folder).

## Three tools, one installation

<div class="suite-tools" markdown>

![Steller’s jay](assets/chatty-suite.svg)
**[Chatty](retrieval.md)** manages your collections, searches the index
and checks citations. Run `chatty chat` for the [terminal chat interface](terminal.md)
or use [JSON and MCP](agents.md) from an agent.

![Greater roadrunner](assets/text-fetch.svg)
**[text-fetch](collect.md)** finds papers, follows citations and converts
local documents into structured XML. Use it directly to control acquisition
and conversion.

![Great horned owl](assets/litkit.svg)
**[LitKit](litkit.md)** indexes papers and passages. Use it directly to
query an existing workspace or build an index on a cluster.

</div>

The [installation guide](install.md) follows the published release. The
reference pages track the development branch. Run `chatty skill` for the
guide that matches your installed Chatty.
