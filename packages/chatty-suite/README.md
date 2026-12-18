# Chatty Suite

Collect, index and search scientific papers and your own documents. This
metapackage installs three applications together.

| Command | Distribution | What it does |
| --- | --- | --- |
| `chatty` | [chatty-cli](https://github.com/lanl/chatty) | Search collections, check citations, chat in the terminal and serve MCP tools |
| `text-fetch` | [chatty-text-fetch](https://github.com/lanl/text-fetch) | Collect papers and convert PDF, Markdown and text files to JATS XML |
| `litkit` | [chatty-litkit](https://github.com/lanl/litkit) | Build indexes and retrieve passages |

Start with `chatty --help` or run `chatty skill` for the agent guide.
There is no separate `chatty-suite` command or Python module.

The metapackage pins the three applications and requests indexing, MCP,
Docling and OCR support. Your Python installer resolves third-party packages.
Linux installations may pull in CUDA libraries. Models and system tools such as
Tesseract are separate. For the tested CPU runtime and managed Python, use the
[GitHub installer](https://github.com/lanl/chatty#installation).

[Documentation and quick start](https://lanl.github.io/chatty/)
