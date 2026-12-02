# Retrieve your first passage

Use laptop suite 2026.11.4 or later (Chatty 0.4.8, text-fetch 0.3.4 and LitKit 0.3.36). Check with `chatty --version` in a fresh terminal. Run these commands from any directory on an Apple Silicon Mac, Windows x64 laptop, or Linux x86_64/arm64 workstation (Linux requires suite 2026.12.2 or later). Internet access is needed for the initial model download.

## Select a workspace

`chatty workspace` prints the selected path. The default is `Chatty/workspace` in your home directory, outside the replaceable runtime. To use an existing index, set the top-level `rag_workspace` in `~/.config/chatty/config.toml` to its workspace directory (the parent of `indices` and `sqlite`). Use an absolute path, for example `rag_workspace = 'D:\Research library'` on Windows. Chatty uses `CHATTY_RAG_WORKSPACE`, then `LITKIT_WORKSPACE`, then the configured path. The shell commands below give LitKit the same selection.

Start with a folder of Markdown files, UTF-8 text files, or PDFs with a searchable text layer. The commands below use a small folder of all three, installed by `chatty workspace --example` under `example/documents` in the selected workspace. For your own documents, omit `--example` and use your folder as the input to `text-fetch corpus import`. If you already have an index, select its workspace, check the models and skip to retrieval.

**Linux or macOS** (Bash or zsh)

```bash
workspace="$(chatty workspace --example)"
export LITKIT_WORKSPACE="$workspace"
export LITKIT_FORCE_DEVICE=cpu
```

**Windows** (PowerShell)

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$workspace = chatty workspace --example
$env:LITKIT_WORKSPACE = $workspace
$env:LITKIT_FORCE_DEVICE = 'cpu'
```

The remaining commands work in either shell. When opening a fresh terminal for another build, repeat the workspace selection without `--example`.

## Cache the embedding models

```sh
chatty models
chatty models --download
```

SPECTER2 embeds paper titles and abstracts (about 441 MB). All-MPNet-base-v2 embeds passages (about 439 MB). The status lists both models, their cache location, and whether their files are ready. Downloads go under `hf_cache/hub` in the workspace. To share an existing model cache, set `HF_HOME` to the absolute **parent** of its `hub` directory before running these commands. Rerunning the download reuses complete snapshots.

## Import the folder and build the index

```sh
text-fetch corpus import "$workspace/example/documents" --out "$workspace/example/tars/sample.tar.gz"
litkit --build-only --faiss-writer --tar-dir "$workspace/example/tars" --papers-index flat --chunks-index flat
```

The importer walks subfolders and writes a JATS archive. LitKit uses titles and abstracts to shortlist documents, then searches their body passages. You can supply a title and abstract in Markdown or TXT front matter. Otherwise text-fetch derives them from the document. Searchable PDFs work directly. For image-only PDFs, run OCR first to add a text layer. If you already have native JATS, use `text-fetch tarball create --xml-dir YOUR_XML_FOLDER --out YOUR_ARCHIVE.tar.gz` and build from its directory.

## Verify retrieval

```sh
chatty doctor --retrieval
chatty retrieve "How do I level the base?"
```

In the sample results, look for **Rain gauge setup**, the citation **manuals/gauge.pdf, p. 2**, and the passage “Level the base.” Open the second physical page of that file to check the instruction. Markdown and TXT citations show the path relative to the imported folder. Both commands work without API credentials.

Existing indexes still support retrieval. To add filenames, PDF pages and previously omitted short passages to an older index, build a fresh workspace from its source archives with the new suite. Keep the original folder so you can open the cited files.

## Connect an endpoint for chat

Edit the top-level settings in your user configuration (`~/.config/chatty/config.toml`). Create the directory and file if needed. Use your provider's base URL and model ID.

```toml
rag_provider = "litkit"
base_url = "https://api.openai.com/v1"
model = "gpt-4.1"
api_key_file = "~/.config/chatty/api-key"
```

Store the key on its own line in that file. On Linux or macOS, run `chmod 600 ~/.config/chatty/api-key`. To supply the key through `OPENAI_API_KEY`, omit the `api_key_file` setting. If you selected a custom workspace with a shell variable, set `rag_workspace` in the same config to use it in future terminals. Run `chatty doctor` to check local retrieval and endpoint connectivity, then `chatty chat` and ask the same question.
