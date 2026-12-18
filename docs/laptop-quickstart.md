# Find and check your first passage

## Find a passage offline

Open a terminal where the installed `chatty` command is available. Run these two commands. The first creates a named corpus with two PDFs and a prepared index. The second searches it. Both work offline, with an empty model cache.

```sh
chatty corpus create demo --example
chatty retrieve '"Black Beauties"' --corpus demo --mode exact
```

Look for `gosling-los-alamos-excerpt.pdf, p. 26` and the words **“used hotplates instead.”** The first command prints the directory it created. Inside that directory, open `sources/gosling-los-alamos-excerpt.pdf` and go to **physical page 26** (page 77 in the original PDF). The kitchen photograph’s caption identifies the Black Beauties as antiquated stoves.

Run `chatty workspace --corpus demo` to print the directory again. If you already created this demo, start with the search command. If another collection owns the name `demo`, choose a fresh name and use it in both commands.

## Ask the same question with a model

With Chatty 0.7.0 or later, you can have a model choose an excerpt and Chatty check its quotation against the indexed text. Start your OpenAI-compatible endpoint and put its base URL, model ID and credentials in `~/.config/chatty/config.toml`. Create the directory and file if needed. This example uses Gemma 4 loaded in LM Studio with an 8,192-token context window and local authentication disabled.

```toml
base_url = "http://127.0.0.1:1234/v1"
model = "google/gemma-4-26b-a4b"
api_key = "local"
context_window = 8192
```

For an authenticated endpoint, use your provider’s model ID, base URL and `api_key_file` pointing to a file containing your key on its own line. On Linux or macOS, restrict access with `chmod 600 /path/to/your/key-file`. Set the context window to the loaded model’s limit. You can set `reasoning_effort` to override the endpoint’s default. [Endpoint configuration](configuration.md)

```sh
chatty ask "What were the Black Beauties in Los Alamos kitchens?" --corpus demo --mode exact --extractive
```

Look for **“antiquated stoves, nicknamed Black Beauties”**, a numbered citation and `(supported)` beside the quoted source text. Compare it with the same caption on page 26. If Chatty reports insufficient evidence, the offline search above still lets you check the source yourself.

## Index your own folder

Run the single command below from the directory containing a folder named `papers`. Chatty Suite releases 2026.12.5 and earlier lack `--from-folder`, so with those run `chatty corpus create my-papers` followed by `chatty index ./papers --corpus my-papers` instead. Put a searchable PDF, Markdown or text file in that folder first, or copy the Gosling PDF from the demo to reproduce the counts below. Use your actual folder path if it has another name. The first build downloads two embedding models (about 880 MB total). It works independently of the chat endpoint.

```sh
chatty corpus create my-papers --from-folder ./papers
```

With just the Gosling PDF, the indexer reports `1 document, 45 searchable passages (1 new source document).` To search that index, run `chatty retrieve "your search terms" --corpus my-papers --mode exact`.

## Explore more of the prepared demo

F. G. Gosling’s 31-page selection covers the Einstein letter, daily life at Oak Ridge, Hanford and Los Alamos, and the transition to the civilian Atomic Energy Commission. Edith C. Truslow’s 70-page selection covers land acquisition and the town’s housing, services, schools, recreation and personnel.

| Search | What to look for |
| --- | --- |
| `chatty retrieve '"Black Beauties"' --corpus demo --mode exact` | Why residents used hotplates in their kitchens. Gosling selection p. 26, original PDF p. 77. |
| `chatty retrieve '"ice skating pond"' --corpus demo --mode exact` | Two campsites that came with the Ranch School. Truslow selection p. 59, original PDF p. 105. |
| `chatty retrieve '"Pee Wee PX"' --corpus demo --mode exact` | What the town’s smaller post exchange sold. Truslow selection p. 43, original PDF p. 87. |

The prepared Los Alamos collection is included starting with Chatty Suite 2026.12.4. Suite 2026.12.3 has the [rain-gauge quickstart](https://github.com/lanl/chatty/blob/3612d5be0421546940b5701525a4d8cb9f212e5a/docs/laptop-quickstart.md).

## Rebuild the demo with OCR

The [suite installer](https://github.com/lanl/chatty#installation) includes the indexing tools. From a checkout, install them with `uv sync --locked --python 3.12 --extra index` and activate the environment. Install Tesseract with English language data. Run the commands below from a fresh workspace. Chatty reads Gosling’s digital PDF, then runs OCR on the original page images in the Truslow selection. That scan already has an old text layer that mixes columns and splits words. The import reports the engine and number of pages on which it recognized text. On a supported Mac you can also try `chatty index --example --ocr-engine vision` in a fresh workspace.

```sh
chatty index --example
chatty retrieve "What were the Black Beauties in Los Alamos kitchens?"
```

Open page 26 of `gosling-los-alamos-excerpt.pdf` in the workspace’s `example/los-alamos` directory to compare the passage with the caption. For your own scan with an unreliable text layer, run `chatty index YOUR_SCAN.pdf --pdf-backend fast --ocr force --ocr-engine tesseract` in a fresh workspace.

For the corresponding JSON commands and citation workflow, run `chatty skill`. To save the installed guide, run `chatty skill --out PATH` with your agent's destination filename. For suite 2026.12.3, use its [bundled guide](https://github.com/lanl/chatty/blob/laptop-2026.12.3/docs/agent-skill/SKILL.md).

Chatty stores SPECTER2 and all-MPNet-base-v2 in a shared Hugging Face cache under `~/.cache/chatty-suite/hf_cache` by default (override with `HF_HOME`), so models are downloaded once across all workspaces and named corpora. A workspace indexed by an earlier release keeps using its own `hf_cache` folder until the shared cache exists. To choose another default workspace, set the top-level `rag_workspace` in `~/.config/chatty/config.toml`. An explicit `CHATTY_RAG_WORKSPACE` takes precedence over `LITKIT_WORKSPACE` and the configured path. `chatty workspace` prints the selection. To manage multiple isolated topic corpora, use `chatty corpus create <name>` and pass `--corpus <name>` to `chatty index`, `chatty retrieve`, `chatty search papers`, `chatty context`, `chatty paper`, `chatty doctor`, and `chatty chat`.

- For scientific PDFs, use `chatty index YOUR_FOLDER --rich` to download IBM Granite-Docling and extract equations, tables and scans. The managed model uses PyTorch. With the pinned PyTorch 2.6 runtime on macOS, PDF conversion runs on CPU and LitKit can still use MPS for embeddings. To prefetch it and both embedding models, run `chatty models --download --with-pdf`. Set `HF_HUB_OFFLINE=1` to require cached models.
- For fast conversion and per-page OCR, use `--pdf-backend fast`. Apple Vision is available on supported Macs. Tesseract requires a local executable and language data. Select an engine with `--ocr-engine vision`, `tesseract`, `auto` or `off`. The importer reports unreadable files and skipped scans.
- To append new documents, run `chatty index YOUR_FOLDER --update`. You can also add a different folder. Keep each source folder at its original path. Existing documents and their citations stay in the index. To index edits or remove deleted documents, build in a fresh workspace.
- Chatty indexes extracted table headers and cells by default, starting with Chatty Suite 2026.12.4. With suite 2026.12.3, set `LITKIT_INCLUDE_TABLES=1` before indexing to enable them. Use `chatty paper <paper-id> --tables --json` to read them. For documents indexed before tables were enabled, build a fresh workspace from the originals. To skip tables in a new build, set `LITKIT_INCLUDE_TABLES=0`.
- Run `chatty doctor --retrieval` to inspect OCR, models and indices offline. `chatty doctor` also checks the configured LLM and, if configured, the text-fetch GROBID endpoint.

## Use a named corpus in Claude Desktop

Chatty Suite 1.0.0 includes the MCP server. Run `chatty mcp` in the
environment where you installed the suite. If the server waits for input,
stop it with Ctrl+C. Use the same installation to create and search your
named corpus.

- For a [PyPI installation](https://lanl.github.io/chatty/install/#install-from-pypi), activate the
  virtual environment first. Use the absolute path from `command -v chatty`
  on macOS or Linux, or `(Get-Command chatty.exe).Source` in PowerShell.
- With the managed installer on macOS or Linux, use the path from
  `command -v chatty`. Keep the link in `~/.local/bin` so your client
  follows upgrades.
- With the Windows installer, run `(Get-Command chatty.exe).Source` in a new PowerShell
  window. Upgrades and repairs can change this path. Update the command
  in your client and restart it before removing old runtimes with `-Clean`.

Chatty Suite 2026.12.6 and earlier omit the MCP dependency. For a source installation, install
[uv](https://docs.astral.sh/uv/) and run these commands in a fresh directory.

```sh
git clone https://github.com/lanl/chatty.git
cd chatty
uv sync --locked --python 3.12 --extra mcp --extra index
```

For a checkout, test `.venv/bin/chatty mcp` on macOS or Linux, or
`.venv\Scripts\chatty.exe mcp` in Windows PowerShell.

Download and open the [Chatty desktop extension](https://github.com/lanl/chatty/raw/main/integrations/chatty.mcpb) in Claude Desktop. Select the absolute path of the installed Chatty command, or the checkout's `.venv/bin/chatty` executable on macOS or `.venv\Scripts\chatty.exe` on Windows. The extension uses the read-only tools. Ask the app to search a corpus, verify a quotation against its evidence handle, or identify the earlier papers cited by a passage.

For a client that accepts an MCP configuration file, use an absolute command path. This example limits the server to the corpus named `manuals`.

```json
{"mcpServers":{"chatty":{"command":"/absolute/path/to/.venv/bin/chatty","args":["mcp","--corpus","manuals"]}}}
```

Repeat `--corpus` to allow more names. Corpus operations have a default 120-second time limit. Set `--timeout SECONDS` to cap every tool call, including `ask`. An administrator can add `--allow-writes` to expose creation, collection, missing-reference acquisition, indexing of documents under the corpus’s own sources directory, and deletion. The write tools preview by default and take a boolean confirmation to apply.

To let a client build a new corpus from local documents, start a separate server with writes enabled. The desktop extension stays read-only. Allow only trusted folders whose entire contents, including targets of file links, can be shared with the client. Repeat `--allow-folder` for each additional folder.

```sh
chatty mcp --allow-writes --allow-folder /absolute/path/to/manuals --corpus manuals --timeout 600
```

Choose a timeout long enough for the whole build, including any model downloads, OCR and indexing. This example allows ten minutes. Set the client's tool timeout a little higher so it can receive the result.

Preview with `create_corpus` using the exact resolved absolute path.

```json
{"corpus":"manuals","from_folder":"/absolute/path/to/manuals","description":"Equipment manuals"}
```

The preview imports nothing and grants no permission. Check the folder and corpus in the returned `next_call`. If the operator already authorized this import, make that call without asking again. Otherwise obtain approval first.

```json
{"name":"create_corpus","arguments":{"corpus":"manuals","from_folder":"/absolute/path/to/manuals","description":"Equipment manuals","yes":true}}
```

For updates while a confirmed local build runs, supply an MCP progress token on that call. Chatty reports when it starts preparing the import, converting documents and building search indexes. These are phase numbers with no estimated percentage. The timeout still covers the whole call.

A completed local build returns `import_status: "ready"`. On SLURM, `import_status: "submitted"` and a `job_id` mean the scheduler accepted the job. Check `corpus_status` for index readiness before searching.

Add `--allow-ask` to expose an `ask` tool that answers a question with Chatty's configured chat model and verifies the quotations. It needs the endpoint settings described above and sends the retrieved passages to that endpoint. Clients may run it without asking, because it changes no files, so enable it only for corpora whose text may go to that endpoint. By default, Chatty lets `ask` run until the model finishes or the client cancels. You can set `timeout_s` in `config.toml` to limit inference, and `--timeout` on the server to limit the entire call including retrieval.

## Advanced / Custom Pipelines

The standalone commands below build the history example in a fresh workspace. They embed both papers and passages on the CPU, eight passages at a time to limit memory use. Use them to customize the importer, archive layout or LitKit indexing parameters.

**Linux or macOS**

```bash
workspace="$(chatty workspace --example)"
export LITKIT_WORKSPACE="$workspace"
export HF_HOME="${HF_HOME:-$HOME/.cache/chatty-suite/hf_cache}"
export LITKIT_FORCE_DEVICE=cpu
```

**Windows PowerShell**

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$workspace = chatty workspace --example
$env:LITKIT_WORKSPACE = $workspace
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $HOME '.cache\chatty-suite\hf_cache' }
$env:LITKIT_FORCE_DEVICE = 'cpu'
```

**All platforms**

```sh
chatty models
chatty models --download
text-fetch corpus import "$workspace/example/los-alamos/gosling-los-alamos-excerpt.pdf" --pdf-backend fast --ocr off --out "$workspace/example/tars/gosling-los-alamos-excerpt.tar.gz"
text-fetch corpus import "$workspace/example/los-alamos/truslow-project-y-excerpt.pdf" --pdf-backend fast --ocr force --ocr-engine tesseract --out "$workspace/example/tars/truslow-project-y-excerpt.tar.gz"
litkit --build-only --faiss-writer --tar-dir "$workspace/example/tars" --papers-index flat --chunks-index flat --embed-devices cpu --chunk-embed-bs 8
chatty doctor --retrieval
chatty retrieve "What were the Black Beauties in Los Alamos kitchens?"
```

Replace the sample input with your document folder. Scanned PDF pages need an OCR engine: Apple Vision on macOS 14 or later, or a local Tesseract installation. Suites before 2026.12.3 import only PDFs with a searchable text layer. For native JATS, use `text-fetch tarball create --xml-dir YOUR_XML_FOLDER --out YOUR_ARCHIVE.tar.gz` and pass its containing directory to LitKit.
