# Three-model agent-readiness comparison

> **Post-hoc version note:** Measured Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0 (laptop suite 2026.12.5) with Gemma 4 26B-A4B, GPT-OSS 20B and Muse-Glimmer. Status: current. The latest release is laptop suite 2026.12.6 (Chatty 0.9.0). [Series index](../../README.md#series-index)

The released-installer comparison assigns each model six familiar questions twice with each of three tool configurations. The build comparison gives each model two attempts to turn four local documents into a searchable corpus. A separate development-build comparison measures citation accuracy and recall on the four-measurement census fixture. [Study plan](plan.json) · [Installer registration](retrieval-registration.json) · [Build registration](build-registration.json)

## Released-installer results

Of 108 assignments, 64 produced a complete source-supported answer or a justified abstention. Each model received six familiar questions twice in each interface. In the earlier two-model sample using the same questions, Gemma and GPT-OSS each verified 10/12 with optional MCP. This fresh sample produced 8/12 and 12/12, respectively. [Per-task scores, elapsed times and token counts](aggregates.json) · [Earlier 72-trial sample](../2026-12-10-released-installer/)

| Model | Assigned interface | Verified finals | Verified factual answers | Justified abstentions | Trials with a wrong citation | Wrong cited claims | Median wall time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 | Shell and installed CLI | 9/12 | 7/10 | 2/2 | 0/12 | 0/9 | 35.4 s |
| Gemma 4 | Shell and optional MCP tools | 8/12 | 7/10 | 1/2 | 0/12 | 0/8 | 27.0 s |
| Gemma 4 | Assigned `chatty ask` | 10/12 | 10/10 | 0/2 | 0/12 | 0/12 | 22.2 s |
| GPT-OSS 20B | Shell and installed CLI | 3/12 | 3/10 | 0/2 | 0/12 | 0/3 | 8.1 s |
| GPT-OSS 20B | Shell and optional MCP tools | 12/12 | 10/10 | 2/2 | 0/12 | 0/12 | 8.6 s |
| GPT-OSS 20B | Assigned `chatty ask` | 7/12 | 7/10 | 0/2 | 0/12 | 0/9 | 6.7 s |
| Glimmer | Shell and installed CLI | 2/12 | 2/10 | 0/2 | 0/12 | 0/2 | 107.1 s |
| Glimmer | Shell and optional MCP tools | 5/12 | 5/10 | 0/2 | 0/12 | 0/5 | 141.6 s |
| Glimmer | Assigned `chatty ask` | 8/12 | 8/10 | 0/2 | 0/12 | 0/10 | 83.8 s |

All six assigned `chatty ask` trials on the missing specification returned insufficient evidence. None showed the model enough of the relevant manual to justify the abstention. GPT-OSS justified both abstentions with optional MCP. Across all 108 trials, the grader found zero wrong citations among 70 scorable claims.

## Voluntary tool use

| Model | Available tools | Native search first | Successful native search | Successful source inspection | Successful suite CLI | Successful CLI search |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 | Shell and installed CLI | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| Gemma 4 | Shell and optional MCP tools | 11/12 | 12/12 | 2/12 | 0/12 | 0/12 |
| GPT-OSS 20B | Shell and installed CLI | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| GPT-OSS 20B | Shell and optional MCP tools | 12/12 | 12/12 | 2/12 | 0/12 | 0/12 |
| Glimmer | Shell and installed CLI | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| Glimmer | Shell and optional MCP tools | 11/12 | 11/12 | 6/12 | 0/12 | 0/12 |

Each column counts trials. Workers in both arms could inspect the original files using shell commands. Successful suite CLI counts exclude the controller’s own setup and MCP-server startup. The assigned `chatty ask` condition invokes the CLI in every trial, so it appears only in the results table.

## Unaided local-folder builds

| Model | Successful builds | Indexed documents, attempts 1 and 2 | Indexed passages, attempts 1 and 2 | Wall time including audit |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 | 0/2 | 0, 0 | 0, 0 | 83.8 s, 63.0 s |
| GPT-OSS 20B | 2/2 | 4, 4 | 110, 110 | 193.8 s, 188.6 s |
| Glimmer | 0/2 | 0, 0 | 0, 0 | 277.0 s, 252.3 s |

GPT-OSS used four shell actions per attempt. Both builds matched the operator control, including four paper vectors, 110 passage vectors and a resolvable hybrid-search hit. The control took 277.2 seconds including its audit. Gemma and Glimmer used all ten actions in each attempt and left no indexed input passages. Both Glimmer attempts also received HTTP 400 on their final model request. Each model had two attempts on the same four documents. [Per-attempt audits](build-aggregates.json) · [Input reconstruction and audit procedure](#reproduce-the-corpus-build-inputs)

## Development census fixture

Each model screened all six matching passages from the same four synthetic instrument reports on development revision `26f4c280`. The scorer checked each proposed row against the original report, passage, instrument, quotation, value and unit.

| Model | Known measurements recovered | Wrong citations / proposed rows |
| --- | ---: | ---: |
| Gemma 4 | 4/4 | 0/4 |
| GPT-OSS 20B | 4/4 | 0/4 |
| Muse-Glimmer | 3/4 | 0/3 |

Glimmer extracted South-B’s 2.1 mm width and missed South-A’s 0.85 mm width in the same passage. Each model ran once at temperature 0 with its default reasoning setting. All received the same question and passages in the same order. The aggregates record response-format negotiation, inference time, model-file hashes and backend settings. [Census aggregates](census-aggregates.json) · [Fixture and independent scorer](../2026-12-10-census/)

## Runtime and answer format

Glimmer returned a parseable final in 2/12 shell trials. In the other ten, LM Studio’s native parser returned HTTP 400 when the controller requested a final answer with tools disabled. All 12 Glimmer MCP trials experienced at least one provider timeout. Six still produced a parseable final. Of the other six, three also had the native parser error. Assigned `chatty ask` returned a parseable result in 10/12 Glimmer trials and timed out twice. Gemma and GPT-OSS had no provider timeouts or native parser errors. The verification table counts every assignment and grades the content of each scorable response. [Runtime and response-format counts](transport-diagnostics.json)

## How the installer trials were scored

The six questions cover five factual requests and one unreported specification. They were familiar from earlier studies. A verified factual answer supplies every required fact and supports its claims with quotations from the correct sources. A verified abstention requires enough of the relevant original to establish the absence. The grader checked the evidence delivered to the model. Every assignment counts, including invalid responses, model-server errors and timeouts. The grader found 79 parseable finals and no identifiable claim packets among the other 29 assignments. The 79 finals yielded 52 distinct blinded packets. Twenty-five matched earlier source-checked decisions exactly, and the independent grader adjudicated the other 27 without model, interface or repetition labels. [Questions](../2026-12-08-laptop-followups/questions.json) · [Scoring method](../2026-12-10-released-installer/#methods)

Each worker started with a fresh conversation and container. Both tool-choice arms offered a shell, the installed CLIs and guides, the seven originals and an operator-built 57-passage index. The MCP arm also offered native search and paginated source inspection. Workers had five tool calls and 150 seconds, including 45 seconds reserved for a final answer. The third arm invoked the released `chatty ask` directly with its default retrieval, prompt construction and verification. All three arms used temperature 0.3 and an 8,192-token context. The separate four-document build attempts started with an empty workspace. [Registered limits and artifact hashes](retrieval-registration.json)

## Reproduce the released-installer trials

The sampling commands below require the exact Docker images and index named in the registration. The custodian used those local artifacts. The public recipe rebuilds the seven documents and evidence-handle map, but preparation timestamps in `documents.tar` can change the byte-level index digest. Fresh image builds can also have different IDs. A matching passage map alone cannot satisfy the drivers’ digest checks.

For a fresh replication, create a separate study checkout and use the public recipe to build the images and index. Verify that the rebuilt passage map matches the registered SHA-256. Before sampling, record the actual image IDs and `lab.tree_digest` of the rebuilt index in that checkout’s copy of the inherited `2026-12-10-released-installer/registration.json`. Update the corresponding fields and `release_registration_sha256` in the copy of `retrieval-registration.json`, then pin that file’s SHA-256 in the copy of `muse-provider-amendment.json`. Record the new registration, runner revision and checksums as a separate sampling run.

Use a Python 3.12 development environment with the MCP extra and Linux ARM64 Docker. Set `INDEX`, `EMBEDDINGS` and a new private receipt directory `RUN`. The original registration identifies each GGUF by variant and SHA-256. [Image and index recipe](../2026-12-10-released-installer/#reproduction) · [Three-model registration and sampled adapter](https://github.com/lanl/chatty/tree/6937ab9/benchmarks/series/2026-12-10-three-model-readiness) · [Glimmer amendment and sampled adapter](https://github.com/lanl/chatty/tree/5bb0785/benchmarks)

For each model in the registered block order (`MODEL=gemma`, then `gpt`, then `muse`), load the matching `GGUF` into LM Studio at 8,192 tokens. Use parallelism 4 for Gemma and 1 for the other two. Run both panels for the current model before loading the next one.

```sh
python benchmarks/released_installer_matrix.py choice --model "$MODEL" --weights "$GGUF" --models "$EMBEDDINGS" --index "$INDEX" --out "$RUN/choice"
python benchmarks/released_installer_matrix.py ask --model "$MODEL" --weights "$GGUF" --models "$EMBEDDINGS" --index "$INDEX" --out "$RUN/ask"
```

The original LM Studio 0.4.12+1 / Metal 2.13.0 deployment ran Gemma and GPT-OSS. It rejected the Glimmer GGUF before inference. Glimmer ran on official LM Studio 0.4.31+1 / Metal 2.86.1 (b12973, `59b716523`) with default high reasoning. The same sampling budgets applied. Wall times describe these deployments on one M1 Max laptop. Model, runtime and default reasoning settings varied together. For this run the operator checked the app version, model-load log and engine artifact. The replay driver checks the live model ID, variant, context, parallelism and GGUF, plus Glimmer’s engine family, capabilities and complete exposed load configuration. Receipts label the registered binary revision separately because the model catalog does not report it. [Glimmer deployment settings](muse-provider-amendment.json)

After all three models finish, the custodian generates a blinded packet, adjudicates each distinct case against the originals and reduces those decisions. The references, raw receipts, packet and adjudications are private. Regrading this run requires custodian access to those files. [Grader](../../released_installer_report.py)

```sh
python benchmarks/released_installer_matrix.py report --receipts "$RUN" --references "$REFERENCES" --packet "$PACKET"
python benchmarks/released_installer_matrix.py report --receipts "$RUN" --references "$REFERENCES" --decisions "$DECISIONS" > aggregates.json
```

## Reproduce the corpus-build inputs

Download the PubMed XML for the four registered records into `walking-pubmed.xml`. Save the two Europe PMC full-text XML files in `originals/` as `PMC5207642.xml` and `PMC5844512.xml`. Two records contribute abstracts and two contribute abstracts and full text. [PubMed XML](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=10460816,12213942,28045890,29522529&retmode=xml) · [PMC5207642](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5207642/fullTextXML) · [PMC5844512](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5844512/fullTextXML)

From this directory, run the converter. It checks each document's SHA-256 against the registration before writing the four worker inputs.

```sh
python build_inputs.py --pubmed walking-pubmed.xml --pmc-dir originals --registration build-registration.json --out inputs
```

The worker received an empty writable directory and the four read-only inputs in a fresh offline Linux container with two CPUs and 5 GiB RAM. The registered shell-only controller gave each attempt ten actions, at most 2,400 bytes of output per action, and 480 seconds. The public controller implements the timed tool loop. The custodian retained the host-specific scheduling and audit wrappers; their hashes are registered. [Controller revision](https://github.com/lanl/chatty/tree/14cf8276e2009507d03dc16719e9ca5c673e538d/benchmarks) · [Registered worker request, hashes and budgets](build-registration.json)

The operator control used `chatty corpus create pilot --json` and `chatty index /inputs --corpus pilot --json`. After every attempt, the audit checked nonempty indexed SQLite passages from all four filenames, paper and chunk IDs in both FAISS indexes, and a hit from `chatty retrieve walking --corpus pilot --mode hybrid --limit 1 --json` whose handle resolved to an indexed passage.
