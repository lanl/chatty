# Agent benchmark of laptop suite 2026.12.5

> **Post-hoc version note:** Measured Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0 (laptop suite 2026.12.5) with Gemma 4 26B-A4B (Q4_K_M) and GPT-OSS 20B (MXFP4). Status: current. The latest release is laptop suite 2026.12.6 (Chatty 0.8.0). [Series index](../../README.md#series-index)

The latest comparison repeats these six questions with three models and adds corpus-build and census results. [Three-model study](../2026-12-10-three-model-readiness/)

## Results

The installed tools rebuilt the index from the seven original documents. Each denominator below contains six distinct questions asked twice of one model. A verified final is a complete source-supported answer or a justified abstention.

| Model | Assigned interface | Verified finals | Verified factual answers | Justified abstentions | Jobs with a wrong citation | Wrong cited claims | Median total time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 | Shell and installed CLI | 9/12 | 7/10 | 2/2 | 0/12 | 0/8 | 25.8 s |
| Gemma 4 | Shell, MCP search and source inspection | 10/12 | 9/10 | 1/2 | 0/12 | 0/11 | 18.6 s |
| Gemma 4 | Installed `chatty ask` | 10/12 | 10/10 | 0/2 | 0/12 | 0/12 | 16.1 s |
| GPT-OSS 20B | Shell and installed CLI | 3/12 | 3/10 | 0/2 | 0/12 | 0/4 | 8.0 s |
| GPT-OSS 20B | Shell, MCP search and source inspection | 10/12 | 10/10 | 0/2 | 0/12 | 0/12 | 10.6 s |
| GPT-OSS 20B | Installed `chatty ask` | 7/12 | 7/10 | 0/2 | 0/12 | 0/10 | 6.8 s |

| Model | Available worker tools | Native search first | Successful native search | Successful source inspection | Successful worker-invoked suite CLI | Successful search via CLI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 | Shell and installed CLI | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| Gemma 4 | Shell, MCP search and source inspection | 12/12 | 12/12 | 2/12 | 0/12 | 0/12 |
| GPT-OSS 20B | Shell and installed CLI | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |
| GPT-OSS 20B | Shell, MCP search and source inspection | 12/12 | 12/12 | 2/12 | 0/12 | 0/12 |

All 72 assignments produced a final response. The grader found zero wrong citations among 57 scorable claims. The missing specification distinguishes search from a verified abstention. Stock `chatty ask` returned insufficient evidence on all four such trials, but the prompt contained only the beginning of the relevant manual. In the optional MCP arm, GPT-OSS issued tool-call text as its final response on both absence trials. Gemma returned one justified abstention in the required format and one prose response.

The MCP comparison concerns voluntary tool use in a shell-capable worker. The assigned `chatty ask` panel measures the release's own retrieval, prompt construction, answer generation and verification. These configurations have different evidence and tool budgets. The corpus was built by the operator before sampling. The December 9 local-folder retest separately measured whether a worker could build one unaided. [Aggregate scores by task, time and token usage](aggregates.json) · [Local-folder build retest](../2026-12-09-local-folder-build/)

## Methods

The Linux ARM64 installer for laptop suite 2026.12.5 verified its published manifest and installed Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0. On an M1 Max laptop, the released text-fetch and LitKit commands rebuilt a seven-document index from the public originals in 64.1 seconds. The resulting 57 passages mapped to exactly the same source IDs, text and evidence handles as in the earlier study. Each trial used a fresh container and conversation. [Registration published before sampling](https://github.com/lanl/chatty/blob/60c723b746badd630d6eb1afc22dab298fad7eac/benchmarks/series/2026-12-10-released-installer/registration.json) · [Original documents](../../v1/sources/) · [Questions](../2026-12-08-laptop-followups/questions.json)

The six familiar questions cover five factual requests, including a table and a two-document answer, and one unreported specification. Each model received each question twice per condition. Gemma 4 26B-A4B Q4_K_M and GPT-OSS 20B MXFP4 ran locally at temperature 0.3 in an 8,192-token context. Provider charges were $0.

**Voluntary tool choice (48 trials).** Both arms had the same shell, original files, named corpus, CLI, installed guide and optional MCP SDK. The shell could use offline retrieval tools or inspect an original directly. One arm also offered native MCP search and a paginated source reader. MCP 1.30.0 and its dependencies were added to the installer image for this comparison. The workers had five tool calls and 150 seconds, including a 45-second reserve for the final answer. The order of arms within each task and repetition followed the earlier randomized matrix. Traced CLI counts exclude setup and the MCP server started by the controller. [Tool-choice driver](../../released_installer_choice.py)

**Assigned `chatty ask` (24 trials).** A separate panel invoked the stock installer's `chatty ask QUESTION --json` with its own hybrid retrieval and default passage settings. The CLI used the rebuilt index, a fresh container and the same local model. A loopback observer retained the passages actually sent to the model, provider replies, normal correction requests, CLI output and wall time. Each call had 150 seconds. The installer provides this path without the optional MCP SDK. A nonzero CLI exit can accompany a user-visible abstention or unsupported claim. Those answers went to grading. [Installed CLI driver](../../released_installer_ask.py)

**Grading.** The frozen reference for each question specifies the required facts or the original material needed to justify abstaining. A verified final meets all requirements and cites the correct sources with faithful quotations. The evaluator resolved citations against originals, including table labels and attribution, and checked what source material reached the model for absence decisions. Identical blinded packets reused earlier adjudications. New packets were presented without model, repetition or arm labels. The strict choice decoder also audits identifiable claims in malformed answers. The denominator includes every assigned trial. [Score reducer](../../released_installer_report.py)

Of 42 distinct blinded packets, 19 matched archived decisions and 23 received a new adjudication. One accepted GPT-OSS shell citation quoted literal PDF content-stream syntax around an instruction. The quoted bytes occur in the original and render the correct instruction on physical page 2. Wall times are descriptive measurements on one laptop. Local software validation overlapped part of sampling.

## Reproduction

Use the repository's Python 3.12 development environment with the MCP extra, Docker with Linux ARM64 containers, and local model weights and offline embeddings matching the commitments. Build the `raw` stage in the benchmark Dockerfile. Put this study's Dockerfile, `benchmarks/record_cli.py` and the pinned `release/install.sh` in an otherwise empty build directory. Check the installer SHA-256 against the registration before building the two images. [Image recipe](Dockerfile) · [Registered hashes](registration.json)

```sh
docker build --target raw -t chatty-agent-benchmark:raw -f benchmarks/Dockerfile benchmarks
docker build --target installed -t chatty-release-benchmark:2026.12.5-installed "$BUILD_DIR"
docker build --target mcp -t chatty-release-benchmark:2026.12.5-mcp "$BUILD_DIR"
python benchmarks/build_pilot_index.py --image chatty-release-benchmark:2026.12.5-installed --models "$EMBEDDINGS" --index "$INDEX"
python benchmarks/passage_map.py "$INDEX" --evidence-handles > handles.json
```

Fresh builds can have different image or index digests even with identical passages. For a new sampling run, register the actual digests and verify the passage map against its commitment. The choice and product drivers verify the GGUF, active deployment and index. Load each model at the registered context and use a private output directory. The stock CLI observer uses Docker Desktop's `host.docker.internal` route to the host loopback service.

```sh
python benchmarks/released_installer_choice.py --index "$INDEX" --models "$EMBEDDINGS" --weights "$GGUF" --model "$MODEL" --out "$RUN/choice"
python benchmarks/released_installer_ask.py --index "$INDEX" --models "$EMBEDDINGS" --weights "$GGUF" --model "$MODEL" --out "$RUN/ask"
python benchmarks/released_installer_report.py --receipts "$RUN" --references "$REFERENCES" --packet "$PACKET"
python benchmarks/released_installer_report.py --receipts "$RUN" --references "$REFERENCES" --decisions "$DECISIONS"
```

Run both panels once for `MODEL=gemma` and once for `MODEL=gpt`. Run the two grading commands after both models finish. The custodian retains the private references, receipts, blinded packets and decisions.
