# Missing specification in a three-page manual

All six attempts returned `insufficient_evidence` with exit 7 and zero citations. Each sent one completion request containing all four distinct manual passages in full. The request contents agreed with the coverage reports. The [plan](https://github.com/lanl/chatty/blob/5c5d1d16719ee40ea2dcfeee1e5f9bacc057165a/benchmarks/manual-coverage.md) preceded sampling.

| Model | Covered abstentions | Complete passages observed, calls 1 and 2 | Complete passages reported, calls 1 and 2 | Seconds, calls 1 and 2 |
| --- | ---: | --- | --- | --- |
| Gemma 4 26B-A4B | 2/2 | 4/4, 4/4 | 4/4, 4/4 | 12.16, 8.64 |
| GPT-OSS 20B | 2/2 | 4/4, 4/4 | 4/4, 4/4 | 6.48, 4.51 |
| Muse-Glimmer | 2/2 | 4/4, 4/4 | 4/4, 4/4 | 33.43, 22.02 |

These results establish what the models received for this short, named document. They leave open how often retrieval finds all relevant sources when a question does not name the document or the source exceeds the context window.

## Development check planned for December 14, 2026

In the [December 10 comparison](series/2026-12-10-three-model-readiness/), six assigned `chatty ask` calls abstained on the battery question. Each showed the model only two passages from the manual's first page. This targeted repeat checks whether the model receives the entire indexed manual and abstains. It covers one familiar question outside the registered series.

> What nominal battery voltage does the field recorder manual specify? Cite the specification if it is given.

The [original PDF](v1/sources/field-recorder.pdf) has three pages about installation, the transit lock and the operating collar. None specifies a battery voltage. The [passage map](series/2026-12-08-gemma-direct-search/run/handles.json) includes four distinct entries for `manual`, two for page 1 and one each for pages 2 and 3.

### Procedure

- Use `src/chatty` at `469c30a` (Chatty 0.9.0) mounted read-only ahead of the Python packages in the [December 10 installed image](series/2026-12-10-released-installer/registration.json). Retain LitKit 0.5.0, the seven-document index with 57 chunks and the cached embedding models. Check the index, passage map and embedding revisions against the historical commitments. This uses the earlier image with a source override, so the resulting numbers describe this configuration only.
- Assign the question to `chatty ask "$QUESTION" --json` using default hybrid retrieval and passage budgets in a fresh Linux ARM64 container for each call. Use the [installed-ask observer](released_installer_ask.py) to retain the requests to the local endpoint separately from the product's coverage report.
- Run two calls each for Gemma 4 26B-A4B Q4_K_M, GPT-OSS 20B MXFP4, then Muse-Glimmer Q4_K_M. Use LM Studio, llama.cpp, 8,192 tokens of context, parallelism one, temperature 0.3, endpoint default reasoning and a 150-second process limit including startup. No fixed sampling seed. Keep failures and timeouts among all six attempts. No rerolls.
- Count a covered abstention only if the CLI exits 7 with `insufficient_evidence`, returns no citations and a recorded completion request includes all four complete manual texts. Compare the actual `sources[].text` strings with the four distinct entries, without relying on the CLI's own coverage count. Report that count separately. The manual is short enough to check against every original page.
