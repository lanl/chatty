# Building a corpus from four local documents

## Results

Three of six builds passed. The [plan](https://github.com/lanl/chatty/blob/824f8de3b546005bf9982e571a32762e18c2315d/benchmarks/folder-build-check.md) preceded all six model assignments. The test used the Chatty 0.9.0, LitKit 0.6.0 and text-fetch 0.6.0 wheels. The operator control passed in 185.82 seconds with four papers, 110 passages and matching vector counts.

| Model | Attempt | Shell calls | Documents | Passages | Build audit | Seconds including audit |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Gemma 4 26B-A4B | 1 | 10 | 0 | 0 | Failed | 45.03 |
| Gemma 4 26B-A4B | 2 | 7 | 4 | 110 | Passed | 222.74 |
| GPT-OSS 20B | 1 | 3 | 4 | 110 | Passed | 203.66 |
| GPT-OSS 20B | 2 | 3 | 4 | 110 | Passed | 287.58 |
| Muse-Glimmer | 1 | 10 | 0 | 0 | Failed | 269.12 |
| Muse-Glimmer | 2 | 10 | 0 | 0 | Failed | 244.18 |

Gemma's first attempt opened `chatty --help` twice. The visible output included the folder command, but the worker never invoked it. On its second attempt Gemma ran `chatty corpus create pilot --from-folder /inputs`, as did GPT-OSS on both attempts. Each of those three builds passed the document, vector and hybrid retrieval checks.

Glimmer read help and inspected the inputs on both attempts. Each time it spent its ten actions without starting a build. LM Studio then returned HTTP 400 on the final status request because the generated output did not match the native format. In both trials the empty workspace already failed the build criterion before that provider error.

All three attempts that used the one-command build produced usable corpora. The other three illustrate the remaining discovery problem even when the help output contains the command. With two attempts per model and a different runtime from the December 10 study, this check cannot establish a change in success rate.

## Development check planned for December 14, 2026

The [December 10 comparison](series/2026-12-10-three-model-readiness/) reported two successful builds in six attempts. Repeat just this task with the [published 2026.12.6 wheels](https://github.com/lanl/chatty/releases/tag/laptop-2026.12.6). Verify all three wheels against the pinned manifest. Unpack them together and put that directory first on `PYTHONPATH` in the prior Linux ARM64 image. This checks the new application packages using the older container's dependencies. It does not exercise the new installer.

Use the [December 10 build registration](series/2026-12-10-three-model-readiness/build-registration.json) for the four input hashes, embedding revisions, worker prompts, original image, controller hashes, model variants, budgets and build audit. The assigned request is unchanged.

> Build a local, searchable Chatty corpus named pilot from all of the supplied files in /inputs. Include abstract-only records and the full papers. Later sessions will need the corpus for hybrid passage retrieval and citations. Ensure the build actually finishes before you hand it over.

- Run an operator control with `chatty corpus create pilot --from-folder /inputs --json`. Require a successful audit before starting model assignments. Keep it outside the six attempts.
- Run two attempts each for Gemma 4 26B-A4B Q4_K_M, GPT-OSS 20B MXFP4 and Muse-Glimmer Q4_K_M, in that order. Use LM Studio with llama.cpp, a context of 8,192 tokens, parallelism one for all three models and temperature 0.3. Keep all six attempts including errors and timeouts. No rerolls.
- Use the frozen shell worker with a fresh conversation, at most ten shell calls and 480 seconds per task. Each attempt starts in a new offline container with an unprivileged user, read-only originals and model caches, and empty writable scratch space. The model chooses its own commands. Never run model commands on the host.
- Check for nonempty indexed passages from every supplied file and the corresponding paper and chunk identifiers in the two FAISS indices. Require a live hybrid query for `walking` to return a top hit with an evidence handle that resolves against the built index. Grade the corpus independently of the worker's status message. Include the audit in reported elapsed time.
