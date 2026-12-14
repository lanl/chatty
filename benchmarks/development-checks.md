# Agent-readiness development checks, December 10

The December 14 follow-ups repeat two of the earlier failure cases with two trials per model. See [missing-specification coverage](manual-coverage.md) and [unaided folder builds](folder-build-check.md) for the tested configurations, procedures and outcomes.

These checks exercised fixes made after the [108-assignment released-installer study](series/2026-12-10-three-model-readiness/). We selected earlier failures and added fresh passages and negative controls. Each row uses its own task, model and acceptance condition.

| Workflow | Development result |
| --- | --- |
| Glimmer, optional MCP | On the field-report question, its first turn requested three searches. The worker ran all three serially within its five-action budget. The model returned the correct plot and height with a verbatim quote. |
| Gemma 4, optional MCP | On the question requiring two documents, Gemma retrieved both pieces of evidence and returned both facts. Independent review traced both quotes to the correct originals and the model's actual input. |
| Glimmer, cited answers | The missing-specification question previously showed two excerpts from the first page. The default cited-answer path showed all four indexed excerpts across the three-page manual and Glimmer abstained. On the calibration question it returned the correct table value, row and column with three verified citations in 35 seconds. |
| GPT-OSS, cited answers | A fresh run returned the correct calibration value with the dry-rim row and efficiency column in the citation. On a new instrument document, it returned the author-measured 27 mm with a verified quote. |
| GPT-OSS, citation verifier | Four previously rejected claims from three released-installer trials verified on the original index with their original wording. Five controls with a wrong row, value or unit were rejected. Across 29 parseable, nonempty archived model replies with resolvable source IDs, all 23 previously verified replies still verified. |
| Unaided folder builds, Gemma 4 and Glimmer | Each model independently discovered the one-command build on its first assigned attempt. Each indexed all four supplied documents into 110 passages. Both paper and chunk vector IDs passed the build audit and hybrid retrieval returned a resolvable citation. Gemma delivered a final status. For Glimmer, the frozen build controller received HTTP 400 while requesting the final status after the successful build. |
| Glimmer, census | Four passages covered the original terminology ambiguity, a fresh instrument and two quoted-only controls. With the operator's inclusion rule, Glimmer returned all three author-measured widths with verified quotes and no extra rows. |

The local model endpoint used LM Studio 0.4.31+1, llama.cpp Metal 2.86.1 and an 8,192-token context. The MCP checks used the original frozen Linux ARM64 MCP image and index, with the revised worker on the host. Glimmer used the first revision of the serial-retrieval worker. Gemma used the subsequent revision with one bounded clarification for malformed replies before evidence arrives. Independent grading compared the delivered claims with the private references and the passages sent to the model.

The cited-answer checks ran the development CLI on macOS with a 150-second endpoint deadline. The CLI selected low reasoning effort for Glimmer by default. The census check used the same local model with low reasoning effort, the historical field schema and an explicit inclusion rule. The indexed-coverage report describes the passages available to the model. Source omissions during digitization or import still limit what it can establish.

For the unaided builds, a candidate ingestion wheel was installed over the released installer image. Each model started in a separate empty, offline container with the four original documents, an embedding cache and the frozen shell worker. A separate macOS control mixed a valid text file with a corrupt PDF. Chatty reported the missing filename and kept the text searchable. After the PDF was repaired, the emitted retry command added it and the existing citation still resolved.

The released scores remain the reference for laptop suite 2026.12.5. A new overall estimate requires repeating the full panel on a fixed candidate.
