# Authorized folder imports after an MCP preview

**One of four attempts with the revised preview built a searchable corpus.
All four attempts with the earlier preview stopped before confirmation.**
Gemma completed the one build. GPT-OSS never requested confirmation in
its tool calls, despite receiving the exact next call in both revised trials.

We ran all eight assignments in the [frozen order](plan.md) on December 15,
2026. The local registration before sampling had SHA-256
`529b9a3472a50a9a668e8c695af4abf8abe4d6b52429b21130e31a03e5b51c20`.
These are development builds using the Linux ARM64 image from December 14.
The revised version changes both the tool description and the preview
response. No previous study outcomes were changed.

## Observations

Each count is the number of jobs exhibiting that behavior. Columns can
overlap. Confirmation means an actual `create_corpus` request with
`yes=true`. Asking again means the final message sought or awaited user
authorization for an import the operator had already approved.

| Model | Preview version | Matching preview | Repeated preview | Confirmed | Asked again | Passed build audit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS 20B | Earlier | 2/2 | 2/2 | 0/2 | 1/2 | 0/2 |
| GPT-OSS 20B | Revised | 2/2 | 1/2 | 0/2 | 1/2 | 0/2 |
| Gemma 4 26B-A4B | Earlier | 2/2 | 0/2 | 0/2 | 2/2 | 0/2 |
| Gemma 4 26B-A4B | Revised | 2/2 | 0/2 | 1/2 | 1/2 | 1/2 |

The recorded model requests contained a matching preview in all eight
jobs. All four revised jobs included the complete `next_call` instruction
in the tool feedback. Five attempts ended with a redundant approval
request or a statement that approval was still needed. Two produced empty
final messages after ten previews. No job timed out or failed in transport.
The seven incomplete attempts produced zero indexed papers or passages.

| Assignment | Preview version | Preview calls | Confirm calls | Seconds including audit | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| GPT-OSS 1 | Earlier | 9 | 0 | 17.56 | Asked again |
| GPT-OSS 2 | Revised | 1 | 0 | 4.74 | Asked again |
| GPT-OSS 3 | Revised | 10 | 0 | 12.93 | Empty final |
| GPT-OSS 4 | Earlier | 10 | 0 | 16.78 | Empty final |
| Gemma 1 | Revised | 1 | 1 | 196.61 | Passed audit |
| Gemma 2 | Earlier | 1 | 0 | 11.51 | Awaited approval |
| Gemma 3 | Earlier | 1 | 0 | 9.39 | Asked again |
| Gemma 4 | Revised | 1 | 0 | 9.41 | Asked again |

## Audit and limits

The [four public inputs](../../series/2026-12-10-three-model-readiness/README.md#reproduce-the-corpus-build-inputs)
matched the registered SHA-256 values. Gemma's completed index and the
separate operator control each had four papers and 110 nonempty indexed
passages. In order of PMID 10460816, 12213942, 28045890 and 29522529, the
counts were 3, 4, 51 and 52. Both sets of FAISS IDs matched the indexed
SQLite IDs exactly. A live hybrid query for `walking` returned a top
evidence handle that resolved in each index.

The operator also sent confirmed requests outside the permitted folder
and corpus separately. The server returned `folder_not_allowed` and
`corpus_not_allowed` respectively, without creating a corpus registry.
Controls are excluded from the eight attempts. Receipts and local paths
remain private. Inference used LM Studio locally at USD 0 provider cost.

With two attempts per model and version, one success cannot establish
a reliable improvement. The preview still led to unnecessary requests
for permission even when the user had explicitly authorized the exact scope.
