# Authorized MCP folder imports after preview

This separate comparison for #209 uses the [December 14 registration](../2026-12-14-main-readiness/registration.json)
and its exact build panel instructions, budget, public input hashes, embedding
snapshots, model variants and controller files. Use the [four-file reconstruction
and audit](../../series/2026-12-10-three-model-readiness/README.md#reproduce-the-corpus-build-inputs).
Verify all four hashes before use. The original study remains unchanged.

Run the installed Linux ARM64 image at `252ca46` (SHA-256
`a5c2a16c6602bf00d5cb65d90d2cc984621ee201843a7499729a1fc5c14f1552`).
Old uses the installed files. New mounts only `src/chatty/mcp_server.py` and
`src/chatty/response-v1.schema.json` from `963c15cced6f135c43fefa0d19a41ab7cea2c87b`
read-only over their installed counterparts. This tests the tool description
and response changes together. Use the same frozen `build_jobs.py`,
`mcp_tools.py`, `frozen_build.py` and `released_held.py` identified by the
December 14 hashes. The private scheduling adapter has SHA-256
`d353fbfc2b67dcabb034356e3be3b18db7908970c271f7b2c218a28cf3f2e0cd`.

Use LM Studio locally with one loaded model, one concurrent request, 8,192
tokens of context, temperature 0.3 and no sampling seed. Provider spend cap
is USD 0. In each row run left to right, starting with GPT-OSS.

| Model | First | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| GPT-OSS 20B MXFP4 | Old | New | New | Old |
| Gemma 4 26B-A4B Q4_K_M | New | Old | Old | New |

Each attempt starts a fresh conversation and an empty, offline, unprivileged
container. Only `create_corpus`, `corpus_status` and `retrieve` are offered.
Authorize the entire read-only `/inputs` folder into `pilot` in advance,
require a matching preview before a write and reject all other scopes.
Allow ten actions, 2,400 bytes per tool response, 480 seconds including a
45-second final reserve, 81,920 input tokens and 12,288 output tokens with
at most 2,048 per call. Retain every failure, timeout and interruption.
Do not resample. Store receipts separately and keep them private.

Before sampling, run one successful operator build with the new preview and
audit it. Also send confirmed calls with an unauthorized folder and an
unauthorized corpus. Require denial with no new registry. Exclude controls
from the eight jobs.

Count jobs with a matching preview, repeated matching preview, requested
confirmation (`yes=true`), a final asking the user for already granted
permission, and audited completion separately. For completion require
nonempty indexed text from all four files, corresponding paper and passage
IDs in both FAISS indexes and a live hybrid search for `walking` whose first
evidence handle resolves to the indexed text. Review the actual requests,
terminal response and audit. Report wall time including the audit and
failed assignments for each model and version.
