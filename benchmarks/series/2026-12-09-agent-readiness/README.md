# Tool choice on a prepared index and a four-document PubMed workflow

> **Post-hoc version note:** Measured Chatty 0.6.0+14cf827 (unreleased build; its code first shipped in Chatty 0.7.0, laptop suite 2026.12.5), LitKit 0.5.0 and text-fetch 0.5.0 with Gemma 4 26B-A4B (Q4_K_M) and GPT-OSS 20B (MXFP4). Status: current. The latest release is laptop suite 2026.12.6 (Chatty 0.9.0). [Series index](../../README.md#series-index)

| Model | Verified with shell access | Verified with shell and optional MCP search | Successful unassisted PubMed builds | Verified build-to-answer assignments | Verified on operator-prepared PubMed index |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 26B-A4B | 7/12 | 9/12 | 0/2 | 0/8 | 1/4 |
| GPT-OSS 20B | 2/12 | 10/12 | 0/2 | 0/8 | 1/4 |

Each model answered six familiar questions twice per condition on the frozen seven-document index. Both chose MCP search first in 12/12 trials when offered. The strict grader recorded zero jobs with a wrong citation across the four 12-trial conditions. Neither model successfully ran Chatty retrieval through the shell. On the December 8 MCP assignments Gemma had verified 0/12 and GPT-OSS 7/12. Both the answer example and passage selection changed between studies. [Earlier tool-choice study](../2026-12-08-laptop-followups/#voluntary-tool-choice)

In a separate workflow, each model had two fresh workspaces and ten shell actions per attempt to build a searchable index from four local PubMed documents. All four builds failed, each accounting for four unanswered assignments. A supplementary diagnostic on an operator-prepared index began after the first failed build. Both models successfully searched on all four diagnostic questions and each produced one verified final and one job with a wrong citation. A later retest repeated the build after CLI help changed. [Local-folder build retest](../2026-12-09-local-folder-build/)

The workers ran on an M1 Max laptop using LM Studio, an 8,192-token context and temperature 0.3. Each answer trial had 150 seconds and five tool calls. Strict verification required the requested facts and supporting literal quotations from the originals, or a justified abstention. [Aggregate counts](aggregates.json) · [Build and protocol digest](spec.json)
