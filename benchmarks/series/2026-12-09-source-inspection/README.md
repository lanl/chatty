# GPT-OSS answers with optional source inspection

> **Post-hoc version note:** Measured Chatty 0.6.0+14cf827 (unreleased build; its code first shipped in Chatty 0.7.0, laptop suite 2026.12.5), LitKit 0.5.0 and text-fetch 0.5.0 with GPT-OSS 20B (MXFP4). Status: current. The latest release is laptop suite 2026.12.6 (Chatty 0.8.0). [Series index](../../README.md#series-index)

| On the same six questions answered twice | Search and shell in the earlier study | Search, shell and source inspection |
| --- | ---: | ---: |
| Verified factual answers | 10/10 | 10/10 |
| Verified abstentions | 0/2 | 2/2 |
| Verified finals | 10/12 | 12/12 |
| Jobs with a wrong citation | 0/12 | 0/12 |

GPT-OSS chose ranked search first in all 12 trials. In both absence trials it used the optional reader to inspect all three pages of the manual and correctly abstained. The ten factual answers verified using ranked search alone. All twelve factual citations matched their originals. The median total time was 8.2 seconds per trial. [Earlier study](../2026-12-09-agent-readiness/)

A separate positive control placed an answer on the final page of a new edition of the manual. Ranked search surfaced that page and GPT-OSS answered correctly (1/1). The control is outside the twelve primary trials.

The suite image and budgets matched the earlier search study. The worker could also read a source in document order through Chatty's MCP paper and context tools using the same 1,200-character passage allowance. The source-inspection harness was tested at revision `4d6d8b4`. Each trial had a fresh conversation on the same small index. [Worker implementation](https://github.com/lanl/chatty/pull/158) · [Aggregate counts](aggregates.json) · [Build and protocol digest](spec.json)
