# JSON-text pilot on the December 2026 laptop release

> **Post-hoc version note:** Measured Chatty 0.5.0, LitKit 0.4.0 and text-fetch 0.4.0 (laptop suite 2026.12.3) with GPT-OSS 20B (MXFP4). Status: superseded by [2026-12-04-native-tools](../2026-12-04-native-tools/). The latest release is laptop suite 2026.12.6 (Chatty 0.9.0). [Series index](../../README.md#series-index)

Ten public tasks ran three times in each arm on the same local GPT-OSS 20B MXFP4 instance. Each of the 60 planned jobs has an archived result and transcript. The suite arm used Chatty 0.5.0, LitKit 0.4.0 and text-fetch 0.4.0 from the published laptop installer. The control used the same shell, source documents and frozen collection service. The order was randomized within task–repetition pairs. The provider charged $0. Host electricity and operator time were outside the price model.

| Measure | Raw files and shell | Released suite and shell |
|---|---|---|
| Jobs with any recorded submission | 2/30 | 0/30 |
| Correct final outcomes including verified abstentions | 0/30 (0.0%) | 0/30 (0.0%) |
| Jobs with any wrong citation | 0/30 | 0/30 |
| Jobs with a silently wrong citation | 0/30 | 0/30 |
| Jobs with a fabricated locator | 0/30 | 0/30 |
| Wrong cited claims / cited claims | 0/0 (undefined) | 0/0 (undefined) |
| Reached a verified submission / all jobs | 0/30 | 0/30 |
| Median seconds to first verified submission among those reached | — | — |
| Range in seconds among those reached | — | — |
| Collection precision (true positives / returned) | 0/0 (undefined) | 0/0 (undefined) |
| Collection recall (true positives / expected across three jobs) | 0/6 (0.0%) | 0/6 (0.0%) |
| Input / output tokens | 264,561 / 23,970 | 290,036 / 25,425 |
| Tool turns / invalid actions | 351 / 345 | 360 / 359 |
| Tool / provider errors | 0 / 0 | 1 / 0 |
| Jobs with an executed shell action | 4/30 | 1/30 |
| Execution / container setup seconds, summed | 678.2 / 14.2 | 731.6 / 22.4 |

Container setup is reported separately. The suite’s reusable seven-document index contained 57 passages and took 61.55 seconds to build. Retrieval jobs in either arm had all seven originals mounted. Collection jobs started empty and could fetch four catalog candidates. Both acquisition preflights retrieved byte-identical copies of those four originals.

## Outcomes by task

Each cell covers three registered repetitions. Correctness requires the registered evidence, locator, quote and applicable measurement. For collection it requires the registered originals in the submitted files.

| Task | Raw outcomes (n = 3) | Suite outcomes (n = 3) |
|---|---|---|
| absent-freezing | 3 error | 3 error |
| after-rain | 3 error | 3 error |
| collect-gauges | 3 error | 3 error |
| efficiency-wet | 2 error, 1 incomplete | 3 error |
| field-delay | 3 error | 3 error |
| operating-collar | 3 error | 3 error |
| primary-delay | 3 error | 3 error |
| stand-temperature | 3 error | 3 error |
| trial-duration | 3 error | 3 error |
| version-control | 2 error, 1 incomplete | 3 error |

Of the 30 matched pairs, 0 succeeded in both arms, 0 in raw only, 0 in suite only, and 30 in neither. The observations cover one model, one released suite and this public corpus. The held-out questions, larger corpus, desktop MCP arm and later releases require separate registrations.

## What happened during the jobs

- Raw files and shell had 2 completed, 28 tool budget. The controller rejected every turn in 25 runs. In 25 runs every action was unparseable or empty.
- Released suite and shell had 30 tool budget. The controller rejected every turn in 29 runs. In 28 runs every action was unparseable or empty.

The model repeatedly emitted tool calls in text that the registered JSON action parser could not execute. A zero wrong-citation count in jobs with no citations provides no evidence of citation safety. The native-function follow-up has its own registration and denominators.

## Reproduce the scores

Run the scorer from the revision recorded in the manifest with the private evaluator directory and the public decisions file. Replaying the score requires Python 3.11 or later and Poppler. Each receipt preserves the original submitted answer. The score file records the outcome and rationale for each adjudicated claim, per-task denominators, verification times, token counts, and both citation-failure categories.

`python benchmarks/score.py RUN --sealed PRIVATE --decisions decisions.json`

[Registration](spec.json) · [Frozen matrix](run/manifest.json) · [Original records](run/) · [Scores](scores.json) · [Source decisions](decisions.json) · [Action counts per job](actions.json)

## Retrospective envelope check

After observing a malformed receipt containing citations in the native-function experiment, we inspected decodable JSON receipts that had no graded claims for nested `claims` arrays. Unparseable submissions were excluded from that quote search. A separate count flags unparseable or non-object payloads containing the four literal field names `claims`, `source`, `quote` and `locator`. This diagnostic uses public source IDs, catalog aliases and filenames. It checks normalized quotes against the whole named document. It cannot establish whether the claim is correct or whether the specified locator supports it. The registered scores above retain their original rules.

| Diagnostic count | Raw | Suite |
|---|---|---|
| Unreadable or non-object JSON | 0 | 0 |
| Unreadable or non-object payloads containing all four citation field names | 0 | 0 |
| Missing or wrong task ID | 1 | 0 |
| Recognized task ID, missing or unrecognized status | 0 | 0 |
| Recognized task and status | 1 | 0 |
| Ungraded citations with unresolved source | 0 | 0 |
| Ungraded citations with missing quote | 0 | 0 |
| Ungraded quotes located somewhere in source | 0 | 0 |
| Ungraded quotes absent in the text search | 0 | 0 |

Reproduce the diagnostic with `python benchmarks/audit_envelopes.py SERIES`. [Per-receipt diagnostics](envelopes.json) · [Scoring follow-up](https://github.com/lanl/chatty/issues/124)
