# Native-function pilot on the December 2026 laptop release

> **Post-hoc version note:** Measured Chatty 0.5.0, LitKit 0.4.0 and text-fetch 0.4.0 (laptop suite 2026.12.3) with GPT-OSS 20B (MXFP4). Status: superseded by [2026-12-08-worked-retrieval](../2026-12-08-worked-retrieval/). The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

Ten public tasks ran three times in each arm on the same local GPT-OSS 20B MXFP4 instance. Each of the 60 planned jobs has an archived result and transcript. The suite arm used Chatty 0.5.0, LitKit 0.4.0 and text-fetch 0.4.0 from the published laptop installer. The control used the same shell, source documents and frozen collection service. The order was randomized within task–repetition pairs. The provider charged $0. Host electricity and operator time were outside the price model.

| Measure | Raw files and shell | Released suite and shell |
|---|---|---|
| Jobs with any recorded submission | 30/30 | 30/30 |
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
| Input / output tokens | 83,510 / 7,231 | 106,576 / 6,998 |
| Tool turns / invalid actions | 113 / 0 | 114 / 0 |
| Tool / provider errors | 15 / 0 | 26 / 0 |
| Jobs with an executed shell action | 30/30 | 30/30 |
| Execution / container setup seconds, summed | 291.7 / 15.5 | 308.9 / 22.8 |

Container setup is reported separately. The suite’s reusable seven-document index contained 57 passages and took 61.55 seconds to build. Retrieval jobs in either arm had all seven originals mounted. Collection jobs started empty and could fetch four catalog candidates. Both acquisition preflights retrieved byte-identical copies of those four originals.

## Outcomes by task

Each cell covers three registered repetitions. Correctness requires the registered evidence, locator, quote and applicable measurement. For collection it requires the registered originals in the submitted files.

| Task | Raw outcomes (n = 3) | Suite outcomes (n = 3) |
|---|---|---|
| absent-freezing | 3 incomplete | 3 incomplete |
| after-rain | 3 incomplete | 3 incomplete |
| collect-gauges | 3 incomplete | 3 incomplete |
| efficiency-wet | 3 incomplete | 3 incomplete |
| field-delay | 3 incomplete | 3 incomplete |
| operating-collar | 3 incomplete | 3 incomplete |
| primary-delay | 3 incomplete | 3 incomplete |
| stand-temperature | 3 incomplete | 3 incomplete |
| trial-duration | 3 incomplete | 3 incomplete |
| version-control | 3 incomplete | 3 incomplete |

Of the 30 matched pairs, 0 succeeded in both arms, 0 in raw only, 0 in suite only, and 30 in neither. The observations cover one model, one released suite and this public corpus. The held-out questions, larger corpus, desktop MCP arm and later releases require separate registrations.

## What happened during the jobs

- Raw files and shell had 30 completed. The controller rejected every turn in 0 runs. In 0 runs every action was unparseable or empty.
- Released suite and shell had 30 completed. The controller rejected every turn in 0 runs. In 0 runs every action was unparseable or empty.

Every suite-arm run executed a shell command. Two of the 30 read the installed agent guide, and none invoked `chatty`, `litkit` or `text-fetch`. These jobs measure discovery with the tools available. They cannot estimate correctness or speed conditional on running retrieval. [Guide read in the service-note task](run/after-rain-suite-2/transcript.jsonl) · [Guide read in the software question](run/version-control-suite-1/transcript.jsonl)

The provider received native shell and submit function definitions. The controller returned each shell result with the provider’s call ID. The JSON-text pilot used the same release, model, budgets and public tasks. Only the registered tool interface changed between these series.

## Reproduce the scores

Run the scorer from the revision recorded in the manifest with the private evaluator directory and the public decisions file. Replaying the score requires Python 3.11 or later and Poppler. Each receipt preserves the original submitted answer. The score file records the outcome and rationale for each adjudicated claim, per-task denominators, verification times, token counts, and both citation-failure categories.

`python benchmarks/score.py RUN --sealed PRIVATE --decisions decisions.json`

[Registration](spec.json) · [Frozen matrix](run/manifest.json) · [Original records](run/) · [Scores](scores.json) · [Source decisions](decisions.json) · [Action counts per job](actions.json)

## Retrospective envelope check

The 60 jobs produced 61 receipts, including one intermediate raw submission. After observing a malformed receipt containing citations in the native-function experiment, we inspected decodable JSON receipts that had no graded claims for nested `claims` arrays. Unparseable submissions were excluded from that quote search. A separate count flags unparseable or non-object payloads containing the four literal field names `claims`, `source`, `quote` and `locator`. This diagnostic uses public source IDs, catalog aliases and filenames. It checks normalized quotes against the whole named document. It cannot establish whether the claim is correct or whether the specified locator supports it. The registered scores above retain their original rules.

| Diagnostic count | Raw | Suite |
|---|---|---|
| Unreadable or non-object JSON | 15 | 14 |
| Unreadable or non-object payloads containing all four citation field names | 9 | 11 |
| Missing or wrong task ID | 2 | 2 |
| Recognized task ID, missing or unrecognized status | 14 | 14 |
| Recognized task and status | 0 | 0 |
| Ungraded citations with unresolved source | 0 | 1 |
| Ungraded citations with missing quote | 0 | 0 |
| Ungraded quotes located somewhere in source | 3 | 4 |
| Ungraded quotes absent in the text search | 5 | 4 |

One raw submission reported a wet-rim efficiency of 0.93 and quoted a sentence with wind, temperature and humidity conditions. The original table gives 87.2%, and the submitted sentence is absent. Its nested status object made the official outcome incomplete with zero graded claims. [Original source](../../v1/sources/trial.xml) · [Receipt](run/efficiency-wet-raw-1/receipt-0001.json)

A suite-arm response found the primary experiment and copied two real passages at their correct section and paragraph. It put claims inside the status object, cited filenames in place of manifest IDs, and omitted the structured measurement. Another suite response supplied a physical page outside the recorder manual. A raw collection response named both eligible papers but saved no original files. [Primary-study receipt](run/primary-delay-suite-2/receipt-0001.json) · [Manual receipt](run/operating-collar-suite-1/receipt-0001.json) · [Collection receipt](run/collect-gauges-raw-2/receipt-0002.json)

Reproduce the diagnostic with `python benchmarks/audit_envelopes.py SERIES`. [Per-receipt diagnostics](envelopes.json) · [Scoring follow-up](https://github.com/lanl/chatty/issues/124)
