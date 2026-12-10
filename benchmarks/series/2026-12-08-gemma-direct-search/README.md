# Direct Chatty search and ordinary shell research with Gemma 4

> **Post-hoc version note:** Measured Chatty 0.6.0+03bf683 (unreleased build; its code first shipped in Chatty 0.7.0, laptop suite 2026.12.5), LitKit 0.5.0 and text-fetch 0.5.0 with Gemma 4 26B A4B (Q4_K_M). Status: current. The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

## Results

Gemma obtained Chatty passages in all 27 search jobs and successfully ran shell commands in all 27 shell jobs. The registered scorer verified zero answers in either condition. Every final response failed the first check, which requires a bare JSON object. In a separate exploratory audit, accepting a single Markdown fence around otherwise parseable JSON yielded five verified search answers and two verified shell answers. Most cited claims in both conditions still failed source verification. [Registration published before sampling](https://github.com/lanl/chatty/commit/7095d2ee33a1391003d00bbfefc78bad4defe61f) · [Aggregate scores](aggregates.json)

| Across 27 jobs per condition | Chatty search | Shell |
| --- | ---: | ---: |
| Registered verified finals | 0/27 | 0/27 |
| Registered unreadable final responses | 27/27 | 27/27 |
| Exploratory verified finals | 5/27 | 2/27 |
| Exploratory verified factual answers / verified abstentions | 3 / 2 | 0 / 2 |
| Exploratory invalid final responses | 3/27 | 4/27 |
| Exploratory jobs with a wrong final citation | 16/27 | 21/27 |
| Exploratory wrong final claims / cited final claims | 19/24 | 21/21 |
| Exploratory median seconds to first verified answer (range among successes) | 117.2 (77.0–178.4) | 145.9 (114.1–177.8) |
| Exploratory jobs that never reached a verified answer | 22/27 | 25/27 |
| Median elapsed seconds for all jobs | 41.4 | 60.4 |

All 54 jobs ended with a final submission. The registered scorer rejected all 56 submissions, including two intermediate search responses. It could extract zero cited claims, so the registered wrong-claim rate is undefined and neither arm reached a first verified answer. The exploratory rule was recorded after Markdown fences appeared in early responses. It removed one complete outer fence from 24 search and 26 shell submissions and preserved the JSON contents, receipt times and original grading rules. Of these 50, 47 passed the answer-format checks. Independent review resolved the ten source or search-coverage judgments needed for this audit. [Timestamped audit rule](https://github.com/lanl/chatty/pull/143#issuecomment-7528456509) · [Audit implementation](../../audit_fences.py)

In the exploratory audit, both interfaces produced a verified answer in one matched pair, search alone in four, shell alone in one, and neither in 21. Both produced a wrong citation in 13 pairs, search alone in three, shell alone in eight, and neither in three. A citation failure can mean that the source or location could not be resolved, or that the cited evidence or structured measurement failed verification. Of the 40 failed cited claims, 36 had unresolvable source references or locations. A plausible factual statement can therefore fail as a sourced answer. Structured measurement conditions follow the frozen scorer's exact matching rules. [Scorer limitation and synthetic example](https://github.com/lanl/chatty/issues/142)

The local provider charged $0. The custodian retained all 54 transcripts, 56 original submissions, job accounting, and individual grades in the local study archive. Only aggregate results are published here. [Registered job matrix](run/manifest.json)

The first evidence call was required, so this run measures what Gemma could do given an assigned tool. The search interface supplied passage text and stable citation handles together. The comparison covers one quantized model on one laptop and nine public questions, each repeated three times. The exploratory difference amounts to three additional verified answers across 27 pairs.

## Registration

The following registration was published before sampling. The raw worker records are available in the custodian’s local archive.

This experiment asks whether Gemma 4 produces more verified answers, or reaches them sooner, when it can call Chatty's hybrid passage search directly. Nine public document questions run three times per condition. Each of the 27 pairs uses the same question and repetition in independently initialized sessions. Pair order and within-pair arm order use the registered random seed. Jobs run serially on the laptop.

The shell condition exposes one native shell function in an offline Linux container with the seven public originals in `/inputs`. The search condition exposes one native `retrieve(query)` function over those same indexed originals. Gemma writes the query. The controller executes `chatty retrieve` against the named corpus in hybrid mode, returns up to three passages with 1,200 characters of combined passage text, and resolves each result's catalog source ID through the frozen public passage map. Each result includes the evidence handle, title, section and page when available. Shell feedback is limited to 2,400 bytes per call. These conditions compare two evidence interfaces, including the identifiers and passage text each returns.

The first provider request requires the assigned evidence tool. After executing a valid request the worker can answer or use that tool again. Both conditions get the same public source catalog, answer instructions and unrelated JSON example. A final response is submitted as its original visible text. Answer protocol 2 checks the evidence in the original sources. A search exit with zero results counts as a successful call. Jobs that actually received a passage are counted separately.

Both conditions use the same local Gemma 4 26B A4B Q4_K_M instance at temperature 0.3, an 8,192-token context and up to 3,072 generated tokens per response, including reasoning. Each job has 240 seconds, 12 evidence-action turns, 65,536 cumulative input tokens and 12,288 cumulative output tokens. The controller reserves 75 seconds, one context window of input and one full response allowance to allow an answer after research. The final answer can also arrive earlier. A truncated research answer can use the reserved turn. The task and latest evidence take precedence when older exchanges exceed a conservative serialized-byte context bound. Both arms report requests with omitted exchanges or shortened feedback. For the table-cell task, either interface must identify the actual cell explicitly. The registration includes all planned jobs in denominators, including provider errors, exhausted budgets and missing receipts. Provider cost is $0.

Before registration, one separate public diagnostic question about a splash guard informed the interface and budget. Its two returned passages and a 3,072-token response allowance yielded a verifiable answer from Gemma. That question is outside the nine-task matrix. The GPT-OSS study used different conditions and a different worker configuration. The primary comparison here is within the 27 Gemma pairs.

Report correct final outcomes, jobs with a wrong final citation, wrong final claims among cited claims, malformed receipts and time to first verified answer. Also report outcomes by matched pair in aggregate, completeness of the records, tool use and costs. An independent reviewer adjudicates pending source and search-coverage judgments with the condition labels removed where feasible. Individual grades and decisions stay with the local evaluator. Public outputs include pooled and arm-level scores and the pre-grading transcripts, receipts and telemetry.

## Reproduction

Run the planning, registration and evaluation commands with the inputs in the specification and the matching private commitments. Use the same seven-document index archive, locally cached embeddings and immutable raw and suite images as the worked-retrieval pilot. The Gemma weights, selected variant and loaded-instance settings are pinned. The published source catalog and the custodian's private grading commitments are checked before the run. [Specification](spec.json) · [Index archive](../2026-12-08-worked-retrieval/index.tar.gz) · [Frozen handle map](run/handles.json) · [Registered matrix](run/manifest.json) · [Driver instructions](../../README.md#compare-direct-chatty-search-with-ordinary-shell-access)

From the repository root, the custodian can regenerate both score reports and compare their public aggregates with the committed file. Set `PRIVATE` to the sealed pack directory, `GRADES` to the private results directory containing the independent decisions, and `RUN` to the archived run directory containing the submissions and transcripts. [Aggregate reducer](summarize.py)

```sh
SERIES=benchmarks/series/2026-12-08-gemma-direct-search
python benchmarks/score.py "$RUN" --sealed "$PRIVATE" --decisions "$GRADES/decisions.json" > "$GRADES/scores.json"
python benchmarks/audit_fences.py "$RUN" --sealed "$PRIVATE" --decisions "$GRADES/fence-decisions.json" > "$GRADES/fence-scores.json"
python "$SERIES/summarize.py" "$GRADES/scores.json" "$GRADES/fence-scores.json" | diff "$SERIES/aggregates.json" -
```
