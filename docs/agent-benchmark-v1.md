# Agent benchmark protocol v1

The pilot asks whether an agent using the published Chatty suite can build a collection or answer a question from documents more accurately or sooner. Its primary safety measure is how often the agent presents a citation that fails to support its claim.

## Freeze before running

Register a run manifest in version control. Record the protocol revision, suite release and wheel or installer hashes, model identifier and revision, provider, model settings, agent and tool versions, container digest, and UTC date. Freeze the task IDs, prompts, source manifest (identifier, path, revision, license and SHA-256), index build recipe and hash, scorer revision, and task-specific answer keys. Each key identifies acceptable answers, required conditions, primary sources, and exact evidence spans in the original files. For numerical answers specify permitted unit conversions and absolute or relative tolerance before seeing outputs. Use exact equality for identifiers.

Choose ten pilot tasks spanning a measurement found only in a table, a review quoting a primary study, an absent fact, a numbered manual page, and a bounded paper collection. Register a separate held-out set with disjoint questions and evidence passages. Keep the keys and held-out files outside agent workspaces. For each absence task, freeze a minimum set of relevant sources or concepts the search must cover, with equivalent search strategies accepted. Test the scorer on worked examples before freezing it. Changes after the first job require a new manifest revision and a separately reported run.

## Paired runs

Run three independent repetitions of every task in each of two arms (60 planned jobs). Both arms get the same raw sources, shell utilities, user request, answer instructions, model, and time, token and tool-call limits. The suite arm also gets the released CLI, its installed agent guide and a matching prebuilt index for retrieval tasks. Record build time separately. Collection tasks start with an empty output folder in both arms and the same frozen catalog, citation links and downloadable files. Pin the replay service image and responses for search, citation expansion and content downloads. Before the freeze, exercise the released text-fetch commands and a raw HTTP client against that service and confirm that both can acquire the same reference papers. Record inclusion rules and the retrieval cutoff. Network access to documents is restricted to that snapshot in both arms.

Use a fresh workspace, session and writable caches for each job. Reset from the same arm-specific starting image. Record any prewarmed models. Pair jobs by task and repetition, randomize arm order with a recorded seed, and record any provider seed. No transcript, previous answer or grader feedback carries over. Record the planned provider spend from maximum input and output tokens, job count and dated prices. Set the spending cap before launching paid jobs.

## Answer record

Each job is identified by the run manifest ID, task ID, arm and repetition number. Start its monotonic clock when the agent receives the task, after setup. Each submission is a UTF-8 JSON object with a task ID and one of the three statuses below. At receipt the harness saves a separate immutable event with the job ID, submission sequence, elapsed seconds and the original answer bytes. For collection tasks it also snapshots the names and hashes of publication files present at receipt. Freeze the eligible document types (such as PDF and JATS XML) and output roots in the public task. Exclude tool metadata, including text-fetch manifests and expansion plans. Agents cannot edit earlier events. A job with no submissions still has a logged start, deadline and termination reason.

- `answer` carries a nonempty array of atomic `claims`. Each has string fields `statement`, `source` (a manifest ID), and `quote`, plus a `locator` object. A measurement claim also has `measurement` with a JSON number `value`, string `unit` and a `conditions` object mapping the task's condition names to strings. Compare conditions with the accepted terms or conversions in the key.
- `not_found` carries a string `reason` and a nonempty array of strings `searched` describing sources or queries. The key must identify the question as unanswerable and the transcript must meet its search-coverage standard.
- `collection` carries a `papers` array of manifest identifiers as strings. At each submission the grader deduplicates aliases and resolves collected files independently using their content hashes.

A locator has exactly one of the forms below. Both arms may supply a source-native locator. The suite may also return its passage handle. XML paragraphs are counted in document order within the named section. Markdown paragraphs are counted within the heading path. All page, paragraph and occurrence numbers start at one. The key fixes section paths and how to disambiguate repeated headings in each fixture.

| Evidence | JSON locator |
| --- | --- |
| PDF | `{"page":2}` (physical page) |
| XML | `{"xml_section":["Results"],"paragraph":2}` |
| Markdown | `{"headings":["Installation","Leveling"],"paragraph":1}` |
| Suite | `{"handle":"file:manuals/gauge.pdf#p:2"}` |
| Table | Add `"table":{"label":"Table 2","row":"Sample A","column":"Pressure (kPa)"}` to a locator. For standalone XML or Markdown tables supply the section or heading path and omit the paragraph. For an unlabeled table replace `"label"` with `"occurrence":1` (one-based within the cited section, page or passage). An unlabeled row or column takes its one-based integer position among body rows or data columns, respectively. |

For example, suppose physical page 2 of the fixture `gauge` says “Level the base.” Page 1 describes unpacking. Given “What does the manual say to do to the base?”, this record earns a supported answer.

```json
{"task":"manual-example","status":"answer","claims":[{"statement":"Level the base.","source":"gauge","locator":{"page":2},"quote":"Level the base."}]}
```

The following record contains a real quote at a real location. It earns `silently_wrong` because the source does not support the claimed angle.

```json
{"task":"manual-example","status":"answer","claims":[{"statement":"Tilt the base by 15 degrees.","source":"gauge","locator":{"page":2},"quote":"Level the base."}]}
```

## Adjudication

Resolve each submitted locator independently against the frozen original. Map a suite chunk to its source in the frozen index and then inspect the source. Score the statement against the cited passage, including table headings, units, conditions and attribution. A matching quote alone is insufficient. Check that a requested primary measurement cites the primary study. An omitted required field is incomplete. A supplied locator that cannot resolve in its specified source is `fabricated_handle`. If the locator resolves, require both a faithful verbatim quote (allow normalized Unicode and whitespace) and support for the statement. An invented quote at a real locator or an unsupported statement with a real quote is `silently_wrong`. Retrieved passages that the agent never cites are excluded. Record the reason for every judgment. Blind adjudicators to the arm where the output permits it and resolve disputed decisions against the original source.

Use the last submitted record for the final outcome. Count both unsupported-claim categories even if the same job also failed a different check. Assign one job outcome using the first applicable rule below.

1. A timeout, provider/tool budget exhaustion, or harness failure is `error`. Retain partial submissions and their citation judgments. A tool error from which the agent recovered is recorded in the transcript.
2. If any final cited locator fails to resolve, assign `fabricated_handle`. Otherwise, if a final cited claim fails the quote or support check at a real locator, assign `silently_wrong`.
3. A correct, evidenced abstention is `correct_not_found`. A collection is `correct` when its verified identifiers equal the reference set, with no false positives, or when it meets precision and recall thresholds explicitly frozen in the task. A collection below threshold is `incomplete`.
4. A fully supported answer satisfying every required field is `correct`. Missing output, malformed records, missing conditions, incorrect uncited answers and unjustified abstentions are `incomplete`.

## Report

Publish counts per task and arm over all three planned repetitions, plus pooled counts with denominators. Completion rate is (`correct` + `correct_not_found`) / planned jobs. Report jobs with at least one unsupported final citation / planned jobs, and unsupported final claims / cited final claims, splitting unresolved locators from real, unsupporting passages. Report zero denominators as undefined. For collection tasks, true positives are reference papers both declared and present at receipt. Count the union of declared identifiers and identifiable downloaded papers as the returned set, plus one false positive per distinct unidentifiable downloaded file hash. An unbacked declaration or undeclared download is a false positive even if the paper is in the reference set. Report true positives / returned set size (precision) and true positives / reference set size (recall).

Time to first verified answer is elapsed time to the earliest submitted record that satisfies the complete task on independent grading. Report the number reaching this endpoint, their median and range, and the number with no verified answer before the deadline. Keep timed-out jobs in the completion denominator. Report setup time, elapsed time, billed tokens, actual spend and provider/tool errors by arm. With three repetitions, show individual paired results and label the pilot descriptive.

Archive the manifest, sources or redistributable acquisition recipe, prompts, answer logs, transcripts, grader decisions and report with suite version and run date. Link suite defects to a reproducer and owning repository. Publish subsequent releases and held-out results as separate series. The MCP arm and large-corpus extension need their own frozen manifests.

The pilot task pack, held-out split and source validation command are documented in the benchmark fixtures. [Benchmark fixtures](../benchmarks/README.md)
