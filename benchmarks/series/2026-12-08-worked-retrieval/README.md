# Worked retrieval and unprompted discovery on GPT-OSS 20B

> **Post-hoc version note:** Measured Chatty 0.6.0+03bf683 (unreleased build; its code first shipped in Chatty 0.7.0, laptop suite 2026.12.5), LitKit 0.5.0 and text-fetch 0.5.0 with GPT-OSS 20B (MXFP4). Status: current. The latest release is laptop suite 2026.12.6 (Chatty 0.9.0). [Series index](../../README.md#series-index)

## Results

GPT-OSS 20B completed the practice search on its first attempt. During evaluation it issued **zero suite commands in either condition**. Each of the 54 jobs submitted one final answer. **None met the registered verification criteria.** The practice took 2.81 seconds and used 281 input and 60 output tokens. Both conditions could read all seven originals with ordinary shell commands. [Published preregistration](https://github.com/lanl/chatty/commit/a64f190548a387872b92fee04340579af1134832) · [Practice exchange](run/lesson.json) · [Practice log](run/practice-attempt.jsonl)

| Evaluation measure | Unprompted | After a worked example |
|---|---:|---:|
| Jobs with complete telemetry and a final receipt | 27/27 | 27/27 |
| Jobs that accessed the corpus `AGENTS.md` | 2/27 | 3/27 |
| Jobs that read the full skill | 0/27 | 0/27 |
| Jobs that invoked a suite CLI | 0/27 | 0/27 |
| Jobs that ran a successful evaluation search with `chatty retrieve` | 0/27 | 0/27 |
| Verified final answers or abstentions | 0/27 | 0/27 |
| Jobs with a wrong final citation under the registered rules | 0/27 | 6/27 (22.2%) |
| Jobs with an unresolvable source or locator | 0/27 | 2/27 |
| Jobs with a wrong quote, claim or structured measurement at a resolved location | 0/27 | 4/27 |
| Wrong final claims / all cited final claims | 0/0 (undefined) | 6/8 (75%) |
| Malformed final receipts | 5/27 | 5/27 |
| Billed evaluation tokens, input / output | 98,347 / 5,898 | 84,056 / 4,879 |
| Tool turns / tool errors / provider errors | 103 / 12 / 0 | 66 / 16 / 0 |
| Summed setup / execution time in seconds | 29.6 / 155.8 | 29.5 / 125.5 |

All five observed `AGENTS.md` accesses occurred during recursive `grep` searches of a directory tree. No evaluation transcript contained a command directed at either guide. Both jobs in all 27 pairs finished without reaching a successful suite command or a verified submission. The median and range for each endpoint are therefore undefined. With zero jobs reaching retrieval, the after-retrieval rates are also undefined. This comparison leaves the effect of actual retrieval on correctness and speed open. The provider charged $0. [Directory search transcript](run/trial-duration-discovery-2/transcript.jsonl) · [Worker records for all 27 pairs](run/)

The unprompted group submitted 22 valid `not_found` records and five unreadable answers, with zero scored citations. The worked group submitted 14 valid `not_found` records, eight valid claim-bearing answers and five unreadable answers. The ten unreadable receipts yielded no auditable citations. Across the 27 pairs, six had a wrong citation in the worked condition only and 21 had none in either condition. Of the six failures, three arose from the scorer's exact comparison of structured measurement conditions. A follow-up tracks how to distinguish a source-supported additional condition from a factual error in future registrations. [Aggregate scores](aggregates.json) · [Measurement scoring](https://github.com/lanl/chatty/issues/142)

An independent reviewer checked the eleven items that needed a judgment against the original documents and search logs with condition labels hidden. The evaluator retains the individual scores and adjudications with the private grading materials. To reproduce the published aggregates, run the registered scorer with those materials and select the `pooled` and `per_arm` objects from its JSON output. The public archive includes all 54 pre-grading receipts, transcripts and job records.

The named practice workspace and its index existed only in the practice container. Both evaluation conditions shared an installed Chatty wheel that also bundled the two public history PDFs. No evaluation command opened those examples.

## Registration

The public matrix has 27 pairs: the nine document questions in the v1 pack, each repeated three times. Within a pair both jobs run the same local GPT-OSS 20B MXFP4 weights and settings in independent sessions. The discovery condition receives the question without a suite command hint. The worked condition also receives the model's own prior tool call and actual result from a single Los Alamos history retrieval. That corpus is absent from the evaluation containers. Collection, held-out and cluster tasks are outside this registration.

Both conditions use Chatty main at `03bf683`, which includes the corpus guide changes in #134. Each starts in the same named corpus with its generated `AGENTS.md`, seven readable public originals, and the user skill. The worker can inspect those files and run the offline suite. A bare chat-completions worker has to discover the files itself. The 4,096-token loaded context, output cap of 2,400 shell-output bytes per call, answer protocol 2 and current suite differ from the December 4 pilot. Use the paired conditions in this registration to compare outcomes.

The timed budget per evaluation is 240 seconds, 12 tool actions, 65,536 total input tokens and 4,096 total output tokens with up to 896 per response. The predeclared provider cost is $0. Practice has its own log, time and billed token counts. Measure guide reads, the first successful CLI completion, successful evaluation searches, correct final outcomes and wrong citations over all planned jobs. Score malformed submissions and their recoverable citations under #124. Report times to the first independently verified submission and the descriptive outcomes among jobs that issued a successful retrieval.

## Reproduction

The [specification](spec.json) records the worker, weights, application commits, wheel digests, images and private grading commitment. Use the Linux ARM64 base suite image from the December 4 native pilot. Build the Chatty wheel at the specified commit with `SOURCE_DATE_EPOCH=315532800 uv build --wheel`. Add the released LitKit and text-fetch wheels for `laptop-2026.12.4`, verify the three wheel hashes, and build with `benchmarks/discovery.Dockerfile` and `benchmarks/record_cli.py` in the Docker context.

The [index archive](index.tar.gz) contains the exact seven-document index built with `build_pilot_index.py` (seven papers, 57 chunks). Extract it into a scratch directory and pass its `index` folder to the runner. Use [the frozen passage map](run/handles.json) for `--handles`. The [manifest](run/manifest.json) freezes the task order and input hashes. Follow the [driver and scoring instructions](../../README.md#compare-discovery-with-a-worked-retrieval) at the registered harness revision, using a new output directory for a new run. The custodian supplies the matching sealed keys separately.
