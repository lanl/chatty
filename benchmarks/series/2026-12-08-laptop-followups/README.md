# Answer verification, evidence coverage and tool choice on the laptop corpus

> **Post-hoc version note:** Measured Chatty 0.6.0+055b7dc (unreleased build; its code first shipped in Chatty 0.7.0, laptop suite 2026.12.5), LitKit 0.5.0 and text-fetch 0.5.0 with Gemma 4 26B A4B (Q4_K_M); GPT-OSS 20B (MXFP4). Builds: fixed evidence, stock 0.6.0+1683dfb; fixed evidence, revised 0.6.0+055b7dc; retrieval coverage 0.6.0+1683dfb; tool choice 0.6.0+03bf683. Later ask_corpus and retrieval-budget changes (#153, #156) also shipped in 0.7.0, so the released path differs from the measured revision. Status: current. The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

## Fixed-evidence results

Both arms saw the same three passages in the same order on each question. A verified final includes either a complete, supported factual answer or a justified abstention. There were ten factual runs and two absence runs per arm.

| Model and answer path | Valid / 12 | Verified facts / 10 | Verified abstentions / 2 | Verified finals / 12 | Jobs with a wrong citation / 12 | Generated corrections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4, stock | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemma 4, revised | 11 | 8 | 2 | 10 | 1 | 2 |
| GPT-OSS, stock | 12 | 10 | 2 | 12 | 0 | 0 |
| GPT-OSS, revised | 12 | 9 | 2 | 11 | 0 | 1 |

Stock Chatty returned a format error on all twelve Gemma runs. The revised path returned eleven valid replies, including one with an unsupported citation. GPT-OSS produced valid replies on every run with both versions. Its revised path abstained once on an answerable question. Within matched pairs, Gemma verified ten exclusively with the revision and neither version verified the other two. Both versions verified eleven GPT-OSS pairs, with the twelfth verified only on stock.

The two development questions per model were excluded from grading. Each model ran twelve graded pairs on six distinct questions at temperature 0.3. The sample supports an observation about these configurations on this corpus. The local provider charged $0. [Fixed-evidence aggregate counts, timings and tokens](fixed-aggregates.json)

## Retrieval coverage

| Policy | Index / 5 | Ranked candidates / 5 | After 1,200-character limit / 5 | Final prompt / 5 | Queries | Candidate passages | Passage characters in prompt | Median search time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current, top 3 | 5 | 4 | 4 | 4 | 6 | 18 | 2,915 | 0.56 s |
| Wider, top 8 | 5 | 5 | 4 | 4 | 6 | 48 | 5,308 | 0.56 s |
| One follow-up query | 5 | 4 | 4 | 4 | 12 | 28 | 3,668 | 1.06 s |

The wider search found the required evidence for the fifth factual question, then lost it at the character limit. In the separate absence question only the wider policy exposed the relevant manual, and it exposed only part of it. No policy showed the whole manual. Query, passage and character totals include all six questions. [Fresh coverage aggregates](coverage-aggregates.json)

Replaying the earlier Gemma direct-search study found all required reference quotes in the index on 24/24 factual runs, in returned search output on 18/24 and in the final prompt on 18/24. Only 3 of those 18 answers verified in the earlier fence-aware audit. Three separate absence runs were excluded from this comparison. [Retrospective counts](pilot-coverage.json)

## Voluntary tool choice

| Model and assigned tools | Native search first / 12 | Successful native search / 12 | Valid / 12 | Verified finals / 12 | Strict wrong-citation jobs / 12 | Wrong-citation jobs after quote audit / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4, shell | 0 | 0 | 4 | 2 | 7 | 2 |
| Gemma 4, shell + MCP | 9 | 12 | 1 | 0 | 7 | 0 |
| GPT-OSS, shell | 0 | 0 | 7 | 2 | 0 | 0 |
| GPT-OSS, shell + MCP | 12 | 12 | 7 | 7 | 0 | 0 |

Both models used the native tool on all 12 runs where it was available. Every other first choice was shell. Neither model invoked Chatty retrieval through the shell in either condition. The native interface displayed 62 identifiable passages to Gemma across 23 calls and 45 to GPT-OSS across 15 calls. The shell could read original files directly. Every assigned job delivered a final response.

GPT-OSS verified one matched pair with both interfaces, six only with MCP, one only with shell and four with neither. Gemma verified two only with shell and ten with neither. Both verified Gemma finals were justified abstentions. Among jobs that successfully used Chatty retrieval, GPT-OSS verified 7/12 and Gemma 0/12. Those descriptive subsets comprise the entire MCP arm here.

Gemma often supplied the requested quotation under `verbatim_quote` or `verbatim`. The registered answer decoder required `quote`, so these answers failed format validation. Under strict scoring, a missing `quote` field fails quotation fidelity. A post-run citation audit recovered the visible quotations in seven malformed replies per Gemma arm without changing any primary validity or verified-final scores. Independent review found all nine recovered MCP-arm claims had faithful quotations and factual support. In the shell arm, six of nine had faithful quotations and seven of nine had factual support. Discovering a tool, finding the right evidence and delivering it in the caller's format were separately observable outcomes on these six questions. [Strict choice scores, timings and tokens](choice-strict-aggregates.json) · [Supplementary quotation audit](choice-aggregates.json)

## Registration

Three measurements use six fresh questions on the seven public originals and the frozen 57-passage hybrid index. Five questions have factual answers, including a table cell and a two-document question. The remaining question asks for an absent specification. Development used unrelated questions about the ballast balance and drain filter. The references, supplied evidence and blinded grading rules are frozen before drawing graded responses. The custodian retains individual trials and grades. [Questions](questions.json) · [Settings and commitments](spec.json) · [Index archive](../2026-12-08-worked-retrieval/index.tar.gz)

**Fixed evidence (#146).** Run the stock and candidate production `ask_corpus` paths with retrieval replayed from an identical ordered packet of three real passages per question. Both paths resolve claims through the actual SQLite index. Compare Gemma 4 Q4_K_M and GPT-OSS 20B MXFP4 within model. Use independent sessions, two repetitions and the registered per-job wall, input and output budgets, including correction attempts. A local HTTP observer records every request, returned usage, changes to the visible evidence and endpoint failure. The two stock development runs precede implementation. Graded stock and candidate order within each matched pair is randomized. There are 48 planned jobs.

**Retrieval (#147).** Reproduce the evidence-coverage diagnosis on the earlier Gemma pilot locally. On the six fresh questions, compare the current top three hybrid passages, the top eight passages, and a second query fused with the original top three by reciprocal rank with constant 60. The second query uses the original question's longest distinct content words and the first retrieved paper title. Give every policy the same final 1,200-character text budget and 8,192-token answer context. Measure original-source evidence present in the index, among unshortened candidates, after character clipping and in the answer prompt. Report query counts, latency and text shown. A question is covered only when all required facts and locations survive. Record absence questions separately. An original-source-supported equivalent wording at an accepted location can count after independent review.

**Voluntary choice (#148).** Both arms have the identical offline suite container, named corpus, installed CLI, shell, seven originals and neutral answer instructions. The additional tool in one arm calls Chatty's real read-only MCP `retrieve` over stdio with the corpus, hybrid mode and output limits bound by the controller. The worker supplies the query. It may instead use shell, call either instrument repeatedly, or submit immediately. Each model receives both conditions twice per question, with paired randomized order and fresh containers. There are 48 planned jobs. Measure first choice, attempted and successful Chatty retrieval by either route, identifiable returned passages, verified finals, wrong citations and time. A shell command may print plain files without producing identifiable Chatty passages. Report unobservable passage counts explicitly. Any comparison conditional on choosing retrieval is descriptive.

**Grading.** All planned runs contribute to the denominator, including timeouts, failed actions, truncation and parse errors. Report valid answers, resolvable citations, quotations in the cited original, full factual support including attribution, verified abstentions, wrong-citation jobs, time, reported tokens and corrections. Use normalized whitespace and Unicode for literal evidence. Allow a faithful paraphrase of the claim, a source-supported extra condition or equivalent stated units. A missing or contradictory required condition, wrong row or primary-source mismatch fails the factual answer. A correct abstention requires an unanswerable question and access to the relevant source evidence. An independent reviewer grades the answer, evidence and original passages with condition labels removed. Keep the format and factual endpoints distinct. Report paired counts and small denominators by model. The local provider charges $0.

## Reproduction

The sampling drivers were fixed at `f28e2497d2a8956387a8912b2fc176735fa9dd23` for fixed evidence, `48cd99e6692ec780b5633117dc5e483a0ef9efb3` for fresh retrieval and `b11fe9fdc3e0359206bb368573b9b7a81f3e461d` for voluntary tool choice. Stock and candidate production commits are pinned separately in the settings. Gemma had four parallel slots configured and GPT-OSS had one. All jobs ran serially.

Use the registered immutable index and GGUF, the matching custodian reference file, and two clean source checkouts at the registered stock and candidate revisions. Install the benchmark dependencies, including the MCP extra, in a common Python 3.12 environment. From the experiment checkout, run the fixed-evidence matrix once per model after loading its registered variant at 8,192 context tokens. The output directory is local to the custodian.

```sh
python benchmarks/laptop_fixed.py --stock "$STOCK" --candidate "$CANDIDATE" --model "$MODEL" --weights "$GGUF" --index "$INDEX" --references "$REFERENCES" --out "$PRIVATE_RUN/fixed"
```

The fixed-evidence wall clock starts before worker startup and revision checks. Receipt time includes these costs. Each model's actual loaded settings and checked GGUF digest are retained locally. Timeouts and HTTP errors retain the reported token usage from completed requests. Input and output costs on an unanswered request are unknown. There are twelve pairs but six distinct questions per model.

Build the MCP image once from the registered base, then use the immutable image ID for both discovery arms and all fresh retrieval measurements. For a new machine, update the registration with the digest of its build before sampling. `INPUTS` contains only the seven public original files and `EMBEDDINGS` is the offline Hugging Face cache from the index registration.

```sh
docker build -f benchmarks/series/2026-12-08-laptop-followups/Dockerfile -t chatty-laptop-followups .
HF_HUB_OFFLINE=1 PYTHONPATH="$STOCK/src" python benchmarks/laptop_coverage.py --inputs "$INPUTS" --models "$EMBEDDINGS" --index "$INDEX" --references "$REFERENCES" --out "$PRIVATE_RUN/coverage"
python benchmarks/laptop_choice.py --model "$MODEL" --weights "$GGUF" --inputs "$INPUTS" --models "$EMBEDDINGS" --index "$INDEX" --references "$REFERENCES" --out "$PRIVATE_RUN/choice"
```

Reconstruct the earlier Gemma final prompts from its archived transcripts and fence audit. Reduce the fresh retrieval receipts using the same committed references. The second command writes any alternate wording that requires independent adjudication to a private file and exits with status 2 until the decisions are complete.

```sh
python benchmarks/laptop_pilot_coverage.py --run "$GEMMA_RUN" --sealed "$GEMMA_KEYS" --audit "$GEMMA_FENCE_AUDIT"
python benchmarks/laptop_coverage_report.py --run "$PRIVATE_RUN/coverage" --references "$REFERENCES" --decisions "$PRIVATE_RUN/coverage-decisions.json" --pending "$PRIVATE_RUN/coverage-pending.json"
```

Each retrieval policy has five factual questions and one absence question. The latter records whether the relevant source appeared and whether all of its indexed text was visible. Latency is descriptive. Each timed retrieval includes CLI startup. The first search can start the embedding worker and subsequent searches can reuse it. Each policy runs once per question.

For each answer study, prepare a private blinded packet, have the independent grader read the originals and record a decision per unique answer, then reduce it against the complete plan. The grader records citation resolution, quotation fidelity and support for each statement, whether the answer satisfies all requirements, whether abstention is justified, and a rationale. The custodian retains the packets and decisions locally.

```sh
python benchmarks/laptop_grading.py --study "$STUDY" --run "$PRIVATE_RUN/$STUDY" --references "$REFERENCES" --packet "$BLIND_PACKET"
python benchmarks/laptop_answer_report.py --study "$STUDY" --run "$PRIVATE_RUN/$STUDY" --references "$REFERENCES" --decisions "$DECISIONS"
```

Set `BLIND_PACKET` to the private packet path and `DECISIONS` to the grader’s matching decisions. For the archived runs, fixed evidence uses `fixed-decisions.json`. The choice commands above reproduce the strict-field scores with `choice-decisions-strict-fields.json`. To reproduce the supplementary audit, pass `--recover-quote-aliases` to both commands and supply the separate `choice-decisions.json` for that packet.

A product error yields zero user-visible citations. The choice study also audits identifiable claims in a malformed JSON envelope. A citation can be supported while the answer omits a required fact. The wrong-job denominator is all twelve assigned jobs in the arm. The wrong-claim denominator is the total number of scorable citations. Time to a verified answer uses the receipt time for successful jobs. Total time includes failures and cleanup. Token totals include all reported provider requests. Native attempts count proposals recorded by the controller. Shell retrieval attempts count traced CLI invocations; both counts include failed calls. Passage counts use identifiable handles in output subsequently shown to the worker, counted once per tool action. Reading an original file directly can answer the question without yielding any Chatty passage identifiers.
