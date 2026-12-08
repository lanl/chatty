# Answer verification, evidence coverage and tool choice on the laptop corpus

## Registration

Three measurements use six fresh questions on the seven public originals and the frozen 57-passage hybrid index. Five questions have factual answers, including a table cell and a two-document question. The remaining question asks for an absent specification. Development used unrelated questions about the ballast balance and drain filter. The references, supplied evidence and blinded grading rules are frozen before drawing graded responses. The custodian retains individual trials and grades. [Questions](questions.json) · [Settings and commitments](spec.json) · [Index archive](../2026-12-08-worked-retrieval/index.tar.gz)

**Fixed evidence (#146).** Run the stock and candidate production `ask_corpus` paths with retrieval replayed from an identical ordered packet of three real passages per question. Both paths resolve claims through the actual SQLite index. Compare Gemma 4 Q4_K_M and GPT-OSS 20B MXFP4 within model. Use independent sessions, two repetitions and the registered per-job wall, input and output budgets, including correction attempts. A local HTTP observer records every request, returned usage, changes to the visible evidence and endpoint failure. The two stock development runs precede implementation. Graded stock and candidate order within each matched pair is randomized. There are 48 planned jobs.

**Retrieval (#147).** Reproduce the evidence-coverage diagnosis on the earlier Gemma pilot locally. On the six fresh questions, compare the current top three hybrid passages, the top eight passages, and a second query fused with the original top three by reciprocal rank with constant 60. The second query uses the original question's longest distinct content words and the first retrieved paper title. Give every policy the same final 1,200-character text budget and 8,192-token answer context. Measure original-source evidence present in the index, among unshortened candidates, after character clipping and in the answer prompt. Report query counts, latency and text shown. A question is covered only when all required facts and locations survive. Record absence questions separately. An original-source-supported equivalent wording at an accepted location can count after independent review.

**Voluntary choice (#148).** Both arms have the identical offline suite container, named corpus, installed CLI, shell, seven originals and neutral answer instructions. The additional tool in one arm calls Chatty's real read-only MCP `retrieve` over stdio with the corpus, hybrid mode and output limits bound by the controller. The worker supplies the query. It may instead use shell, call either instrument repeatedly, or submit immediately. Each model receives both conditions twice per question, with paired randomized order and fresh containers. There are 48 planned jobs. Measure first choice, attempted and successful Chatty retrieval by either route, identifiable returned passages, verified finals, wrong citations and time. A shell command may print plain files without producing identifiable Chatty passages. Report unobservable passage counts explicitly. Any comparison conditional on choosing retrieval is descriptive.

**Grading.** All planned runs contribute to the denominator, including timeouts, failed actions, truncation and parse errors. Report valid answers, resolvable citations, quotations in the cited original, full factual support including attribution, verified abstentions, wrong-citation jobs, time, reported tokens and corrections. Use normalized whitespace and Unicode for literal evidence. Allow a faithful paraphrase of the claim, a source-supported extra condition or equivalent stated units. A missing or contradictory required condition, wrong row or primary-source mismatch fails the factual answer. A correct abstention requires an unanswerable question and access to the relevant source evidence. An independent reviewer grades the answer, evidence and original passages with condition labels removed. Keep the format and factual endpoints distinct. Report paired counts and small denominators by model. The local provider charges $0.

## Reproduction

Use the registered immutable index and GGUF, the matching custodian reference file, and two clean source checkouts at the registered stock and candidate revisions. Install the benchmark dependencies, including the MCP extra, in a common Python 3.12 environment. From the experiment checkout, run the fixed-evidence matrix once per model after loading its registered variant at 8,192 context tokens. The output directory is local to the custodian.

```sh
python benchmarks/laptop_fixed.py --stock "$STOCK" --candidate "$CANDIDATE" --model "$MODEL" --weights "$GGUF" --index "$INDEX" --references "$REFERENCES" --out "$PRIVATE_RUN/fixed"
```

The fixed-evidence wall clock starts before worker startup and revision checks. Receipt time includes these costs. Each model's actual loaded settings and checked GGUF digest are retained locally. Timeouts and HTTP errors retain the reported token usage from completed requests. Input and output costs on an unanswered request are unknown. There are twelve pairs but six distinct questions per model.

Build the MCP image once from the registered base, then use the immutable image ID for both discovery arms and all fresh retrieval measurements. For a new machine, update the registration with the digest of its build before sampling. `INPUTS` contains only the seven public original files and `EMBEDDINGS` is the offline Hugging Face cache from the index registration.

```sh
python benchmarks/laptop_coverage.py --inputs "$INPUTS" --models "$EMBEDDINGS" --index "$INDEX" --references "$REFERENCES" --out "$PRIVATE_RUN/coverage"
python benchmarks/laptop_choice.py --model "$MODEL" --weights "$GGUF" --inputs "$INPUTS" --models "$EMBEDDINGS" --index "$INDEX" --references "$REFERENCES" --out "$PRIVATE_RUN/choice"
```

Reconstruct the earlier Gemma final prompts from its archived transcripts and fence audit. Reduce the fresh retrieval receipts using the same committed references. The second command writes any alternate wording that requires independent adjudication to a private file and exits with status 2 until the decisions are complete.

```sh
python benchmarks/laptop_pilot_coverage.py --run "$GEMMA_RUN" --sealed "$GEMMA_KEYS" --audit "$GEMMA_FENCE_AUDIT"
python benchmarks/laptop_coverage_report.py --run "$PRIVATE_RUN/coverage" --references "$REFERENCES" --decisions "$PRIVATE_RUN/coverage-decisions.json" --pending "$PRIVATE_RUN/coverage-pending.json"
```

Each retrieval policy has five factual questions and one absence question. The latter records whether the relevant source appeared and whether all of its indexed text was visible. Latency is descriptive. Each timed retrieval includes CLI and embedding initialization, and each policy is run once per question.

For each answer study, prepare a private blinded packet, have the independent grader read the originals and record a decision per unique answer, then reduce it against the complete plan. The grader records citation resolution, quotation fidelity and support for each statement, whether the answer satisfies all requirements, whether abstention is justified, and a rationale. The custodian retains the packets and decisions locally.

```sh
python benchmarks/laptop_grading.py --study "$STUDY" --run "$PRIVATE_RUN/$STUDY" --references "$REFERENCES" --packet "$PRIVATE_RUN/$STUDY-blind.json"
python benchmarks/laptop_answer_report.py --study "$STUDY" --run "$PRIVATE_RUN/$STUDY" --references "$REFERENCES" --decisions "$PRIVATE_RUN/$STUDY-decisions.json"
```

A product error yields zero user-visible citations. The choice study also audits identifiable claims in a malformed JSON envelope. A citation can be supported while the answer omits a required fact. The wrong-job denominator is all twelve assigned jobs in the arm. The wrong-claim denominator is the total number of scorable citations. Time to a verified answer uses the receipt time for successful jobs. Total time includes failures and cleanup. Token totals include all reported provider requests. Passage counts use identifiable handles in output subsequently shown to the worker, counted once per tool action. Reading an original file directly can answer the question without yielding any Chatty passage identifiers.
