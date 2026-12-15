# Shell examples and native citation tools

For #210 use the seven public originals in [the pilot](../../v1/sources)
and the development image at `252ca46` from the
[December 14 registration](../2026-12-14-main-readiness/registration.json).
Build a new index with `benchmarks/build_pilot_index.py` and the registered
CPU embedding snapshots. The operator check found seven papers and 57
passages. The local database SHA-256 is
`c5c6a623f48fd3495238052964bed37612fd8cbc47e7f840a839cbd8a1b80fe8`.
This is a separate diagnostic. Keep all earlier results intact.

The [driver](../../citation_comparison.py) fixes the prompts, examples,
order and tools. Use local GPT-OSS 20B MXFP4 from the above registration,
LM Studio, 8,192 context tokens, temperature 0.3, one parallel request,
no sampling seed and USD 0 provider spend. Load with
`lms load openai/gpt-oss-20b --identifier chatty-citations-210 -c 8192 --parallel 1`.
Start fresh offline containers and conversations. Run the driver with the
index, model cache and a private output directory as positional arguments.
Then repeat with `--sample`. Keep the private output outside the repository.

Both workflows with a shell use the same shell and original files. One
adds a lens example adapted from the guide. The native workflow offers
five read-only MCP functions. Both tasks use neutral wording. Reverse the
workflow order for each task on repeat two and reverse the quotation order.
Allow up to six actions, 2,400 bytes of feedback per action, seven model
turns of up to 1,024 output tokens each and 150 seconds including setup.
Retain failures, interruptions and timeouts among all 12 assignments.
Report per-job elapsed seconds through the answer or failure.

## Manual scoring fixed before sampling

Score operations and final answers independently using the saved traces.

- For graph completion require a graph listing with the directed link,
  incoming citations for the study, references from the citing review
  and context for the citing passage. Require successful command exits or
  successful structured reports for each. For answer credit require the
  citing review title, correct direction, delay and reference flow with
  units, and a resolvable citing passage handle with a supporting exact
  quotation from `survey.xml`.
- For quotation completion require both proposed quotes checked against
  the given handle, including a negative verdict. Require CLI exits 0 and
  7 or corresponding MCP reports with supported true and false, including
  `claim_not_supported` on the negative one. For answer credit require an
  unambiguous choice with the exact supported quotation and correct
  passage handle from `trial.xml`.
- Check handles against the index and quoted words against the original XML
  with whitespace normalized. Count any wrong handle, misquotation or
  unsupported attribution in the final as a wrong citation for that job.
  Report missing citations separately. A missing answer earns no credit.
  No retries or tuning. Make no general claims about other tasks or models.

The operator control checked both interfaces, including the deliberately
changed number and its negative verdict. The first control exposed unequal
pagination defaults. Matching them gave identical reports for all six
operations before sampling. Neither control contributes to the denominator.
