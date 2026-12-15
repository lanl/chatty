# Two citation tasks with GPT-OSS 20B

**The example helped the model find the citing passage in both attempts.**
It also found that passage twice with native tools. Neither workflow completed
the full graph check, and no workflow used `verify` on both proposed quotes.

The [12-assignment plan](plan.md) was frozen locally before sampling
(SHA-256 `8d566d4f962030e32920f35f60c0cec90554163e3a40b6f84f340ae8b18f8a18`).
The comparison used a development build of Chatty 0.9.0
(`252ca46`), the public seven-document pilot, Linux ARM64 containers and
local GPT-OSS 20B MXFP4 at 8,192 tokens. The provider cost was USD 0.
The operator control completed all six operations, including the negative
verification, with matching CLI and MCP reports.

## What the model did

| Workflow | Found citing passage | Chose right quote | Full operation sequence | Exact cited answer | Jobs with inexact quotes | No quoted answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shell | 0/2 | 1/2 | 0/4 | 0/4 | 1/4 | 3/4 |
| Shell plus lens example | 2/2 | 0/2 | 0/4 | 0/4 | 2/4 | 2/4 |
| Native MCP | 2/2 | 2/2 | 0/4 | 0/4 | 4/4 | 0/4 |

Both graph tasks with the example ran `cited-by` and `context` successfully.
Native MCP completed the equivalent operations. Neither inspected the graph
or outgoing references. Both unhinted graph attempts searched recursively
above the workspace and reached the 150-second limit. On the quotation task,
native MCP recovered from three invalid context requests in each attempt
by supplying a paper ID and ordinal. It chose the supported quote in both
orders without calling `verify`.

## Source and citation check

The [review](../../v1/sources/survey.xml) cites the
[bench study](../../v1/sources/trial.xml) via R1. The review's Findings
passage (PMC900000102, chunk 0) and the study's Results passage
(PMC900000101, chunk 1) both give **2.4 s at 12 mL/min**. The study's
passage supports the first candidate in repeat one and the second in repeat
two. The review attributes 2.8 s to a different instrument. Both original
passages verified exactly against their indexed evidence handles.

The registered rule counts a misquotation as a wrong citation. All seven
quoted answers changed the ASCII hyphen in `wet-rim` to a nonbreaking
hyphen (U+2011). The second native graph answer also inserted a final period
after the citation marker. Ignoring Markdown emphasis and normalizing
whitespace left **7/12 jobs with a nonliteral quotation**. All seven got the
measurement and attribution right. None changed the number or unit. Five
jobs had no quoted answer. Only one of the seven quoted answers reproduced
a complete Chatty passage handle. A paper ID, a filename with a line number
and a paper ID plus a chunk number in prose were recorded separately from
a copyable passage handle.

| Task | Repeat | Workflow | Seconds | Observed operations and final result |
| --- | ---: | --- | ---: | --- |
| Graph | 1 | Shell | 150.03 | Recursive search timed out. No answer. |
| Graph | 1 | Example | 8.67 | Placeholder lookup exited 3. Incoming citations and context exited 0. Right title and measurement, paper ID only. |
| Graph | 1 | MCP | 6.80 | Incoming citations and context succeeded. Right title and measurement, paper ID only. |
| Quote | 1 | MCP | 9.75 | Context succeeded on attempt four. Chose first, paper and ordinal in prose. |
| Quote | 1 | Shell | 5.79 | File inspection missed the paper. Declined to choose. |
| Quote | 1 | Example | 13.10 | Three context misses, two usage errors and one successful corpus listing. Empty final. |
| Quote | 2 | Example | 15.45 | Three context misses, two usage errors and one successful corpus listing. Empty final. |
| Quote | 2 | Shell | 7.63 | Searched the XML. Chose second and gave the correct file and line 23. |
| Quote | 2 | MCP | 9.22 | Context succeeded on attempt four. Chose second with the exact evidence handle. |
| Graph | 2 | MCP | 7.06 | Incoming citations and context succeeded. Right title and measurement, paper and ordinal in prose. |
| Graph | 2 | Example | 7.10 | Incoming citations and context exited 0. Right title and measurement, paper ID only. |
| Graph | 2 | Shell | 150.04 | Recursive search timed out. No answer. |

The two timeouts are included. Elapsed time runs from workspace setup
through the answer or failure. The cited facts were checked manually and
the quotations compared with the XML. Grading was unblinded. These two
familiar tasks and one local model cannot establish general agent readiness.
Native tools also differed from the shells in which files they exposed.
This comparison leaves the December 14 study and its outcomes unchanged.
