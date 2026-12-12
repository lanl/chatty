# Census of measured instrument widths

> **Post-hoc version note:** Measured Chatty 0.7.0+9b8d24c (unreleased build; its code first shipped in Chatty 0.8.0, laptop suite 2026.12.6), LitKit unused and text-fetch unused with Gemma 4 26B A4B. Status: exploratory. The latest release is laptop suite 2026.12.6 (Chatty 0.8.0). [Series index](../../README.md#series-index)

Gemma screened one public synthetic corpus of four instrument reports using the development version of `chatty census`. The question asked for every slit width the authors measured themselves. The four expected instances each specify the report, passage ordinal, instrument, value and unit. The documents include a design target, a citation to an earlier report and a lost measurement. One passage reports two instruments.

The endpoint saw the question, field descriptions and one passage per request. The known list and answer key were available to the scorer. Two overlapping exact searches matched six passages across three papers. The corpus contains eight passages in all. Each accepted row is graded against the original report, ordinal, instrument, value, unit and supporting quotation. Recall counts distinct correct instances out of four. Wrong-citation rates count incorrect rows among all proposed extractions and among the accepted subset. The recorded run recovered all four known instances and had zero wrong citations among four proposed rows. All four passed the local verifier. Three passages were excluded with reasons. [Ledger](ledger.jsonl) · [Independent scores](scores.json)

This is one exploratory run with one worker on a small purpose-built fixture. The preliminary development run on the same inputs recovered 4/4 with 0/4 wrong citations. The recorded run used the signed-off census implementation and its pagination dependency. The fixture measures candidate coverage, screening, extraction and attribution on the specified inputs.

## Reproduce

Run the following from the repository root with Chatty installed from the measured source revision. Configure an OpenAI-compatible endpoint with the model named in the study specification. The recorded run used local LM Studio at temperature 0 and a 120-second per-request timeout. The scorer can also grade the committed ledger offline.

```sh
study=benchmarks/series/2026-12-10-census
work=$(mktemp -d)
python "$study/study.py" prepare "$work/corpus" "$work/inputs"
CHATTY_RAG_WORKSPACE="$work/corpus" chatty census "$(cat "$work/inputs/question.txt")" \
  --terms "$work/inputs/terms.txt" --schema "$work/inputs/schema.json" \
  --known "$work/inputs/known.txt" --out "$work/run" --json
python "$study/study.py" grade "$work/run/ledger.jsonl"
python "$study/study.py" grade "$study/ledger.jsonl"
```
