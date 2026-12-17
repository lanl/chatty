# For AI agents

## Give an agent a collection

Run `chatty skill` to read the installed instructions offline. To save them for
Claude Code, use the first export below. For Codex or Gemini CLI, use the
second. Check for local edits before replacing an existing guide.

```sh
chatty skill --out ~/.claude/skills/chatty-corpus/SKILL.md
chatty skill --out ~/.agents/skills/chatty-corpus/SKILL.md
```

Check `chatty skill --help` before using newer options such as `--check`,
`--recipes` or `--shell-hint`. The online [corpus guide](agent-skill/SKILL.md)
and [recipes](recipes/SKILL.md) track development. The [documentation index](llms.txt)
links to the main guides in Markdown.

## Verify the tool connection

Create the [offline example](laptop-quickstart.md) once. Give the agent
access to the same corpus registry and try the following commands.

```sh
chatty corpus list --json
chatty retrieve hotplates --corpus demo --mode exact --limit 1 --json
```

Read the returned passage and use its `evidence_handle` in place of
`HANDLE` below. Inspect the surrounding text, filename and physical page.
If the source is missing or ambiguous, report that limitation.

```sh
chatty context "HANDLE" --corpus demo --json
```

On failure, check `error.code` and the [suite exit statuses](agent-skill/SKILL.md#suite-exit-statuses).
A missing index calls for a different response from a search with no matches.

## Choose an interface

- **Shell** — Give the agent a [worked command](retrieval.md#shell-tool-example).
  Set `--limit` and `--max-chars` to bound what it reads.
- **MCP** — Follow the [desktop setup](laptop-quickstart.md#use-a-named-corpus-in-claude-desktop).
  Chatty Suite 1.0.0 includes MCP. Run `chatty mcp --corpus demo` to give
  the client read-only access to the example. Replace `demo` with the
  name of the collection you intend to share.
- **Evaluation** — Review [agent benchmarks by workflow](https://github.com/lanl/chatty/blob/main/benchmarks/README.md#results-by-workflow)
  for the exact model, tool access and suite version tested.
