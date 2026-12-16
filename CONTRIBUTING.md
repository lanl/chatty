# Contributing to chatty

Thanks for your interest in improving `chatty`. This file covers what we ask of
every pull request.

## Certificate of origin

Contributions are accepted under the project's [MIT license](LICENSE), the same
terms chatty is distributed under.

Please sign off on your commits, certifying that you wrote the contribution or
otherwise have the right to submit it under that license — the
[Developer Certificate of Origin](https://developercertificate.org). Add `-s`
when you commit:

```sh
git commit -s -m "your message"
```

which appends a `Signed-off-by:` line using the name and email from your
`git config`. To sign off commits already on a branch:

```sh
git rebase --signoff main
git push --force-with-lease
```

A pull request whose commits are not signed off cannot be merged.

## Development setup

`chatty` uses [uv](https://docs.astral.sh/uv/) for environment and dependency
management, and requires Python ≥ 3.12.

```bash
git clone https://github.com/lanl/chatty.git
cd chatty
uv sync --dev
uv run pre-commit install
```

For RAG development, use `uv sync --python 3.12 --extra rag --extra litkit`.

## Running tests

```bash
uv run pytest -n auto        # in parallel
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```

The suite must not reach a real LLM endpoint, and `tests/conftest.py` refuses DNS
lookups for anything but loopback. Mock HTTP with `respx`, and use the
fixtures in `tests/conftest.py`, which also keep your own config out of the
tests. UI changes may need the Textual snapshots in `tests/__snapshots__/`
regenerated (`uv run pytest --snapshot-update`). Look at the snapshot report
before you commit regenerated snapshots.

CI runs the suite on Linux and macOS (Python 3.12 and 3.13), on Linux with
Python 3.14 and on Windows (Python 3.13), runs the pre-commit hooks and `mypy`,
and checks that every commit is signed off. If some tests fail on your platform
before your change too, say which ones in the PR.

## Fixing bugs

- **Reference the issue.** Put `Fixes #N` in the PR body. If there is no issue for
  the bug, describe it and how to reproduce it.
- **A test that fails without the fix.** Every bug fix comes with a regression
  test that fails on `main` and passes on your branch. Test the behaviour the user
  sees, not the line that changed.
- **Fix related review findings in the PR.** Check neighbouring paths for the
  same bug and fix it there too. File a separate issue for an unrelated bug or
  a design decision and link it under **Left alone**. Filing an issue does not
  clear a blocker.
- **Keep it focused.** One issue, or one family of issues with a shared root
  cause, per PR. Do not reformat or refactor code the fix does not need.

## Before opening a PR

- Use the [PR template](.github/pull_request_template.md), including when you
  open a PR from the command line. You can open it with **Review pending**.
- On your first PR, add your [contributor entry](#credit) or ask a maintainer
  to add it.
- Match the surrounding style. `ruff` and `mypy --strict` must pass.
- Add or update tests for behaviour changes.
- Update `README.md` or `chatty.toml.example` when you add or change a config
  option or command.
- **Do not edit [`CHANGELOG.md`](CHANGELOG.md).** Write a one- or two-sentence
  changelog entry in the PR body instead. The maintainer adds it at release time.
- Pull requests written with AI coding agents are welcome. You are responsible
  for the change. Understand it, run the tests and be ready to answer questions.

## Reviewing a PR

Every PR needs an independent review and passing required checks before merge.
If review is pending, a maintainer arranges it. A person or a separate review
agent can review the PR. The reviewer must have had no part in writing the
changes and must read the entire diff and the code it affects. A careful read
is enough for a small documentation change.

For a small fix on a contributor's branch, maintainers can append signed-off
commits when the author allows edits. Preserve the original commits and credit.
If the branch cannot be edited or the change needs substantial redesign,
explain what needs to change and why.

### What blocks a merge

Block a merge for a concrete failure in any of the following categories.
Give a realistic input or command, the observed and expected results, and
the impact on the user. Use synthetic credentials and public or invented
documents. Keep secrets and private data out of reports, logs and test fixtures.

- **Incorrect behaviour.** A command returns the wrong result, exit status or
  JSON error, crashes, hangs or becomes impractical on a normal workload.
- **Misleading evidence.** A citation points to the wrong passage, a quotation
  drops a minus sign or part of a unit, or verification accepts an unsupported
  claim.
- **Exposure of credentials or private data.** A diagnostic prints a token, an
  error echoes an authorization header, or a command sends private text to an
  unexpected destination.
- **Data loss or unintended writes.** An operation overwrites user files,
  modifies a read-only corpus or deletes the wrong workspace.

Turn a reproduced bug into a regression test. A concern without a concrete
trigger, a wording preference or a correctly refused unsupported input usually
does not block a merge.

### Recording the review

Keep **Review** in the PR body up to date. Start with **Review pending** or
record the commit reviewed, what was checked, and each blocking finding and
its resolution. If there were no blockers, say so. Under **Left alone**, give
the trigger for any remaining nonblocking case and explain why it can wait.

If you push more commits, list them with a brief description. The next review
can focus on those commits and the paths they affect. Update **Review** with
the latest commit checked. Merge only when independent review covers the
current head and all blockers are resolved.

## Contributing a recipe

A recipe is a short guide that helps an AI agent do one kind of job with Chatty,
text-fetch and LitKit, such as finding every published model of a system. Recipes
live in [`docs/recipes/`](docs/recipes/) and are described in
[ADR 0009](docs/adr/0009-chatty-recipes-job-library.md). To add one:

- **Copy [`docs/recipes/TEMPLATE.md`](docs/recipes/TEMPLATE.md)** to a new file
  named after the job, and add a line for it to the table in
  [`docs/recipes/SKILL.md`](docs/recipes/SKILL.md).
- **Show that the job needs the suite.** Name the capabilities it depends on.
  A job that an agent can do as well without a corpus, such as summarizing one
  paper, does not need a recipe.
- **Keep it short and general.** A recipe is guidance, not a script. Keep worked
  examples out of the recipe; they belong with the demonstrations.
- **Test it.** Have an agent follow the recipe on a small public corpus, and say
  in the PR what you asked and what it delivered.
- **Use only public documents** in examples. Never include confidential,
  export-controlled or personal material.

Recipe pull requests follow the same rules as code: sign off your commits, and
see [Credit](#credit) for how contributors are listed.

## Credit

Everyone whose code is merged is listed in [`CONTRIBUTORS.md`](CONTRIBUTORS.md),
by name with GitHub handle — `Ada Lovelace (@alovelace)`. Add your entry on your first pull request, or ask a maintainer
to add it for you. We try to get your name right from what you have
already made public: the name on your commits, your GitHub profile, and how you
signed the pull request.

That is a best effort, and it is your name. If you want to be listed
differently, say so on your pull request or open an issue, and we will change
it. You can ask for another form of your name, your handle only, a different
handle, or no listing at all.

The advisory **contributors listed** check reads each PR's commit authors from
GitHub and looks for their handles in the list. For commits GitHub cannot link
to an account, it checks the recorded name against listed names and handles.
It skips bots. If someone is missing, add their entry on the same PR. If the
branch cannot be edited, a maintainer can add the entry immediately after merge.

With an authenticated GitHub CLI, run `python3 ci/contributors.py check --pr NUMBER`
for a PR (replace `NUMBER` with its number), or `python3 ci/contributors.py check --all`
to audit the default branch against your local copy of the list. GitHub's PR
endpoint returns up to 250 commits. Check additional commits and
`Co-authored-by` trailers manually when assigning credit.

## Suite documentation

Edit user guides in `docs/`. The installation pages include sections of
`README.md` with the same pinned commands the release workflow tests. Preserve
the snippet markers and run the following command from the repository root.

```sh
uv run --no-project --python 3.12 --with zensical==0.1.6 zensical build --clean --strict
```

Replace `build --clean --strict` with `serve` to preview locally. Pull requests
build the site. The documentation workflow publishes `build/site` to
[GitHub Pages](https://lanl.github.io/chatty/) after merge to `main`.

The editable SVGs in `docs/assets/` show a Steller’s jay for Chatty Suite,
a greater roadrunner for text-fetch and a great horned owl for LitKit.
Keep the marks and README cards in sync with the two component repositories.
