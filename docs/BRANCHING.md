# Branching and pull requests

This is the working agreement for branches, pull requests and merges. It also records
exactly what GitHub enforces today, so nobody mistakes a team convention for a
platform guardrail.

Facts below were read-only verified on **2026-12-07** with the GitHub CLI against
`CenturionIntelligence/Shinning-Tokens`.

## What GitHub actually enforces on `main`

One repository ruleset exists, `Basic_Rules` (id `28878615`), and it is marked
`enforcement: active`. It defines the rules `deletion`, `non_fast_forward`,
`required_signatures` and `update`, with no bypass actors. **However, its target
condition is empty:**

```
$ gh api repos/CenturionIntelligence/Shinning-Tokens/rulesets/28878615
"conditions": {"ref_name": {"exclude": [], "include": []}}
```

An empty `include` list matches no refs, so the ruleset protects nothing. The
effective-rules endpoint confirms it:

```
$ gh api repos/CenturionIntelligence/Shinning-Tokens/rules/branches/main
[]
```

Classic branch protection is likewise absent:

```
$ gh api repos/CenturionIntelligence/Shinning-Tokens/branches/main/protection
{"message":"Branch not protected", ... "status":404}
```

Repository merge settings:

| Setting | Value |
|---|---|
| `default_branch` | `main` |
| `allow_merge_commit` | `true` |
| `allow_squash_merge` | `true` |
| `allow_rebase_merge` | `true` |
| `delete_branch_on_merge` | `false` |

**Conclusion: `main` is effectively unprotected.** There is no required review, no
required status check, no linear-history rule, no enforced signature and no
force-push or deletion block in effect, because the only ruleset targets zero
branches. The `CI` workflows (`.github/workflows/ci.yml`,
`.github/workflows/portability.yml`) run on every push and pull request, but no
check is marked required. Everything below is therefore **team policy, not a gate
GitHub will apply for you** — review it yourself and do not rely on the platform
to stop a force-push to `main`.

## Branch names

Always work on a branch; do not commit directly to `main`. Use a lowercase,
kebab-case description after one of these prefixes:

| Prefix | Use for |
|---|---|
| `main` | The integration branch. Only merges land here. |
| `feat/` | A new capability or user-visible behaviour. |
| `fix/` | A defect fix. |
| `refactor/` | A behaviour-preserving restructure. |
| `chore/` | Tooling, dependencies, CI, repository hygiene. |
| `docs/` | Documentation only. |

Rules:

- `feat/add-jsonl-export`, `fix/retry-on-429`, `docs/branch-and-pr-workflow`.
- One concern per branch. Unrelated work goes on a separate branch.
- Keep the description short (roughly 40 characters) and in the imperative mood.
- The old `feature/` prefix and bare names such as `portal-run-tracking` are legacy;
  do not add new ones.

## When to branch from `main`

Start from the current `origin/main` head, never from another feature branch:

```sh
git fetch origin
git switch main
git pull --ff-only
git switch -c feat/add-jsonl-export
```

If `main` moves while your PR is open, merge `origin/main` **into your branch** (or
rebase only your own, unshared commits). Never rewrite `main`; see the merge policy
below.

## Required local gate

Before pushing, `make check` must pass. It runs the same commands as CI:

```sh
make check   # lint, fmt-check, types, test, audit, paths, secrets, licenses
```

| Target | Command |
|---|---|
| `lint` | `uv run ruff check src tests tools` |
| `fmt-check` | `uv run ruff format --check src tests tools` |
| `types` | `uv run pyright` — **advisory** until the pre-existing errors reach zero |
| `test` | `uv run pytest -q -m "not integration"` |
| `audit` | `uv run --frozen python -m tokenizer_lab.publish.publication audit --source-only` |
| `paths` | `uv run python tools/check_paths.py` |
| `secrets` | `uv run python tools/check_secrets.py` |
| `licenses` | `uv run python tools/check_licenses.py` |

A fresh checkout skips integration tests whose tokenizer assets are absent. Report
skips as skips, never as passes; the nightly job treats a skipped integration test as
a failure.

## Pull requests

- **One concern per PR.** A reviewer should be able to state what changed and why in
  one sentence. Split refactors from behaviour changes.
- **Title:** `type: imperative summary`, matching the branch prefix, at most 72
  characters, no trailing period. Example:
  `refactor: move publication into tokenizer_lab.publish`.
- **Body:** fill the template — *What and why*, *Evidence* (a concrete before/after
  number, link or command output), *Checks*, and the reviewer checklist.
- Open as a draft while incomplete; mark ready only when `make check` is green and
  the evidence is in.
- Link the issue the PR closes when one exists.

## Merge policy

**`main` moves forward by merging; it is never rewritten.** The repository keeps its
history and tags. This is the recorded engineering decision (see
`docs/ENGINEERING_PLAN.md`, decisions 1 and 2).

- **Default — create a merge commit** (`--no-ff`). This is how recent PRs landed and
  keeps the branch context on `main`.
- **Squash** only when a branch is a heap of WIP commits that collapse to one
  logical change; the squashed commit keeps the `type:` title.
- **Do not use rebase-and-merge for `main`.** It rewrites every commit id on the
  shared branch.
- **Never force-push `main`.** Since the ruleset does not actually target `main`,
  nothing on the server will stop `git push --force origin main` — do not do it.
- Merging is a human action. Do not merge a PR whose checks are red; the advisory CI
  is the only automated evidence you have.

## Retiring merged branches

`delete_branch_on_merge` is `false`, so merging does **not** clean up the head branch.
After a PR is merged, its owner deletes the branch by hand:

```sh
git push origin --delete feat/add-jsonl-export   # remote
git branch -d feat/add-jsonl-export              # local, only if fully merged
git fetch --prune                                # drop stale remote-tracking refs
```

Delete only branches whose work is merged into `main` (or whose PR is closed and
abandoned after review). Never delete a branch with an open PR or unmerged commits.
Dependabot branches are managed by Dependabot; leave them alone.

## Branch inventory (audit 2026-12-07)

Read-only snapshot. **Recommendations only — nothing was deleted.**

### Merged into `main`: safe to delete (15)

| Branch | Merged via |
|---|---|
| `chore/production-baseline` | PR #1 |
| `chore/cohort-migration` | PR #2 |
| `chore/cohort-readers` | PR #5 |
| `chore/licence-and-secret-gates` | PR #17 |
| `chore/security-hygiene` | PR #7 |
| `docs/guide-eleven` | PR #6 |
| `feat/runner-api-client` | PR #24 |
| `feature/BMP-0001-added_more_detail` | direct history (no PR) |
| `feature/ai-project-kickoff` | direct history (no PR) |
| `portal-run-tracking` | PR #23 |
| `refactor/core-subpackage` | PR #18 |
| `refactor/corpora-subpackage` | PR #19 |
| `refactor/explicit-data-root` | PR #22 |
| `refactor/publish-subpackage` | PR #21 |
| `refactor/studies-subpackage` | PR #20 |

PRs #3 (`docs/architecture-baseline`) and #4 (`fix/restore-v4-10-1-notebook`) are
merged and their remote branches are already gone.

### Open PR — keep (9)

| Branch | PR |
|---|---|
| `dependabot/github_actions/actions/cache-6.1.0` | #10 |
| `dependabot/github_actions/actions/checkout-7` | #9 |
| `dependabot/github_actions/actions/upload-artifact-7` | #8 |
| `dependabot/github_actions/astral-sh/setup-uv-7` | #11 |
| `dependabot/uv/huggingface-hub-2.5.0` | #16 |
| `dependabot/uv/pyarrow-26.0.1` | #12 |
| `dependabot/uv/pytest-9.2.0` | #13 |
| `dependabot/uv/regex-2026.12.2` | #14 |
| `dependabot/uv/sentencepiece-0.2.3` | #15 |

### Stale

No branch is both unmerged and PR-less. The two `feature/*` branches are merged but
old (last touched 2026-10-23 and 2026-11-28) and predate the naming convention; they
belong in the delete list above. Re-run
`git branch -r --no-merged origin/main` and `gh pr list --state all` before a cleanup
sweep, because this table ages.

Shortly after this snapshot, parallel work opened PR #25 (`refactor/server-package`)
and PR #26 (`refactor/tools-launchers`); both are open and unmerged — keep them.
Branches appear and disappear as work proceeds, so treat this section as a dated
observation, not a live list.
