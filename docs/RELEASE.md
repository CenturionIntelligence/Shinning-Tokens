# Prepare and publish release 0.2.3

This guide covers the **GitHub source/release assets and static explorer**. Application **0.2.3** contains **54 profiles**; the latest result cohort **v0.4** uses protocol **intrinsic-v0.2**. Publication, repository visibility and the hosted Site audience are separate owner actions.

> **Current state (verified 2026-12-07):** no release asset is published for this version, and `artifacts/releases/0.2.3/` does not exist in a fresh checkout. `artifacts/` is gitignored on purpose. The files described below are produced locally by the builder and become release assets only after a human builds and uploads them. Never describe, link to or hash an artifact that has not been built and uploaded.

## Versioning and changelog

`[project].version` in `pyproject.toml` is the single source of truth and follows [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html):

| Change | Bump |
|---|---|
| Incompatible CLI, config, result-schema or data-format change | MAJOR |
| New profile, dataset, study or user-visible capability | MINOR |
| Fix, wording or internal change with unchanged interfaces | PATCH |

`CHANGELOG.md` holds one `## <version> — <YYYY-MM-DD>` section per release, newest first. Result-cohort labels (`v0.1`–`v0.4`), measurement protocol labels (`intrinsic-v0.2`) and schema versions are separate identifiers and are not bumped with the application version.

These locations must always agree with `pyproject.toml`:

| Location | What is checked |
|---|---|
| `pyproject.toml` | `[project].version` (source of truth) |
| `CITATION.cff` | `version:` |
| `CHANGELOG.md` | newest `## <version>` heading |
| `uv.lock` | the editable `shining-tokenizer-lab` package block |
| `src/tokenizer_lab/__init__.py` | `__version__` |
| `README.md` | release line, starter ZIP name and application-version mention |
| `docs/RELEASE.md` | title, application-version mention and artifact file names |

One stdlib-only command updates every location and prepends the changelog section:

```sh
uv run python tools/release/bump.py 0.3.0 --note "Added ..." --note "Fixed ..."
uv run python tools/release/bump.py --check
```

`--check` exits non-zero and names every drifting file and line. `make release-check` runs it locally and CI runs it on every push, so version skew cannot merge. The tool never runs git; review the diff, run `make check`, commit, then create the tag.

Tags are `v<version>` (for example `v0.3.0`), created from the reviewed version commit.

### Existing tags need an owner decision

The repository currently has two tags, both pointing at commit `2dc5c5f`:

| Tag | State | What should happen |
|---|---|---|
| `0.2.3` | published history; missing the canonical `v` prefix | keep it as-is; do not move or force-push it |
| `0.2.3(More)` | malformed: not valid semver and not `v<version>` | record its contents in this release history before deleting it; deletion is an owner action |

This guide documents the target convention but does not move, delete or recreate tags. A human owner decides whether to keep `0.2.3` as a legacy name, delete the malformed `0.2.3(More)`, and start the `v<version>` convention with the next release. Rewriting a published tag is never part of a routine release.

## Release contents

The builder writes these files to `artifacts/releases/<version>/`; the directory is generated, gitignored and absent until built:

| Artifact (generated, not committed) | What it contains |
|---|---|
| `tokenizer-lab-0.2.3-source.tar.gz` | Code, documentation, configs, input manifests, notices, aggregate results and saved measuring sources. No original-text payloads, tokenizer assets, model weights or per-document checkpoints. |
| Four `tokenizer-lab-0.2.3-starter-<target>.zip` files (`macos-arm64`, `macos-x86_64`, `windows-x86_64`, `linux-x86_64`) | One pinned runtime, locked native dependencies, current 54-profile catalog, local UI and saved aggregates. **0 tokenizer / 0 corpus-language payloads**. |
| `tokenizer-lab-0.2.3-explorer.zip` | The complete prepared static `site/` tree: saved inventories, maps, compressed text, aggregate results and multipart starter downloads. No model weights. |
| `release-manifest.json`, `SHA256SUMS` | Artifact byte sizes, SHA-256 values, scope and validation status. Generated with the artifacts; they do not exist in a fresh checkout. |
| `RELEASE_NOTES.md` | Ready-to-use release description with measured results and limits. Generated with the artifacts. |
| `validation.json` | Publication checks, platform verification scope and local evidence. Generated with the artifacts. |

Generated distributions are release attachments, not regular Git files. GitHub blocks regular repository files above **100 MiB**; keep the large archives in Releases. [GitHub's size guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

## Build from the prepared checkout

```sh
uv sync --frozen --extra test
uv run --frozen pytest -q
uv run --frozen python -m tokenizer_lab.publish.publication starters
uv run --frozen python -m tokenizer_lab.publish.publication source
uv run --frozen python -m tokenizer_lab.publish.publication audit
uv run --frozen python -m tokenizer_lab.publish.publication package
uv run --frozen python -m tokenizer_lab.publish.publication verify
```

The starter builder uses the pinned runtime archives and `uv.lock` wheels, reuses matching cached inputs, installs zero selected tokenizer/corpus payloads, and writes checksum-verified multipart downloads. It never substitutes a tokenizer or rewrites a frozen measurement cohort. A matching already-built starter is reused; stale source inputs trigger a fresh staged build rather than relabelling an old ZIP.

`source` is curated: only declared project directories and two established experiment folders are included. It excludes local custom tokenizer registrations, caches, credentials, unrelated `experiments/gemma-270m-tpu-pilot/`, model weights and raw observation checkpoints. Every member has a recorded size/hash. Source-generation does not depend on committing unrelated local work.

`audit --source-only` checks versions, inventories, aggregate counts, audit-chain hashes, local Markdown links, public-source secret patterns and regular Git file sizes without requiring binary starter downloads. The full audit additionally checks release ZIPs, multipart reconstruction, static-asset sizes, source members and every packaged starter member against its manifest. It does not claim to re-run all historical tokenizer measurements.

When files change after preparing artifacts, rebuild the affected artifacts and repeat the audit. A source checksum and a dataset checksum identify different bytes. The source archive's manifest deliberately excludes its own generated checksum/index to avoid circular hashes.

## Verification scope

The current source test result and exact release validations are in `validation.json` once built. Asset-dependent integration tests can skip on a fresh source-only checkout. Local tokenizer study audits remain in `results/v0.2`, `results/v0.3` and `results/v0.4`; the combined chain retains **23,304,780 observations / 46,818 checkpoints** without claiming one simultaneous re-audit.

The Apple Silicon starter is extracted into a new path, its members checked, and its bundled interpreter exercised with external networking blocked. Windows, Linux and Intel Mac packages are built and hash-checked but their native execution remains **deferred**. `.github/workflows/portability.yml` is manual-only so publishing this candidate does not automatically run those deferred jobs. Do not promote package checks to native-execution claims.

## Release checklist

Run in order; the first four lines are local, the rest need a human with repository and release access.

- [ ] `uv run python tools/release/bump.py <version> --note "..."` — one commit with every version location and the new changelog section.
- [ ] `make release-check` and `make check` pass; `git status --short` is clean.
- [ ] `uv run --frozen python -m tokenizer_lab.publish.publication starters source audit package verify` completes on the release commit.
- [ ] Review `release-manifest.json`, `SHA256SUMS`, `validation.json`, the release diff and upstream notices; confirm no skipped test is presented as a pass.
- [ ] Human: create the annotated tag `v<version>` from the reviewed commit and push it. Never move an existing tag.
- [ ] Human: create a draft GitHub release from `RELEASE_NOTES.md`, attach exactly the files listed by `release-manifest.json`, and verify the uploaded hashes before publishing.
- [ ] Human: decide repository visibility and the hosted Site audience; both are owner actions.
- [ ] Human: publish the static explorer separately and never expose the loopback Python API.

## Publish the prepared candidate

1. Review `validation.json`, `SHA256SUMS`, this release's diff and the upstream notices. The known wrapper, sampling and normalization limits are in the release notes. These files exist only after the build above.
2. Sign in to the correct GitHub account and verify write access to `CenturionIntelligence/Shinning-Tokens`. The repository is **public** (visibility checked 2026-12-07). That URL is the canonical repository address across the documentation, metadata and site content; the former `godkdf/Shinning-Tokens` address still redirects, but do not reintroduce it in new files.
3. Push the reviewed source commit to the existing repository. Do **not** create a second tag for `0.2.3`: it is already tagged. For the next release, create `v<version>` from that exact commit and a draft GitHub release using `RELEASE_NOTES.md`.
4. Attach all files listed by `release-manifest.json`, plus its manifest/checksums/validation/notes. Verify the uploaded hashes before publishing the draft. The builder does not create a remote release or change visibility.
5. Repository visibility is an explicit owner decision. Prepare and review in private if required, but do not change visibility as part of a release run.
6. Publish the static explorer separately when requested. Use the existing Site and preserve its audience. The deployable content is the prepared `site/` directory; it contains compressed data and multipart downloads. **Do not expose the loopback Python API.**

The source repo, static hosted explorer, standalone starter packages and original tokenizer assets are separate distributions. A successful Git push does not upload ignored release assets or update the hosted Site. A prepared local package is not a deployed URL, and no release asset is implied until it is uploaded and hash-verified.
