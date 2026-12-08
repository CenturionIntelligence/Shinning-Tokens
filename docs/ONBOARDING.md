# Onboarding

Five minutes from clone to a running explorer.

## 1. Requirements

Python 3.11+ and [uv](https://docs.astral.sh/uv/). No model weights are needed.

```sh
git clone https://github.com/CenturionIntelligence/Shinning-Tokens.git
cd Shinning-Tokens
uv sync --frozen --extra test
```

## 2. Check the install

```sh
uv run --frozen tokenizer-lab doctor     # reports cached assets, fetches nothing
uv run --frozen pytest -q                # unit tests; asset tests skip when inputs are absent
```

A skipped integration test means the asset is missing — it is not evidence that the
path passed.

## 3. Run the app

```sh
uv run --frozen tokenizer-lab launch
```

The launcher opens at `http://localhost:8765/launcher.html`. Select only the tokenizers,
benchmarks and languages you need in **Downloads & storage**; nothing is fetched
implicitly. The server is loopback-only by design.

## 4. Change something

```sh
make sync      # uv sync --frozen --extra test --extra dev
make lint      # ruff check src tests
make fmt       # ruff format src tests
make types     # pyright (advisory until the error count is zero)
make test      # unit tests
make audit     # publication audit --source-only
make check     # lint + types + test + audit
```

Work one change per branch and open a pull request; the template asks for a concrete
before/after number and a verification command. CI runs the same commands.

## Conventions

- **Frozen cohorts are evidence.** Never edit `results/v0.1` … `v0.4`; a new run creates
  a new cohort. If a cohort moves, it moves to a release asset, and
  `results/cohorts.json` records where.
- **Nothing above 20 MB is committed.** Big payloads ship as release assets.
- **No weights, no `trust_remote_code`.** Only tokenizer assets are loaded.
- **Aliases require an identical full pipeline**, not just an identical vocabulary.
- **Label scoring conventions.** NFC-normalized results stay separated from
  original-byte results.
- **Notebooks are added, never overwritten** (see `experiments/gemma-270m-colab/NOTEBOOK_VERSIONING.md`).

## Where to read next

- [Architecture](ARCHITECTURE.md) — how the pieces fit and where to extend.
- [Data card](DATA_CARD.md) — corpora, cohorts and their limits.
- [Glossary](GLOSSARY.md) — the vocabulary used across docs and output.
- [Release](RELEASE.md) — how a release is prepared and published.
- [Engineering plan](ENGINEERING_PLAN.md) — what is being hardened and in what order.
