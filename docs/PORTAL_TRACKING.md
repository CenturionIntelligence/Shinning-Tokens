# Portal run tracking

The Centurion portal is the lab's read model. Its ingestion and runner APIs are
the only write paths (portal ADR 0005), and the Shinning-Tokens repository now
uses them to record Gemma-270M training pilots as portal runs: status, metric
points, tokenizer registry id, notebook and git revision. The runner API is what
a managed Colab launch uses; the ingestion API is the generic path for any
client holding a portal token.

The portal stores **metadata only**. Weights, corpus text, notebook contents and
credentials never leave the machine; the run points at the evidence in this
repository with the git revision and notebook name.

## Setup

1. Create an ingestion token with the `ingest:write` scope (an administrator can
   do it in **Admin → Tokens**, or with `centurion-portal create-token --name
   shinning-colab`).
2. Export it for the CLI:

   ```bash
   export CENTURION_PORTAL_TOKEN='cp_…'
   export CENTURION_PORTAL_URL='https://centurion-intelligence-internal-portal.fly.dev'  # optional
   ```

The client reads `CENTURION_PORTAL_TOKEN`, `CENTURION_PORTAL_URL`,
`CENTURION_PORTAL_QUEUE` (offline queue path, default
`.tokenizer-lab/portal-queue.jsonl`) and `CENTURION_PORTAL_STATE_DIR` (local run
records, default `.tokenizer-lab/runs`). Both local paths are git-ignored.

## Reporting a run with the CLI

The natural key is `source_system` + `source_id`; `source_system` is always
`shinning-tokens`. `submit` prints the generated `source_id` and portal
`run_id` — keep the `source_id` for the rest of the run.

```bash
# 1. Start (or update) a run
uv run tokenizer-lab runs submit \
  --tokenizer jais \
  --notebook experiments/gemma-270m-colab/v4_10_1/notebooks/gemma_270m_colab_v5e1_V4_10_1__jais.ipynb \
  --git-revision "$(git rev-parse --short HEAD)"

# 2. Send metric points while training
uv run tokenizer-lab runs metric \
  --source-id jais-20261206T200000Z-1a2b3c4d \
  --name finewiki_bpb --step 1200 --value 1.941

# 3. Finish
uv run tokenizer-lab runs finish \
  --source-id jais-20261206T200000Z-1a2b3c4d \
  --tokenizer jais \
  --notebook experiments/gemma-270m-colab/v4_10_1/notebooks/gemma_270m_colab_v5e1_V4_10_1__jais.ipynb \
  --status completed --gpu-hours 1.23

# 4. Check what the portal recorded
uv run tokenizer-lab runs status --source-id jais-20261206T200000Z-1a2b3c4d
```

`--dry-run` prints the exact JSON body and sends nothing. `runs flush` replays
writes that were queued while the portal was unreachable.

Run names default to `gemma-270m-<tokenizer>-pilot`. `finish` sends the same
default name; pass `--name` to both if you override it.

`submit` also stores the submitted record under the state dir. The portal's run
upsert replaces every optional column, so `finish` merges that stored record
(config, `started_at`, `git_revision`) instead of erasing it. Run `finish` from
the same checkout, or set `CENTURION_PORTAL_STATE_DIR` to the directory used for
`submit`.

## Reporting from Colab

`experiments/gemma-270m-colab/portal_tracking.py` is standalone (standard
library only), so a notebook can upload the file and import it without
installing the package. Store the token in the Colab secrets panel as
`CENTURION_PORTAL_TOKEN`; the helper reads the environment first and
`google.colab.userdata` second.

```python
from portal_tracking import ColabTracker

tracker = ColabTracker("jais", "gemma_270m_colab_v5e1_V4_10_1__jais.ipynb")
tracker.start()

tracker.metric("loss", step=500, value=2.31)
tracker.metric("finewiki_bpb", step=1200, value=1.941)

tracker.finish(gpu_hours=1.23)      # or finish("failed") / finish("killed")
```

`tracker.flush()` replays the offline queue if the session lost the network. The
queue file survives a Colab session only if it is on mounted Drive; upload the
file there if a lost session must not lose its run record.

## Runner API (managed Colab launch)

A managed launch creates the run in the portal and issues a run-scoped `tr_`
token. The launch exports the runtime's environment and the notebook reports
through the runner API; the token, not the body, identifies the run.

| Variable | Value |
|---|---|
| `CENTURION_RUN_TOKEN` | the run token (`tr_…`); authorises one run only |
| `CENTURION_RUNNER_URL` | the runner endpoint, e.g. `https://…/api/v1/runner` |
| `CENTURION_RUN_ID` | the portal run id, for display in notebook output |
| `CENTURION_RUNNER_QUEUE` | optional offline queue path, default `.tokenizer-lab/runner-queue.jsonl` |

| Call | Body | Answer |
|---|---|---|
| `POST /heartbeat` | `status` (`queued`/`running`, optional), `message`, `colab_runtime_id`, `colab_session_id`, `colab_execution_id` | `{ok, status}` |
| `POST /metrics` | `{"points": [{"metric_name", "step", "ts", "value"}]}`, at most 5,000 points | `{ok, accepted}` |
| `POST /events` | `kind`, `message` (at most 2,000 characters) | `{ok, status}` |
| `POST /complete` | `result`, a JSON object of at most 8 KiB | `{ok, status: "completed"}` |
| `POST /fail` | `error`, `result` (optional) | `{ok, status: "failed"}` |

`complete` and `fail` end the run and revoke the token. A later report is
`409` and names the final status — the client stops, it never retries a
finished run. Any other 4xx is permanent; only an unreachable portal is queued
and replayed with `runs runner flush`. Metric samples are idempotent per
`(run, metric_name, step)`; a retried heartbeat or event can appear twice.

```bash
export CENTURION_RUN_TOKEN='tr_…'
export CENTURION_RUNNER_URL='https://centurion-intelligence-internal-portal.fly.dev/api/v1/runner'

uv run tokenizer-lab runs runner heartbeat --status running --message "notebook started"
uv run tokenizer-lab runs runner metric --name finewiki_bpb --step 1200 --value 1.941
uv run tokenizer-lab runs runner event --kind phase --message training
uv run tokenizer-lab runs runner complete --result '{"bpb": 1.941}'
uv run tokenizer-lab runs runner fail --error "training stopped"
uv run tokenizer-lab runs runner flush
```

### Notebook reporting

`experiments/gemma-270m-colab/v4_10_1/build_suite.py` embeds a reporter cell in
every notebook it generates, so a managed launch reports without editing the
notebook:

- the reporter starts after the cell that reads `HF_TOKEN`, before preparation;
- it posts a heartbeat every 120 seconds and replays the offline queue when the
  network returns;
- the closing cell posts the run's metrics (`finewiki_bpb`,
  `mean_text_token_loss`, `in_mix_bpb`, `tokens_per_second`, `training_seconds`,
  `scored_tokens`, `updates`) and completes the run with a small summary.

The reporter is inline and the notebook stays single-file. Without
`CENTURION_RUN_TOKEN` it prints `Centurion reporting disabled` and is a no-op,
so a manual run is unchanged. To report from a notebook that was not built by
the current `build_suite.py` — the 54 pinned V4.10.1 notebooks, for example —
instrument a copy:

```bash
uv run python experiments/gemma-270m-colab/portal_tracking.py \
  experiments/gemma-270m-colab/v4_10_1/Tokenizer_Lab_V4_10_1_notebooks/notebooks/gemma_270m_colab_v5e1_V4_10_1__qwen25.ipynb
# writes gemma_270m_colab_v5e1_V4_10_1__qwen25_portal.ipynb
```

A managed launch patches the pinned notebook itself, so this is the path for a
hand-launched copy. `tests/test_portal_runner.py` runs that path — instrument
the tracked qwen25 notebook, execute the inserted cell against a loopback fake
runner, report and complete — without live credentials.

## Lifecycle and mapping

| Portal status | When |
|---|---|
| `queued` | A run is registered but has not started (optional) |
| `running` | `runs submit` / `tracker.start()` |
| `completed` | `runs finish --status completed` |
| `failed` | The notebook or CLI marks a failed run |
| `killed` | The run was stopped (timeout, cancellation) |

Metric names used by the pilots include `loss`, `finewiki_bpb`,
`in_mix_bpb`, `tokens_per_second`, `scored_tokens` and `peak_gib`. The portal
stores one point per `run + metric_name + step`; re-sending the same point is
idempotent (`unchanged`).

## API contract used

- `POST /api/v1/ingest/runs` — required `source_system`, `source_id`, `name`,
  `status`; optional `project` (created when absent), `model_family`,
  `git_revision`, `config`, `started_at`, `ended_at`, `gpu_hours`, `owner`.
- `POST /api/v1/ingest/metrics` — required `metric_name`, `step`, `ts`, `value`
  and a run reference (`run_source_system` + `run_source_id`).
- `GET /api/v1/runs` and `GET /api/v1/runs/{id}` — read back status; the read API
  does not expose metric series.
- Batches are capped at 5,000 items and 8 MiB per request; retries reuse one
  `Idempotency-Key`.

Portal error bodies (`error.code` / `error.message`) become `PortalError` with
the same `status` and `code`. A 4xx is permanent (the CLI exits 2); only a
network failure is queued for replay.

## Testing

`tests/test_portal.py` runs the ingestion client, CLI and Colab helper against a
loopback fake portal: payload shapes, idempotency header, transient-500 retry,
missing token, offline queue and flush, and the `--dry-run` path.

`tests/test_portal_runner.py` does the same for the runner path: heartbeat,
metrics, events, complete and fail payloads, the `409` finished semantics, the
offline queue, the `runs runner` CLI, the Colab `RunnerTracker`, and the
notebook reporter cell (including one real pinned notebook instrumented and
run against a fake runner).

```bash
uv run pytest -q tests/test_portal.py tests/test_portal_runner.py
```
