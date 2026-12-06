# Portal run tracking

The Centurion portal is the lab's read model. Its ingestion API is the only write
path (portal ADR 0005), and the Shinning-Tokens repository now uses it to record
Gemma-270M training pilots as portal runs: status, metric points, tokenizer
registry id, notebook and git revision.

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

`tests/test_portal.py` runs the client, CLI and Colab helper against a loopback
fake portal: payload shapes, idempotency header, transient-500 retry, missing
token, offline queue and flush, and the `--dry-run` path. Run it with:

```bash
uv run pytest -q tests/test_portal.py
```
