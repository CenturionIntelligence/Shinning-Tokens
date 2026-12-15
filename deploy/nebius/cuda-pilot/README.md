# Nebius Phase 0 — CUDA deepseek_v41 Gemma-270M pilot

A minimal, reproducible CUDA container that runs the **V4.10.1 deepseek_v41
Gemma-270M tokenizer-screening pilot** on one NVIDIA GPU (Phase 0 profile:
RTX6000-a, uk-south2) without installing JAX/Flax, initializing a TPU client,
mounting Google Drive, or using a Colab runtime.

Source notebook/runner: `experiments/gemma-270m-colab/v4_10_1/notebooks/gemma_270m_colab_v5e1_V4_10_1__deepseek_v41.ipynb`
and `experiments/gemma-270m-colab/v4_10_1/runners/deepseek_v41.py`.
`nebius_cuda_pilot/v4101_reference.py` is a vendored copy of the pinned runner
(original SHA-256 `2032732a23ec440ef0a4e041802e8daf99a4c5a4c3717e85deee821baaea6488`;
this copy adds `distribution_version()`/`pipeline_package_versions()` so the
unused optional `tiktoken`/`sentencepiece` distributions are recorded as null
instead of raising `PackageNotFoundError`; current SHA-256
`33469dc0ae8a8e381449c63bc62b25b25b0d876ec27ed158657cf4149dc92c7a`); its NumPy corpus/tokenizer preparation functions are otherwise
reused unchanged. Its JAX accelerator functions are never imported or called,
and JAX/Flax/optax/gemma are not installed in the image (the Dockerfile
asserts this at build time).

## Files

| Path | Purpose |
|---|---|
| `Dockerfile` | linux/amd64 image on `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385` |
| `requirements.txt` / `requirements.lock` | direct pins from the V4.10.1 notebook lock + boto3 (numpy 2.4.6 for Python 3.11); full transitive lock with hashes for Python 3.11 / x86_64-manylinux |
| `nebius_cuda_pilot/model.py` | torch Gemma3_270M: 18 layers, width 640, hidden 2048, 4 query / 1 KV heads, head_dim 256, QK-norm, 5 local(512)/1 global RoPE, tied embedding, GELU-tanh gated MLP, BF16 compute / FP32 master weights |
| `nebius_cuda_pilot/schedule.py` | V4.10.1 3M-short/1M-long cycle, lr warmup, bounded dispatch, delayed batch discovery and OOM fallback |
| `nebius_cuda_pilot/data_prep.py` | pinned tokenizer asset + corpus/tokenization/packing reuse; prepared-cache verification/loading |
| `nebius_cuda_pilot/train.py` | 1,200 s training loop, evaluation, checkpoint, result JSON |
| `nebius_cuda_pilot/telemetry.py` | direct `/api/v1/runner` heartbeat/metrics/events/complete/fail client (`CENTURION_RUNNER_TOKEN`, `CENTURION_PORTAL_URL`) |
| `nebius_cuda_pilot/artifacts.py` | large outputs under `CENTURION_ARTIFACT_PREFIX` (local mount, `file://`, `s3://`, or bucket+prefix env) |
| `nebius_cuda_pilot/cli.py` | bounded entrypoint (`--phase preflight|prepare|train|all`, `--max-seconds`, `--max-updates`) |

## Protocol kept faithful

* **Model**: Gemma3_270M transformer/norm parameters **100,326,016**; tied
  input/output table **129,283 × 640**; total **183,067,136** parameters.
  Random FP32 master weights, seed 42, zero pretrained weights.
* **Optimizer**: AdamW, lr **0.0003**, 5-update linear warmup then constant
  (optax `linear_schedule(0, lr, 5)` + `constant_schedule`), global grad-norm
  clip **1.0**, weight decay **0.01 masked to ndim > 1**, β=(0.9, 0.999),
  ε=1e-8, BF16 compute.
* **Training window**: one **1,200 s** timed attempt (no retry/restore),
  initial batches **3×1024 / 1×2048**, 16 updates per dispatch, exact
  3M-short / 1M-long token cycle boundary dispatch, minimum 5 updates.
* **Delayed discovery**: starts after **1,000** updates (or earlier after a
  recoverable OOM fallback), 16-update measurement windows, +1 candidates,
  2% useful tokens/s acceptance, lock once, 85% memory admission, safety cap
  32, **256-update** discovery budget, lock on <60 s remaining.
* **Data**: frozen 256 MiB V4.10.1 expanded corpus, 16-language FineWiki
  holdout + in-mix eval, native deepseek_v41 encoding once, exact byte
  ownership, packed 1,024 and 2,048 contexts, fixed 1,024-context eval.
* **Checkpoint**: one weights-only FP32 artifact, optimizer resume not
  supported, no restore check.
* **Telemetry**: runner API heartbeat thread, `loss`/`tokens_per_second`/
  `gradient_norm` metrics, phase events, terminal `complete`/`fail`; a `409`
  response (cancelled/terminal run) stops training and exits 130. The runner
  token is never logged or written into outputs.

## Container image

Base (digest pinned in `Dockerfile`):
`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385`
(CUDA 12.8, cuDNN 9, PyTorch 2.9.1, Python 3.11; supports Ada sm_89 and
Blackwell sm_120). Dependency lock: `requirements.lock` (46 packages, all
SHA-256 pinned). No JAX/JAXLIB/Flax/optax/gemma/google-colab packages.

Current image (use this one; push is human-gated and pending user/captain):

* Tag: `cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0-3`
* Local tag: `nebius-cuda-pilot:phase0-3-local`
* Local image ID / OCI image index digest:
  `sha256:bcecf8825abec9d58915177520a1003fb1bd127edbf5e7047cb90f3dbb8d4366`
* Size: 4,592,072,584 bytes (~4.59 GB), linux/amd64
* Built from Shinning-Tokens main
  `7ad1f68a51e4d1d529861eaf16bf42dbf01ffe1d` (PR #38 optional tokenizer
  metadata fix; PR #35 preflight fix included)
* In-container verification (amd64 emulation, no GPU):
  * `pipeline_package_versions()` →
    `{"sentencepiece": null, "tiktoken": null, "tokenizers": "0.23.3"}`
    (exit 0), proving absent optional packages no longer raise during prepare
    metadata.
  * preflight exit 0, no `ModuleNotFoundError`; `jax_installed=false`,
    `jax_imported=false`, `google_colab_installed=false`; torch
    `2.9.1+cu128`, CUDA 12.8, Python 3.11.14.
* Push command (human-gated):
  `~/.nebius/bin/nebius registry configure-helper`,
  `docker push cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0-3`;
  verify with `docker image inspect --format '{{index .RepoDigests 0}}'`.
  **Push is pending user/captain execution; the digest above is the local
  build's OCI index digest and should match the registry RepoDigest.**

Superseded images (do **not** use):

* Tag `cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0-2`, OCI
  image index digest
  `sha256:e4ca01cfc743fe68fe5033cb93e54284a3d297ff4669591045d2850e79774db8`,
  4,592,071,232 bytes local / 4,592,074,854 bytes registry, artifact
  `artifact-e05jghnvnsvbpjcp7z` (ACTIVE, created 2026-12-15T04:28:15.903Z),
  built from `f2cdaaf` (PR #35). Preflight passed live on RTX PRO 6000
  Blackwell, but **prepare failed** at `prepare_tokenizer`:
  `PackageNotFoundError: No package metadata was found for tiktoken`. Fixed by
  PR #38.
* Tag `cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0`, OCI
  image index digest
  `sha256:e64bd41d11a883fed9d2a73020e5ce59665bf58ce560c683ecc57eca955eb541`,
  4,592,073,780 bytes, artifact `artifact-e05hae50pmpwq4wkz0` (ACTIVE).
  Built from `6a4c892` (PR #33 `1108400`). This image **failed live t4
  preflight** with `ModuleNotFoundError: No module named 'google'` because
  `importlib.util.find_spec("google.colab")` raises when the `google` parent
  namespace is absent. Fixed by PR #35.
* Machine-readable evidence: `image-evidence.json`

### Build (linux/amd64)

```sh
cd deploy/nebius/cuda-pilot
docker buildx build --platform linux/amd64 \
  -t nebius-cuda-pilot:phase0-local --load .
```

On this Mac the Docker config directory had to live under the writable
workspace because `~/.docker` is sandbox-protected:

```sh
export DOCKER_CONFIG="$PWD/../../../.docker-config"
export DOCKER_HOST=unix://$HOME/.docker/run/docker.sock
ln -sf /Applications/Docker.app/Contents/Resources/cli-plugins/docker-buildx \
  "$DOCKER_CONFIG/cli-plugins/docker-buildx"
```

### Approved registry push (human-gated)

Nebius Container Registry: `registry-e05ga5wwkds4c0yceb`, project
`project-e05xrakdln00g42fwqx8gs`, region uk-south2. Push path:
`cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:<tag>`.

```sh
# human with IAM credentials (do not paste tokens into chat/logs)
~/.nebius/bin/nebius registry configure-helper
docker tag nebius-cuda-pilot:phase0-local \
  cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0-<sha>
docker push cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0-<sha>
# digest for the job spec:
docker image inspect --format '{{index .RepoDigests 0}}' \
  cr.uk-south2.nebius.cloud/e05ga5wwkds4c0yceb/cuda-pilot:phase0-<sha>
```

If push is delayed, hand the image over as a tar:

```sh
docker save -o nebius-cuda-pilot-phase0.tar nebius-cuda-pilot:phase0-local
```

### Run (Serverless job / Devlab)

Required environment (never bake into the image or logs):

* `HF_TOKEN` — Hugging Face token with access to the gated Stack-smol corpus.
* `CENTURION_PORTAL_URL`, `CENTURION_RUNNER_TOKEN` (`tr_...` run token) —
  telemetry; optional but expected for live proof.
* `CENTURION_ARTIFACT_PREFIX` — e.g. mounted bucket
  `CENTURION_ARTIFACT_PREFIX=runs/<run_id>/<attempt_id>/` with the bucket
  mounted at `/artifacts`; or
  `CENTURION_ARTIFACT_BUCKET=centurion-training-phase0-artifacts`,
  `CENTURION_ARTIFACT_ENDPOINT=https://storage.uk-south2.nebius.cloud`,
  `CENTURION_ARTIFACT_PREFIX=runs/<run_id>/<attempt_id>/`, with
  `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` from the per-run SecretStash
  volume/env (path-style S3 default; override with
  `CENTURION_ARTIFACT_ADDRESSING_STYLE`).

Smoke (bounded, no claim of full protocol; prep + 8 updates):

```sh
docker run --rm --gpus all \
  -e HF_TOKEN -e CENTURION_PORTAL_URL -e CENTURION_RUNNER_TOKEN \
  -e CENTURION_ARTIFACT_BUCKET -e CENTURION_ARTIFACT_ENDPOINT \
  -e CENTURION_ARTIFACT_PREFIX=runs/<run_id>/<attempt_id>/ \
  -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
  nebius-cuda-pilot:phase0-local \
  --phase all --max-updates 8 --max-seconds 900
```

Faithful 1,200 s pilot:

```sh
nebius-cuda-pilot:phase0-local --phase all
# or split phases (prepared corpus can be reused on a persistent /work volume):
nebius-cuda-pilot:phase0-local --phase prepare
nebius-cuda-pilot:phase0-local --phase train
```

`--phase preflight` runs `nvidia-smi` (if present), torch/CUDA/device
inspection, HF/telemetry/artifact env-presence booleans, and asserts JAX was
never imported; it never logs secret values. Bounded args: `--phase`,
`--max-seconds` (0 < t <= 1200), `--max-updates` (>= 1). CPU training is
refused unless `--allow-cpu` is combined with a bounded smoke budget.

Artifacts written under the prefix: `training.jsonl`, `batch_checks.jsonl`,
`weights.pt`, `result.full.json`, `result.json`, `batch_policy.json`,
`context_transitions.json`, `training_memory.json`, `checkpoint_manifest.json`,
`environment.json`, `config.json`, and phase/status/failure JSON. The local
output directory holds only small `result.json`, `attempt_status.json`,
`preflight.json`, `failure.json`, `timed_training.started.json` and markers.
Nothing is written to Google Drive; no large output goes outside the artifact
prefix.

## Expected wall-clock and resource notes

* Container base is ~4.4 GB compressed (pulled once; local build download is
  the main build-time cost).
* Corpus preparation downloads/streams the V4.10.1 source prefixes (256 MiB
  final train text plus eval/holdouts), encodes once and packs both contexts:
  expect roughly **10–25 minutes** on a job node with the pinned HF token and
  network access (longer on cold HF caches / slow egress; Stack-smol terms
  must be accepted by the HF account).
* Training is fixed at **1,200 s** plus initial/final 1,024-context evaluation,
  checkpoint save and upload: expect **~22–30 minutes** total training phase.
  Full `--phase all` job wall-clock is therefore roughly **35–55 minutes**
  (plus image pull and job scheduling) if preparation is not cached.
* Host RAM: prepared arrays are held in NumPy (~2–4 GB per context; peak
  ~7–10 GB during loading/shuffling). Disk for `/work`: ~8–12 GB free
  recommended. GPU: model + optimizer state ~3 GB, full-vocab logits ~1–2 GB
  fp32 per 3×1024 batch; a 48 GB RTX6000 profile has headroom and discovery
  admission stops before the 85% budget. These are estimates to be replaced by
  the live t4 job measurements.

## Deviations from V4.10.1 (also recorded in `result.json`)

1. **Backend**: torch/CUDA replaces JAX/Flax on TPU v5e-1. BF16 compute and
   FP32 master weights are kept; Flax parameter/RNG bit-exactness and XLA
   compiler memory analysis are not reproduced.
2. **Initialisation**: random init uses PyTorch's CPU generator (seed 42,
   normal std 0.01, norms 1.0); the Flax shared-backbone digest does not apply
   across frameworks, so a CUDA-specific `initial_backbone_sha256` is recorded.
3. **Discovery memory admission**: torch CUDA allocator high-water mark with
   linear activation scaling and 10% margin under the same 85% budget replaces
   XLA `memory_analysis`. Regime/2%/window/cap/budget/lock semantics unchanged.
4. **Input staging**: training arrays stay in host NumPy and batches move to
   GPU per update; token/byte/cursor accounting is identical.
5. **Telemetry**: direct runner API from the container replaces the Colab
   `telemetry.jsonl` spool polled by the portal. A 409 stops the run promptly.
6. **Outputs**: artifact prefix replaces Google Drive; tokenizer asset is
   fetched at the pinned HF revision and verified against the pinned SHA-256
   instead of embedded base64.
7. **Profiling**: no XProf diagnostic updates; `profiling_status` is
   `unavailable_for_cuda`. The protocol engineering checks are retained.
8. **Dependencies**: the pinned PyTorch base image supplies Python 3.11, so
   `requirements.lock` is resolved for Python 3.11 and `numpy` is held at
   `2.4.6` (2.5.x requires Python >=3.12). The other direct pins match the
   V4.10.1 notebook lock.
9. **N_CUDA_DEVICE**: the original `002_ONE_V5E` TPU check is replaced by
   `002_ONE_CUDA_DEVICE` (exactly one visible CUDA device).
10. **Optional tokenizer metadata**: the image installs only the HF native
    `tokenizers` path used by deepseek_v41 and omits the unused `tiktoken`/
    `sentencepiece` packages; the vendored `prepare_tokenizer` records null for
    absent optional distributions instead of raising `PackageNotFoundError`.
    Encoding and token IDs use the same pinned tokenizer asset; the pipeline
    metadata hash differs from a notebook where those optional packages were
    installed.

## Evidence checklist (local, offline)

* `python3 -m pytest tests/test_nebius_cuda_pilot.py -q` → **10 passed**
  (protocol constants; no top-level JAX/Colab imports; phase/lr/bounded
  dispatch; discovery state machine; runner telemetry with loopback server and
  409 cancellation; artifact prefix writes; CLI bounds; torch model parameter
  count 100,326,016 + 129,283×640 = 183,067,136; tiny BF16/FP32 forward,
  backward, training step and evaluation).
* `python3 tools/check_paths.py`, `tools/check_secrets.py`,
  `tools/check_licenses.py` → passed (see task evidence).
* `ruff check` / `ruff format --check` on the new test file → see evidence.
* Image build/push evidence: `image-evidence.json` and the section below
  (linux/amd64 build succeeded, import check passed, pushed tag `phase0`
  confirmed at digest `sha256:e64bd41d...`).
* GPU `nvidia-smi`/smoke: **not run in t3**; the t4 live job runs
  `--phase preflight` and a bounded 8-update smoke on RTX6000-a after the
  Tier B confirmation and per-run SecretStash/run IDs are supplied.

## Build/push evidence and remaining gates

* **Source branch**: `feature/nebius-phase0-cuda-pilot` off `origin/main`
  (`3e293e9`), PR #32 squashed to main as `2d996fa`; follow-up fix PR #33
  squashed to main as `110840008d785ff72c2e19a79b85beab28d40342`. Work was
  done in a clone under the portal workspace because the session sandbox
  denies writes outside the workspace; the primary Shinning-Tokens checkout
  and unrelated branches were not modified.
* **Pinned base digest**:
  `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385`
  (linux/amd64, CUDA 12.8, cuDNN 9, PyTorch 2.9.1, Python 3.11).
* **Dependency lock**: `requirements.lock` generated with
  `uv pip compile requirements.txt --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes`
  (46 packages, all `--hash` pinned; torch supplied by the base image). The
  pinned base runs Python 3.11, so `numpy` is held at `2.4.6` (2.5.x requires
  Python >=3.12); the other direct pins match the V4.10.1 notebook lock.
* **Image build/push (phase0)**: `docker buildx build --platform linux/amd64 -t nebius-cuda-pilot:phase0-local --load .`
  completed on the second attempt after the base layers were cached. The first
  attempt at low bandwidth (4.4 GB base at ~0.5 MB/s) was stopped at ~10%;
  the first full build then failed at the pip layer because the base is
  Python 3.11 while the lock had been compiled for 3.12 (`numpy==2.5.4`).
  PR #33 regenerated the lock for Python 3.11 and made the build-time
  `find_spec("google.colab")` check tolerate an absent `google` parent; its
  CI passed and the rebuilt image installed all 46 hashed packages and passed
  the import check. Human push of tag `phase0` was confirmed by a read-only
  registry list at digest `e64bd41d...` (artifact
  `artifact-e05hae50pmpwq4wkz0`).
* **Live t4 preflight failure and fix**: the pushed `phase0` image failed
  immediately at `--phase preflight` with `ModuleNotFoundError: No module
  named 'google'` on `importlib.util.find_spec("google.colab")` (a dotted
  lookup raises when the parent package is absent). PR #35
  (`f2cdaaf20fd13c90e3dd53665d9d3d14dade3d01`) added `module_available()` in
  `preflight.py` catching `ModuleNotFoundError`/`ValueError`, used it for
  both `jax` and `google.colab`, added a regression test for absent
  google/jax parents and a `__spec__ = None` module, and audited the entrypath
  for other dotted lookups (none). CI was green; local pytest is 11 passed.
  The rebuilt image from main `f2cdaaf` is
  `sha256:e4ca01cfc743fe68fe5033cb93e54284a3d297ff4669591045d2850e79774db8`
  (local tag `nebius-cuda-pilot:phase0-2-local`, target tag `phase0-2`) and
  its container preflight ran cleanly on amd64 emulation. The human push of
  `phase0-2` completed and cloud verified the registry artifact read-only
  (`artifact-e05jghnvnsvbpjcp7z`, digest `e4ca01cf...`, ACTIVE, created
  2026-12-15T04:28:15.903Z); the new eu-south1 pilot job command with that
  digest passed validation.
* **Live t4 prepare failure and fix (phase0-2 -> phase0-3)**: the phase0-2
  job passed preflight on a live RTX PRO 6000 Blackwell (torch 2.9.1+cu128,
  jax/google_colab absent, heartbeat reached Centurion, artifacts uploaded)
  and then failed at prepare: `importlib.metadata.PackageNotFoundError: No
  package metadata was found for tiktoken` from `prepare_tokenizer` metadata
  because the image intentionally omits unused `tiktoken`/`sentencepiece`.
  PR #38 (`7ad1f68a51e4d1d529861eaf16bf42dbf01ffe1d`) added
  `distribution_version()`/`pipeline_package_versions()` in the vendored
  reference so absent optional metadata is recorded as null, plus a regression
  test; CI green and local pytest 12 passed. The rebuilt image from main
  `7ad1f68` is
  `sha256:bcecf8825abec9d58915177520a1003fb1bd127edbf5e7047cb90f3dbb8d4366`
  (local tag `nebius-cuda-pilot:phase0-3-local`, target tag `phase0-3`); its
  container check prints `{"sentencepiece": null, "tiktoken": null,
  "tokenizers": "0.23.3"}` and preflight passes. Push of `phase0-3` is
  human-gated and pending; use `phase0-3`, never `phase0-2` or `phase0`.
* **GPU smoke / nvidia-smi**: **not run in t3** — no GPU Devlab/job was
  running while the image was built (build-time and local checks are CPU/host
  only). The t4 live proof job (pending user Tier B confirmation) runs
  `--phase preflight` to capture `nvidia-smi` and CUDA device facts and then
  `--phase all --max-updates 8 --max-seconds 900` under the
  `runs/<run_id>/<attempt_id>/` artifact prefix. Local host preflight shows
  `jax_installed=false`, `jax_imported=false`, `google_colab_installed=false`.
* **Local verification (run)**:
  * `python3 -m pytest tests/test_nebius_cuda_pilot.py -q` → **10 passed**.
  * `python3 tools/check_paths.py` → `ok: 57 baselined file(s), no new absolute paths`.
  * `python3 tools/check_secrets.py` → `ok: no credential-shaped content in 1177 file(s)`.
  * `python3 tools/check_licenses.py` → `ok` (existing license policy).
  * `ruff` could not execute in this sandbox (the uv-cached arm64 ruff binary
    was killed with exit 137 and `uvx` could not complete a tool install on
    the throttled network); PR #32/#33 CI ran the repo lint/test checks green
    before merge.
