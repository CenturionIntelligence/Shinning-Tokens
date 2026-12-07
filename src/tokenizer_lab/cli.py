"""Public command line. Commands print structured evidence, not estimated scores."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .core.io import ROOT, cohort_manifest, current_cohort_version, file_hash, read_cohort_hub, read_json, write_json


def emit(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tokenizer-lab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    prep = sub.add_parser("prepare")
    prep.add_argument("--diagnostics-only", action="store_true")
    prep.add_argument("--bytes-per-language", type=int, default=1_000_000)
    run = sub.add_parser("run")
    run.add_argument("--config", default="configs/launch.json")
    run.add_argument("--skip-maps", action="store_true")
    run.add_argument("--skip-runtime", action="store_true")
    site = sub.add_parser("build-site")
    site.add_argument("--results", help="Aggregate hub JSON; defaults to the latest completed release")
    serve = sub.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    launch = sub.add_parser("launch")
    launch.add_argument("--port", type=int, default=8765)
    launch.add_argument("--no-browser", action="store_true")
    selected = sub.add_parser("run-selected")
    for key in ["tokenizers", "languages", "datasets"]:
        selected.add_argument("--" + key, nargs="*", default=[])
    selected.add_argument("--custom-tokenizers", nargs="*", default=[])
    selected.add_argument("--selection")
    selected.add_argument("--output")
    selected.add_argument("--vocabulary", action="store_true")
    selected.add_argument("--runtime", action="store_true")
    expanded = sub.add_parser("prepare-expanded")
    expanded.add_argument("--flores", action="store_true")
    expanded.add_argument("--madlad", action="store_true")
    cv = sub.add_parser("convert")
    cv.add_argument("--source", required=True)
    cv.add_argument("--target", required=True)
    input_group = cv.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text")
    input_group.add_argument("--ids", help="JSON array of source IDs")
    vocab = sub.add_parser("vocab")
    vocab.add_argument("tokenizer")
    vocab.add_argument("--output")
    compare = sub.add_parser("compare")
    compare.add_argument("source")
    compare.add_argument("target")
    sub.add_parser("verify")
    expansion = sub.add_parser("build-expansion")
    expansion.add_argument("--parent", required=True)
    expansion.add_argument("--output", default=str(ROOT / "artifacts/gemma_v31/tokenizer.json"))
    install = sub.add_parser("install-experiment")
    install.add_argument("--bundle", required=True)
    rt = sub.add_parser("_runtime")
    rt.add_argument("tokenizer")
    rt.add_argument("input")
    rt.add_argument("repeats", type=int)
    avg = sub.add_parser("transfer-average")
    avg.add_argument("--embeddings", required=True)
    avg.add_argument("--sequences", required=True)
    avg.add_argument("--output", required=True)
    mapping = sub.add_parser("transfer-fit")
    mapping.add_argument("--source", required=True)
    mapping.add_argument("--target", required=True)
    mapping.add_argument("--output", required=True)
    mapping.add_argument("--regularization", type=float, default=0.01)
    apply = sub.add_parser("transfer-apply")
    apply.add_argument("--source", required=True)
    apply.add_argument("--mapping", required=True)
    apply.add_argument("--output", required=True)
    runs = sub.add_parser("runs", help="Track Shinning-Tokens training runs in the Centurion portal")
    runs_sub = runs.add_subparsers(dest="runs_command", required=True)
    runs_submit = runs_sub.add_parser("submit", help="Create or update a run as running")
    runs_submit.add_argument("--tokenizer", required=True, help="Registry id, e.g. jais")
    runs_submit.add_argument("--notebook", required=True, help="Notebook path or Colab identifier")
    runs_submit.add_argument("--name", help="Run name; defaults to gemma-270m-<tokenizer>-pilot")
    runs_submit.add_argument("--source-id", help="Natural key; generated when omitted")
    runs_submit.add_argument("--project", default="Shinning-Tokens")
    runs_submit.add_argument("--model-family", default="gemma3-270m")
    runs_submit.add_argument("--git-revision", default="")
    runs_submit.add_argument("--owner", default="")
    runs_submit.add_argument("--config", help="JSON object or @file with run config")
    runs_submit.add_argument("--started-at", help="RFC 3339 start time; defaults to now")
    runs_submit.add_argument("--dry-run", action="store_true")
    runs_metric = runs_sub.add_parser("metric", help="Send one metric point")
    runs_metric.add_argument("--source-id", required=True)
    runs_metric.add_argument("--name", required=True)
    runs_metric.add_argument("--step", type=int, required=True)
    runs_metric.add_argument("--value", type=float, required=True)
    runs_metric.add_argument("--ts")
    runs_metric.add_argument("--dry-run", action="store_true")
    runs_finish = runs_sub.add_parser("finish", help="Mark a run completed, failed or killed")
    runs_finish.add_argument("--source-id", required=True)
    runs_finish.add_argument("--tokenizer", required=True)
    runs_finish.add_argument("--notebook", required=True)
    runs_finish.add_argument("--name", help="Run name; must match submit")
    runs_finish.add_argument("--status", choices=["completed", "failed", "killed"], default="completed")
    runs_finish.add_argument("--gpu-hours", type=float)
    runs_finish.add_argument("--ended-at")
    runs_finish.add_argument("--dry-run", action="store_true")
    runs_status = runs_sub.add_parser("status", help="Read run state back from the portal")
    runs_status.add_argument("--source-id")
    runs_status.add_argument("--run-id")
    runs_status.add_argument("--q", default="")
    runs_status.add_argument("--status", default="")
    runs_status.add_argument("--limit", type=int, default=20)
    runs_sub.add_parser("flush", help="Replay writes queued while offline")
    runs_runner = runs_sub.add_parser(
        "runner", help="Report through the run-scoped runner API (tr_ token from a managed launch)"
    )
    runner_sub = runs_runner.add_subparsers(dest="runner_command", required=True)
    runner_heartbeat = runner_sub.add_parser("heartbeat", help="Post a heartbeat; move a queued run to running")
    runner_heartbeat.add_argument("--status", choices=["queued", "running"])
    runner_heartbeat.add_argument("--message")
    runner_heartbeat.add_argument("--runtime-id", help="Colab runtime name, e.g. runtimes/<id>")
    runner_heartbeat.add_argument("--session-id", help="Colab session name")
    runner_heartbeat.add_argument("--execution-id", help="Colab execution id")
    runner_heartbeat.add_argument("--dry-run", action="store_true")
    runner_metric = runner_sub.add_parser("metric", help="Report one metric point")
    runner_metric.add_argument("--name", required=True)
    runner_metric.add_argument("--step", type=int, required=True)
    runner_metric.add_argument("--value", type=float, required=True)
    runner_metric.add_argument("--ts", help="RFC 3339 timestamp; defaults to now")
    runner_metric.add_argument("--dry-run", action="store_true")
    runner_event = runner_sub.add_parser("event", help="Append a lifecycle event")
    runner_event.add_argument("--kind", required=True)
    runner_event.add_argument("--message", default="")
    runner_event.add_argument("--dry-run", action="store_true")
    runner_complete = runner_sub.add_parser("complete", help="Finish the run as completed")
    runner_complete.add_argument("--result", help="Closing summary: a JSON object or @file")
    runner_complete.add_argument("--dry-run", action="store_true")
    runner_fail = runner_sub.add_parser("fail", help="Finish the run as failed")
    runner_fail.add_argument("--error", required=True)
    runner_fail.add_argument("--result", help="Closing summary: a JSON object or @file")
    runner_fail.add_argument("--dry-run", action="store_true")
    runner_sub.add_parser("flush", help="Replay runner reports queued while offline")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        import importlib.metadata

        from .core.adapters import asset_path
        from .corpora.downloads import catalog

        assets = []
        for spec in catalog()["tokenizers"]:
            path = asset_path(spec)
            assets.append(
                {
                    "id": spec["id"],
                    "status": "cached" if spec["cached"] else "missing or corrupt",
                    "sha256": file_hash(path) if spec["cached"] else None,
                }
            )
        emit(
            {
                "root": str(ROOT),
                "python": sys.version.split()[0],
                "packages": {p: importlib.metadata.version(p) for p in ["tokenizers", "tiktoken", "numpy", "pyarrow"]},
                "assets": assets,
            }
        )
    elif args.command == "prepare":
        from .corpora import build_diagnostics, build_fineweb

        emit(build_diagnostics())
        if not args.diagnostics_only:
            if args.bytes_per_language < 1:
                parser.error("Byte target must be positive")
            emit(build_fineweb(bytes_per_language=args.bytes_per_language))
    elif args.command == "run":
        from .pipeline import run

        hub = run(args.config, skip_maps=args.skip_maps, skip_runtime=args.skip_runtime)
        emit(hub["checks"])
        if hub["checks"]["failures"]:
            sys.exit(1)
    elif args.command == "build-site":
        if args.results:
            source = Path(args.results).expanduser()
            if not source.exists():
                parser.error("Run measurements before building the site")
            hub = read_json(source)
        else:
            try:
                version = current_cohort_version(ROOT)
            except FileNotFoundError:
                parser.error("Run measurements before building the site")
            entry = next((c for c in cohort_manifest(ROOT)["cohorts"] if c["version"] == version), None)
            source = ROOT / entry["compressed"] if entry else ROOT / f"results/{version}/hub.json"
            hub = read_cohort_hub(ROOT, version)
        if hub.get("verification", {}).get("status") == "pending":
            parser.error("Complete the result audit before building the site")
        write_json(ROOT / "site/data/hub.json.gz", hub, compact=True)
        (ROOT / "site/data/hub.json").unlink(missing_ok=True)
        import csv
        import gzip
        import io

        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(hub["benchmarks"][0]))
        writer.writeheader()
        writer.writerows(hub["benchmarks"])
        (ROOT / "site/data/benchmarks.csv.gz").write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))
        shutil.copyfile(ROOT / "research/methods.json", ROOT / "site/data/methods.json")
        from .studies.code_study import build as build_code_study

        code_study = build_code_study()
        from .studies.training_study import build as build_training_study

        training_study = build_training_study()
        emit(
            {
                "site": str(ROOT / "site"),
                "source": str(source),
                "checks": hub["checks"],
                "code_study": code_study,
                "model_training": training_study,
            }
        )
    elif args.command == "serve":
        from .server import serve

        serve(args.port)
    elif args.command == "launch":
        from .server import serve

        serve(args.port, launch=not args.no_browser)
    elif args.command == "run-selected":
        from .core.engine import run_selection

        value = {key: getattr(args, key) for key in ["tokenizers", "languages", "datasets", "custom_tokenizers"]}
        if args.selection:
            if any(value.values()):
                parser.error("Use a selection file or explicit selection lists, not both")
            value = read_json(Path(args.selection).expanduser())
        result = run_selection(value, output=args.output, vocabulary=args.vocabulary, runtime=args.runtime)
        emit(result["checks"])
    elif args.command == "prepare-expanded":
        from .corpora.catalog import import_existing, prepare_flores, prepare_madlad

        emit(import_existing())
        if args.flores:
            emit(prepare_flores())
        if args.madlad:
            result = prepare_madlad()
            emit({k: v for k, v in result.items() if k != "configs"})
    elif args.command in ("convert", "vocab", "compare"):
        from .core.adapters import load_adapter

        if args.command == "convert":
            from .core.conversion import convert

            emit(
                convert(
                    load_adapter(args.source),
                    load_adapter(args.target),
                    text=args.text,
                    ids=json.loads(args.ids) if args.ids is not None else None,
                )
            )
        elif args.command == "vocab":
            from .vocabulary import inspect_vocabulary

            profile, _ = inspect_vocabulary(
                load_adapter(args.tokenizer), output=Path(args.output) if args.output else None
            )
            emit(profile)
        else:
            from .vocabulary import compare_vocabularies, inspect_vocabulary

            _, a = inspect_vocabulary(load_adapter(args.source))
            _, b = inspect_vocabulary(load_adapter(args.target))
            emit(compare_vocabularies(a, b))
    elif args.command == "verify":
        from .publish.verify import verify

        emit(verify())
    elif args.command == "build-expansion":
        from .expansion import build

        emit(build(args.parent, args.output))
    elif args.command == "install-experiment":
        from .publish.release import install_inputs

        emit(install_inputs(args.bundle))
    elif args.command == "_runtime":
        from .core.runtime import measure_runtime

        emit(measure_runtime(args.tokenizer, read_json(args.input), repeats=args.repeats))
    elif args.command.startswith("transfer-"):
        import numpy as np

        from .transfer import apply_mapping, ridge_mapping, subtoken_average

        if args.command == "transfer-average":
            np.save(
                args.output, subtoken_average(np.load(args.embeddings, allow_pickle=False), read_json(args.sequences))
            )
        elif args.command == "transfer-fit":
            np.savez(
                args.output,
                **ridge_mapping(
                    np.load(args.source, allow_pickle=False),
                    np.load(args.target, allow_pickle=False),
                    regularization=args.regularization,
                ),
            )
        else:
            with np.load(args.mapping, allow_pickle=False) as mapping:
                np.save(args.output, apply_mapping(np.load(args.source, allow_pickle=False), mapping))
        emit(
            {
                "output": args.output,
                "scope": "Embedding initialization only; input/output heads and subsequent training must be evaluated separately.",
            }
        )
    elif args.command == "runs" and args.runs_command == "runner":
        from .portal import PortalError, RunnerClient

        def result_argument(value):
            if not value:
                return None
            if value.startswith("@"):
                return read_json(Path(value[1:]).expanduser())
            return json.loads(value)

        try:
            client = RunnerClient()
            if args.runner_command == "heartbeat":
                emit(
                    client.heartbeat(
                        status=args.status,
                        message=args.message,
                        colab_runtime_id=args.runtime_id,
                        colab_session_id=args.session_id,
                        colab_execution_id=args.execution_id,
                        dry_run=args.dry_run,
                    )
                )
            elif args.runner_command == "metric":
                emit(client.metric(args.name, args.step, args.value, ts=args.ts, dry_run=args.dry_run))
            elif args.runner_command == "event":
                emit(client.event(args.kind, args.message, dry_run=args.dry_run))
            elif args.runner_command == "complete":
                emit(client.complete(result_argument(args.result), dry_run=args.dry_run))
            elif args.runner_command == "fail":
                emit(client.fail(args.error, result_argument(args.result), dry_run=args.dry_run))
            else:
                emit(client.flush())
        except (PortalError, ValueError, json.JSONDecodeError, OSError) as exc:
            emit({"error": str(exc)})
            sys.exit(2)
    elif args.command == "runs":
        from .portal import PortalClient, PortalError, RunTracker, utc_now

        try:
            client = PortalClient()
            if args.runs_command == "submit":
                config = {}
                if args.config:
                    if args.config.startswith("@"):
                        config = read_json(Path(args.config[1:]).expanduser())
                    else:
                        config = json.loads(args.config)
                tracker = RunTracker(
                    client,
                    registry_id=args.tokenizer,
                    notebook=args.notebook,
                    name=args.name,
                    source_id=args.source_id,
                    project=args.project,
                    model_family=args.model_family,
                    git_revision=args.git_revision,
                    owner=args.owner,
                    config=config,
                    started_at=args.started_at,
                )
                if args.dry_run:
                    body = client.ingest_runs([tracker.payload("running")], dry_run=True)
                else:
                    body = tracker.start()
                body["source_id"] = tracker.source_id
                body["run_id"] = tracker.run_id
                if tracker.run_id:
                    body["run_url"] = f"{client.config.base_url}/runs/{tracker.run_id}"
                emit(body)
            elif args.runs_command == "metric":
                point = {
                    "run_source_system": "shinning-tokens",
                    "run_source_id": args.source_id,
                    "metric_name": args.name,
                    "step": args.step,
                    "ts": args.ts or utc_now(),
                    "value": args.value,
                }
                emit(client.ingest_metrics([point], dry_run=args.dry_run))
            elif args.runs_command == "finish":
                tracker = RunTracker(
                    client,
                    registry_id=args.tokenizer,
                    notebook=args.notebook,
                    name=args.name,
                    source_id=args.source_id,
                )
                if args.dry_run:
                    payload = tracker.finish_payload(
                        args.status, gpu_hours=args.gpu_hours, ended_at=args.ended_at or utc_now()
                    )
                    body = client.ingest_runs([payload], dry_run=True)
                else:
                    body = tracker.finish(args.status, gpu_hours=args.gpu_hours, ended_at=args.ended_at)
                body["source_id"] = tracker.source_id
                emit(body)
            elif args.runs_command == "status":
                if args.run_id:
                    emit(client.get_run(args.run_id))
                elif args.source_id:
                    run = client.find_run(args.source_id)
                    emit(run if run else {"source_id": args.source_id, "found": False})
                else:
                    emit(client.list_runs(q=args.q, status=args.status, limit=args.limit))
            else:
                emit(client.flush())
        except (PortalError, ValueError, json.JSONDecodeError) as exc:
            emit({"error": str(exc)})
            sys.exit(2)


if __name__ == "__main__":
    main()
