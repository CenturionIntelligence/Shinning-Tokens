"""Bounded command line entrypoint for the CUDA deepseek_v41 pilot container."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import config as pilot_config
from . import data_prep, preflight as preflight_module
from .artifacts import ArtifactError, ArtifactStore, artifact_prefix_from_env
from .telemetry import RunCancelled, TelemetryClient, TelemetryError

MAX_PROTOCOL_SECONDS = 1200.0


def _log(*parts):
    print(*parts, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nebius-cuda-pilot",
        description="CUDA port of the V4.10.1 deepseek_v41 Gemma-270M tokenizer pilot.",
    )
    parser.add_argument("--phase", choices=["preflight", "prepare", "train", "all"], default="all",
                        help="preflight: check CUDA/JAX/deps; prepare: build corpus+caches; train: one timed attempt; all: prepare then train (default).")
    parser.add_argument("--work-dir", default=os.environ.get("PILOT_WORK_DIR", "/work/run"),
                        help="Work root for prepared corpus and V3-shared caches.")
    parser.add_argument("--output-dir", default=os.environ.get("PILOT_OUTPUT_DIR", ""),
                        help="Small output directory (default: <work-dir>/output).")
    parser.add_argument("--artifact-prefix", default=artifact_prefix_from_env(),
                        help="Artifact prefix for large outputs: local path, file://, or s3://bucket/prefix. Env: CENTURION_ARTIFACT_PREFIX.")
    parser.add_argument("--tokenizer-asset-dir", default=os.environ.get("PILOT_TOKENIZER_ASSET_DIR", ""),
                        help="Directory holding .cache/assets/deepseek_v41/tokenizer.json (default: <work-dir>/embedded-tokenizer).")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Optional bounded training budget for smoke checks (<=1200). Omit for the faithful 1,200 s window.")
    parser.add_argument("--max-updates", type=int, default=None,
                        help="Optional bounded optimizer-update count for smoke checks. Omit for the faithful protocol.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Allow CPU only for bounded smoke checks (max-updates or max-seconds below 1200).")
    parser.add_argument("--heartbeat-seconds", type=float, default=float(os.environ.get("CENTURION_HEARTBEAT_SECONDS", "20")))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work = Path(args.work_dir)
    output = Path(args.output_dir) if args.output_dir else work / "output"
    tokenizer_asset_dir = Path(args.tokenizer_asset_dir) if args.tokenizer_asset_dir else work / "embedded-tokenizer"
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    if args.max_seconds is not None and not (0 < args.max_seconds <= MAX_PROTOCOL_SECONDS):
        _log("--max-seconds must be in (0, 1200]")
        return 2
    if args.max_updates is not None and args.max_updates < 1:
        _log("--max-updates must be >= 1")
        return 2
    bounded = args.max_updates is not None or (
        args.max_seconds is not None and args.max_seconds < MAX_PROTOCOL_SECONDS
    )
    if args.allow_cpu and not bounded:
        _log("--allow-cpu is only allowed for bounded smoke checks (--max-updates or --max-seconds below 1200).")
        return 2

    telemetry = TelemetryClient(heartbeat_seconds=args.heartbeat_seconds, log=_log)
    artifact = None
    if args.artifact_prefix:
        try:
            artifact = ArtifactStore(args.artifact_prefix, log=_log)
        except ArtifactError as error:
            _log("artifact prefix error: %s" % error)
            return 2
    prepare_or_train = args.phase in ("prepare", "train", "all")

    def save_small(name: str, value) -> None:
        (output / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        if artifact is not None:
            try:
                artifact.write_json(name, value)
            except Exception as error:  # pragma: no cover - diagnostics only
                _log("[artifact] %s write failed: %s" % (name, error))

    try:
        info = preflight_module.preflight(args.device)
        preflight_module.require_no_jax(info)
        save_small("preflight.json", info)
        if args.phase == "preflight":
            _log(json.dumps(info, indent=2))
            return 0
        if args.device == "cuda" and not info["cuda_available"]:
            raise RuntimeError("CUDA requested but no CUDA device is visible in the container.")
        if args.phase in ("train", "all") and not info["cuda_available"]:
            if not bounded or not args.allow_cpu:
                raise RuntimeError("The protocol training phase requires a CUDA GPU; use --device cpu --allow-cpu only for bounded smoke checks.")
        if args.phase in ("prepare", "all") and not (
            os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        ):
            raise RuntimeError("HF_TOKEN is required in the environment for corpus access (token is never logged).")
        telemetry.start_heartbeat("container running: phase=%s" % args.phase)
        telemetry.event("phase: %s started" % args.phase)
        if artifact is not None:
            artifact.write_json("environment.json", info)

        config = pilot_config.build_config(tokenizer_asset_dir, work=work, output=output)
        pilot_config.validate_protocol_config(config)
        if args.phase == "prepare":
            data_prep.prepare(config, work, output)
            data_prep.write_json(output / "config.json", config)
            data_prep.write_json(output / "requested_config.json", config)
            _log("prepare complete: work=%s output=%s" % (work, output))
            telemetry.event("phase: prepare complete")
            return 0
        if args.phase == "all":
            data_prep.prepare(config, work, output)
            data_prep.write_json(output / "config.json", config)
            data_prep.write_json(output / "requested_config.json", config)
            _log("prepare complete: work=%s output=%s" % (work, output))
            telemetry.event("phase: prepare complete")
        # train
        if not (work / "prepared" / "resolved_config.json").exists():
            raise RuntimeError("No prepared corpus at %s/prepared; run --phase prepare first." % work)
        if artifact is None and not args.artifact_prefix:
            raise RuntimeError("An artifact prefix is required for training: set CENTURION_ARTIFACT_PREFIX or --artifact-prefix.")
        from . import train as train_module

        result = train_module.train_pilot(
            work, output, artifact_prefix=args.artifact_prefix,
            max_seconds=args.max_seconds, max_updates=args.max_updates,
            allow_cpu=args.allow_cpu, device_requested=args.device,
            telemetry=telemetry, log=_log,
        )
        _log("pilot finished: engineering_status=%s updates=%s" % (
            result["engineering_status"], result["updates"]))
        return 0
    except RunCancelled as error:
        _log("run cancelled by portal (409): %s" % error)
        try:
            status = {"version": pilot_config.PROTOCOL_CONFIG["version"], "stage": "cancelled",
                      "reason": "portal returned 409 (cancelled or terminal)"}
            (output / "attempt_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            if artifact is not None:
                artifact.write_json("attempt_status.json", status)
        except OSError:
            pass
        return 130
    except Exception as error:
        import traceback

        trace = traceback.format_exc()
        _log("pilot failed: %s: %s" % (type(error).__name__, error))
        try:
            failure = {"phase": args.phase, "error": "%s: %s" % (type(error).__name__, error),
                       "automatic_retry": False, "traceback": trace}
            (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
            if artifact is not None:
                artifact.write_json("failure.json", failure)
        except OSError:
            pass
        try:
            if telemetry.enabled:
                telemetry.fail("%s: %s" % (type(error).__name__, error), {"phase": args.phase})
        except (TelemetryError, RunCancelled) as telemetry_error:
            _log("[telemetry] fail report failed: %s" % telemetry_error)
        return 1
    finally:
        telemetry.stop_heartbeat()
