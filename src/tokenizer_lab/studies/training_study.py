"""Publish saved model-training evidence without starting model or tokenizer runs."""

from __future__ import annotations

import ast
import csv
import io
import json
import runpy
import shutil
from pathlib import Path

from ..core.io import ROOT, file_hash, read_json, write_json
from .learning_scores import SCORE_FIELDS, add_learning_scores

PROFILES = {
    "V4": "gemma3_parent",
    "V4.1.1": "gemma4",
    "V4.2.2": "o200k",
    "V4.3.1": "bloom",
    "V4.4.1": "llama3",
    "V4.5.1": "qwen3",
    "V4.6.1": "deepseek_v3_base",
    "V4.7.1": "minimax_m3",
    "V4.8.1": "glm47_flash",
    "V4.9.1": "kimi_k3",
    "V4.10.1": "qwen25",
}
REPO = "https://github.com/godkdf/Shinning-Tokens/blob/main/"


def notebook_config(path):
    notebook = read_json(path)
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or "PROGRAM_SOURCE =" not in "".join(cell["source"]):
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "CONFIG"
            ):
                return ast.literal_eval(node.value)
    raise ValueError("Training notebook CONFIG is missing: " + path.name)


def build(root: Path = ROOT):
    source = root / "experiments/gemma-270m-colab/training-results"
    if not (source / "comparison.json").exists():
        return {"status": "unavailable", "reason": "Saved training results are absent; no training was started."}
    # Reuse the first-party parser so a hand-edited aggregate cannot replace evidence.
    builder = source / "build_comparison.py"
    outputs = runpy.run_path(str(builder))["build"]()
    for name, expected in outputs.items():
        if (source / name).read_text() != expected:
            raise ValueError("Training comparison is stale or changed: " + name)
    rows = read_json(source / "comparison.json")
    registry = {row["id"]: row for row in read_json(root / "configs/registry.json")["tokenizers"]}
    published = []
    for row in rows:
        if row["status"] != "completed":
            continue
        identifier = PROFILES[row["version"]]
        spec = registry[identifier]
        notebook = (source / row["notebook"]).resolve()
        config = notebook_config(notebook)
        related = row["version"] == "V4"
        alias_sha256 = None
        if not related:
            expected_reference = spec.get("repo") or spec.get("encoding")
            if config["tokenizer_reference"] != expected_reference:
                alias = next(
                    (
                        entry
                        for entry in spec.get("aliases", [])
                        if entry["repo"] == config["tokenizer_reference"]
                        and entry["revision"] == config["tokenizer_revision"]
                    ),
                    None,
                )
                if not alias or alias.get("file_sha256") != spec.get("sha256"):
                    raise ValueError("Training result belongs to a different tokenizer: " + identifier)
                # An alias name is insufficient: require its exact pinned revision and
                # the matching artifact hash in the supplied encoding evidence.
                text = (source / row["evidence_path"]).read_text()
                marker = "Encoding preparation: "
                if row["evidence_kind"] != "cell_output" or marker not in text:
                    raise ValueError("Training alias lacks tokenizer artifact evidence: " + identifier)
                encoding, _ = json.JSONDecoder().raw_decode(text.split(marker, 1)[1].lstrip())
                alias_sha256 = encoding["encoding_manifest"]["tokenizer_sha256"]
                if alias_sha256 != spec["sha256"]:
                    raise ValueError("Training alias tokenizer artifact differs: " + identifier)
            elif spec.get("revision") and config["tokenizer_revision"] != spec["revision"]:
                raise ValueError("Training tokenizer revision differs: " + identifier)
        if row["model_parameters"] != 100326016 + row["model_rows"] * 640:
            raise ValueError("Training vocabulary/model size differs: " + identifier)
        published.append(
            {
                **row,
                "profile_id": identifier,
                "profile_match": "related_unverified" if related else "recorded_tokenizer",
                "profile_match_note": (
                    "Related Gemma 3 run using google/gemma-3-270m. The lab profile is a reconstructed "
                    "google/gemma-3-1b-pt parent; exact artifact parity with this run is unverified."
                    if related
                    else "Mapped to this registry entry's recorded tokenizer, not to every model or family alias."
                ),
                "training_tokenizer_reference": config["tokenizer_reference"],
                "training_tokenizer_revision_requested": config["tokenizer_revision"],
                "training_budget_seconds": config["training_seconds"],
                "evidence_url": REPO + (source / row["evidence_path"]).relative_to(root).as_posix(),
                "notebook_url": REPO + notebook.relative_to(root).as_posix(),
                "evidence_precision": "displayed rounded values"
                if row["evidence_kind"] == "cell_output"
                else "machine-readable report values",
            }
        )
        if alias_sha256:
            published[-1].update(
                training_tokenizer_sha256=alias_sha256,
                profile_match_note="Recorded "
                + config["tokenizer_reference"]
                + " tokenizer.json matches the lab's "
                + expected_reference
                + " artifact by SHA256. Plain-text tokenizer identity only; upstream model quality and chat wrappers are not equated.",
            )
    if len({row["profile_id"] for row in published}) != len(published):
        raise ValueError("Duplicate profile training result")
    learning_scores = add_learning_scores(published, root)
    manifest = read_json(source / "evidence-manifest.json")
    payload = {
        "schema_version": "1.0",
        "study_id": "gemma-v4-tokenizer-training",
        "updated": "2026-11-27",
        "hardware": "1 × TPU v5e-1",
        "training_budget_seconds": 1200,
        "backbone": "Gemma3_270M",
        "backbone_parameters": 100326016,
        "hidden_size": 640,
        "corpus_target_mib": 256,
        "evaluation_context_tokens": 1024,
        "evaluation_languages": 16,
        "runs": published,
        "learning_scores": learning_scores,
        "limitations": [
            "One completed run per tokenizer; no independent replay or uncertainty interval.",
            "Vocabulary size changes total model parameters. Discovery timing, batches, compilation and cache reuse also differ.",
            "FineWiki BPB at 1,024-token context is the primary score; lower is better. This is a 20-minute pilot, not the proposed 30-minute competition.",
            "Qwen3 and MiniMax-M3 score official NFC-normalized text. Keep them separate from original-byte BPB and byte-throughput rankings.",
            "Processed tokens and attributed bytes include repeated corpus exposure; token units differ across tokenizers.",
            "Sampled active memory can miss transient peaks. Compiler memory and compute/HBM percentages are estimates.",
            "Measured MXU utilization, memory-bandwidth utilization and host CPU idle were unavailable. Device idle and operation timings are post-save diagnostics.",
            "Gemma 3 is a related run; parity with the lab's reconstructed parent artifact is not verified.",
            "Unrelated family profiles do not inherit a training result. Recorded artifact aliases require matching pinned revision and tokenizer hash. Results describe the tokenizer and Gemma backbone, not upstream pretrained model quality.",
        ],
        "provenance": {
            "comparison_sha256": file_hash(source / "comparison.json"),
            "parser_sha256": file_hash(builder),
            "evidence_manifest_sha256": file_hash(source / "evidence-manifest.json"),
            "evidence_files": manifest["files"],
        },
    }
    destination = root / "site/data/model-training"
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "results.json", payload)
    # Preserve the evidence-derived columns and append the derived metrics only to
    # the website download; the original evidence comparison remains unchanged.
    with (source / "comparison.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, csv_rows = reader.fieldnames, list(reader)
    scores = {run["version"]: run for run in published}
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=[*fields, *SCORE_FIELDS], lineterminator="\n")
    writer.writeheader()
    for row in csv_rows:
        writer.writerow({**row, **{key: scores.get(row["version"], {}).get(key, "") for key in SCORE_FIELDS}})
    (destination / "comparison.csv").write_text(buffer.getvalue())
    shutil.copyfile(root / "docs/MODEL_TRAINING.md", destination / "guide.md")
    return {
        "status": "completed",
        "runs": len(published),
        "related_profiles": sum(r["profile_match"] == "related_unverified" for r in published),
        "path": str(destination),
    }
