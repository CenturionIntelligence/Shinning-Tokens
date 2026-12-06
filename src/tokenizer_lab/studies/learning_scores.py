"""Derived learning scores from frozen observations; never runs a tokenizer or model."""

from __future__ import annotations

import math
import statistics

from ..core.io import file_hash, read_json

# Freeze the reference panel: adding a training run must not silently change scores.
REFERENCE_PROFILES = (
    "gemma3_parent",
    "gemma4",
    "o200k",
    "bloom",
    "llama3",
    "qwen3",
    "deepseek_v3_base",
    "minimax_m3",
    "glm47_flash",
    "kimi_k3",
)
SCORE_FIELDS = ("learning_score_human", "learning_score_code", "learning_score_avg")


def _domain(rows, identifiers, expected_languages):
    by_profile = {identifier: {} for identifier in identifiers}
    for row in rows:
        if row["tokenizer"] not in by_profile:
            continue
        languages = by_profile[row["tokenizer"]]
        if row["language"] in languages:
            raise ValueError("Duplicate learning-score language row")
        if (
            not isinstance(row["tokens"], int)
            or row["tokens"] <= 0
            or not isinstance(row["utf8_bytes"], int)
            or row["utf8_bytes"] <= 0
            or row["errors"]
        ):
            raise ValueError("Invalid learning-score compression measurement")
        languages[row["language"]] = row
    language_sets = {tuple(sorted(values)) for values in by_profile.values()}
    if len(language_sets) != 1 or len(next(iter(language_sets))) != expected_languages:
        raise ValueError("Incomplete learning-score language coverage")
    references = {}
    for language in next(iter(language_sets)):
        observations = [by_profile[identifier][language] for identifier in identifiers]
        if len({(row["utf8_bytes"], row["documents"]) for row in observations}) != 1:
            raise ValueError("Learning-score source documents differ between tokenizers")
        eligible = [
            by_profile[identifier][language]
            for identifier in REFERENCE_PROFILES
            if by_profile[identifier][language]["exact"] == by_profile[identifier][language]["documents"]
        ]
        if not eligible:
            raise ValueError("No exact-roundtrip learning-score reference for " + language)
        best = max(eligible, key=lambda row: row["utf8_bytes"] / row["tokens"])
        references[language] = {"profile_id": best["tokenizer"], "bytes_per_token": best["utf8_bytes"] / best["tokens"]}
    inputs = {}
    for identifier, languages in by_profile.items():
        ratios = [
            (row["utf8_bytes"] / row["tokens"]) / references[language]["bytes_per_token"]
            for language, row in languages.items()
        ]
        total_bytes = sum(row["utf8_bytes"] for row in languages.values())
        total_tokens = sum(row["tokens"] for row in languages.values())
        inputs[identifier] = {
            "languages": len(languages),
            "documents": sum(row["documents"] for row in languages.values()),
            "utf8_bytes": total_bytes,
            "tokens": total_tokens,
            "bytes_per_token": total_bytes / total_tokens,
            "relative_compression_mean": statistics.mean(ratios),
            "compression_cv": statistics.pstdev(ratios) / statistics.mean(ratios),
            "nonexact_documents": sum(row["documents"] - row["exact"] for row in languages.values()),
        }
    return inputs, references


def add_learning_scores(runs, root):
    """Attach the agreed human/code scores and publish their reproducible protocol."""
    identifiers = {run["profile_id"] for run in runs}
    if not set(REFERENCE_PROFILES).issubset(identifiers):
        raise ValueError("Frozen learning-score reference panel is incomplete")
    hub_path = root / "site/data/hub.json.gz"
    code_path = root / "site/data/code-study/study.json.gz"
    hub, code = read_json(hub_path), read_json(code_path)
    human, human_reference = _domain(
        [row for row in hub["benchmarks"] if row["dataset"] == "fineweb-mixture-v0.1"], identifiers, 24
    )
    programming, code_reference = _domain(
        [row for row in code["rows"] if row["dataset"] == "code-realistic-v0.1" and row["split"] == "evaluation"],
        identifiers,
        32,
    )
    for run in runs:
        initial, final = run["initial_finewiki_macro_bpb"], run["final_finewiki_macro_bpb"]
        throughput, vocabulary = run["tokens_per_second"], run["native_ids"]
        if (
            not all(
                isinstance(value, (int, float)) and math.isfinite(value)
                for value in (initial, final, throughput, vocabulary)
            )
            or initial <= 0
            or final < 0
            or throughput <= 0
            or vocabulary <= 0
        ):
            raise ValueError("Invalid learning-score training measurement")
        learning = (initial - final) / initial
        inputs = {
            "relative_bpb_reduction": learning,
            "human": human[run["profile_id"]],
            "code": programming[run["profile_id"]],
        }
        for domain in ("human", "code"):
            values = inputs[domain]
            run["learning_score_" + domain] = (
                learning * throughput * values["bytes_per_token"] / (vocabulary * (1 + values["compression_cv"] ** 2))
            )
        run["learning_score_avg"] = (run["learning_score_human"] + run["learning_score_code"]) / 2
        run["learning_score_inputs"] = inputs
    return {
        "version": "human-code-v1",
        "higher_is_better": True,
        "domain_formula": "((initial_bpb-final_bpb)/initial_bpb) * tokens_per_second * bytes_per_token / (native_ids * (1 + compression_cv**2))",
        "average_formula": "(learning_score_human + learning_score_code) / 2",
        "compression": "Pooled original UTF-8 bytes / total tokens within each frozen domain corpus.",
        "variance": "Population standard deviation / mean of per-language compression ratios; each language has equal weight within its domain. Ratio = candidate bytes/token / reference bytes/token.",
        "learning_basis": "Both domains use relative FineWiki macro BPB reduction. No code-only learning improvement was measured.",
        "reference_policy": "Best compression per language among exact-roundtrip rows in the frozen ten-profile panel; filters and future runs do not change the reference.",
        "reference_profiles": list(REFERENCE_PROFILES),
        "domains": {
            "human": {
                "dataset": "fineweb-mixture-v0.1",
                "languages": 24,
                "weight": 0.5,
                "language_references": human_reference,
            },
            "code": {
                "dataset": "code-realistic-v0.1",
                "split": "evaluation",
                "languages": 32,
                "weight": 0.5,
                "language_references": code_reference,
            },
        },
        "limitations": [
            "Composite heuristic, not a validated model-quality or 10B scaling metric. Vocabulary size adds a penalty beyond its effect on throughput.",
            "Training throughput is from a mixed corpus; domain text throughput is estimated using separate compression benchmarks.",
            "Low compression variance alone does not imply strong compression. Average domain compression also contributes to each score.",
            "Compression includes all source documents, including any nonexact round trips; nonexact counts are recorded separately and do not receive an additional score penalty.",
            "Gemma 3 compression uses a related profile with unverified training-tokenizer parity. Each run retains its original or NFC scoring basis.",
        ],
        "sources": {
            hub_path.relative_to(root).as_posix(): file_hash(hub_path),
            code_path.relative_to(root).as_posix(): file_hash(code_path),
        },
    }
