"""Language balance must use aligned sources and a stable reference panel."""

import copy

import pytest

from tokenizer_lab.studies.learning_scores import REFERENCE_PROFILES, _domain


@pytest.fixture
def observations():
    rows = [
        {
            "tokenizer": identifier,
            "language": language,
            "documents": 10,
            "utf8_bytes": 100,
            "tokens": 25,
            "exact": 10,
            "errors": 0,
        }
        for identifier in REFERENCE_PROFILES
        for language in ("a", "b")
    ]
    next(row for row in rows if row["tokenizer"] == "deepseek_v3_base" and row["language"] == "a")["tokens"] = 50
    return rows


def test_population_cv_pooled_compression_and_future_reference_stability(observations):
    inputs, references = _domain(observations, set(REFERENCE_PROFILES), 2)
    deep = inputs["deepseek_v3_base"]
    assert deep["bytes_per_token"] == pytest.approx(200 / 75)
    assert deep["relative_compression_mean"] == pytest.approx(0.75)
    assert deep["compression_cv"] == pytest.approx(1 / 3)
    # A stronger future profile gets a score, without redefining historical scores.
    extra = [{**row, "tokenizer": "future", "tokens": 1} for row in observations if row["tokenizer"] == "llama3"]
    expanded, future_reference = _domain(observations + extra, {*REFERENCE_PROFILES, "future"}, 2)
    assert future_reference == references
    assert {key: value for key, value in expanded.items() if key != "future"} == inputs
    assert expanded["future"]["compression_cv"] == 0


def test_reference_excludes_nonexact_rows_but_keeps_candidate_fidelity_count(observations):
    row = next(row for row in observations if row["tokenizer"] == "llama3" and row["language"] == "a")
    row.update(tokens=1, exact=9)
    inputs, references = _domain(observations, set(REFERENCE_PROFILES), 2)
    assert references["a"]["bytes_per_token"] == 4
    assert inputs["llama3"]["nonexact_documents"] == 1


@pytest.mark.parametrize("mutation", ["duplicate", "missing", "bytes", "documents", "errors", "tokens"])
def test_domain_rejects_unaligned_or_invalid_measurements(observations, mutation):
    rows = copy.deepcopy(observations)
    if mutation == "duplicate":
        rows.append(dict(rows[0]))
    elif mutation == "missing":
        rows.pop()
    else:
        key = {"bytes": "utf8_bytes", "documents": "documents", "errors": "errors", "tokens": "tokens"}[mutation]
        rows[0][key] = {"bytes": 99, "documents": 9, "errors": 1, "tokens": 0}[mutation]
    with pytest.raises(ValueError):
        _domain(rows, set(REFERENCE_PROFILES), 2)
