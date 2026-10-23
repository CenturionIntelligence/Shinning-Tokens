"""Saved training results must retain identity, scoring and evidence boundaries."""
import json
import shutil
import subprocess

import pytest

from tokenizer_lab import offline, publication, training_study
from tokenizer_lab.io import ROOT, file_hash, read_json, write_json


@pytest.fixture
def training_root(tmp_path):
    source = ROOT / "experiments/gemma-270m-colab/training-results"
    destination = tmp_path / "experiments/gemma-270m-colab/training-results"
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", ".~lock*"))
    for row in read_json(source / "comparison.json"):
        notebook = source / row["notebook"]
        shutil.copyfile(notebook, destination.parent / notebook.name)
    for name in ("configs/registry.json", "docs/MODEL_TRAINING.md"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def test_training_export_matches_evidence_and_preserves_scoring_identity(training_root):
    result = training_study.build(training_root)
    assert result["runs"] == 7 and result["related_profiles"] == 1
    payload = read_json(training_root / "site/data/model-training/results.json")
    rows = {row["profile_id"]: row for row in payload["runs"]}
    assert set(rows) == {"gemma3_parent", "gemma4", "o200k", "bloom", "llama3", "qwen3", "deepseek_v3_base"}
    assert rows["llama3"]["scored_tokens"] == 80307432
    assert rows["deepseek_v3_base"]["final_finewiki_macro_bpb"] == 1.786081
    assert rows["o200k"]["scored_tokens"] == 66591013
    assert rows["qwen3"]["scoring_basis"] == "NFC"
    assert all(row["scoring_basis"] == "original" for key, row in rows.items() if key != "qwen3")
    assert rows["gemma3_parent"]["profile_match"] == "related_unverified"
    assert rows["gemma3_parent"]["training_tokenizer_reference"] == "google/gemma-3-270m"
    assert "reconstructed" in rows["gemma3_parent"]["profile_match_note"]
    assert all(row["matrix_unit_utilization_percent"] is None and
               row["memory_bandwidth_utilization_percent"] is None for row in rows.values())
    assert len(payload["provenance"]["evidence_files"]) == 16
    assert file_hash(training_root / "site/data/model-training/comparison.csv") == file_hash(
        training_root / "experiments/gemma-270m-colab/training-results/comparison.csv")


@pytest.mark.parametrize("mutation", ["evidence", "aggregate", "reference", "revision"])
def test_training_export_rejects_changed_sources_before_publishing(training_root, mutation):
    source = training_root / "experiments/gemma-270m-colab/training-results"
    if mutation == "evidence":
        with (source / "evidence/V4.2.2/cell-output.txt").open("a") as stream:
            stream.write("changed evidence\n")
    elif mutation == "aggregate":
        records = read_json(source / "comparison.json")
        records[0]["final_finewiki_macro_bpb"] = 0.1
        write_json(source / "comparison.json", records)
    else:
        path = source.parent / "gemma_270m_colab_v5e1_V4_5_1.ipynb"
        text = path.read_text()
        old = "Qwen/Qwen3-0.6B" if mutation == "reference" else "c1899de289a04d12100db370d81485cdf75e47ca"
        path.write_text(text.replace(old, "different-tokenizer"))
    with pytest.raises((AssertionError, ValueError)):
        training_study.build(training_root)
    assert not (training_root / "site/data/model-training/results.json").exists()


def test_training_results_survive_empty_offline_kit_and_source_selection(training_root, tmp_path):
    training_study.build(training_root)
    (training_root / "site/data/model-training/private.bin").write_bytes(b"not an aggregate")
    kit = tmp_path / "portable"
    offline._copy_site(training_root, kit, set(), set(), set())
    # Source archives use an explicit allowlist even when extra files exist locally.
    selected = {path.relative_to(training_root).as_posix() for path in publication.source_paths(training_root)}
    for name in ("results.json", "comparison.csv", "guide.md"):
        relative = "site/data/model-training/" + name
        assert (kit / relative).is_file()
        assert relative in selected
    assert "site/data/model-training/private.bin" not in selected
    assert not (kit / "site/data/model-training/private.bin").exists()
    assert not any("training-results/evidence" in path for path in selected)


def test_training_export_absent_source_does_not_start_training(tmp_path):
    assert training_study.build(tmp_path)["status"] == "unavailable"
    assert not (tmp_path / "site").exists()


def test_browser_training_filters_do_not_inherit_aliases_or_mix_scoring(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable; browser helper check needs a JS runtime")
    helper = tmp_path / "model-training.mjs"
    shutil.copyfile(ROOT / "site/model-training.js", helper)
    study = read_json(ROOT / "site/data/model-training/results.json")
    script = """
      import assert from 'node:assert/strict';
      import {trainingRunsForProfile,selectTrainingRuns} from './model-training.mjs';
      const study=JSON.parse(process.argv[1]);
      assert.equal(trainingRunsForProfile(study,'gemma_v31').length,0);
      assert.equal(trainingRunsForProfile(study,'deepseek_v31_base').length,0);
      assert.equal(trainingRunsForProfile(study,'llama3')[0].tokenizer,'Llama 3');
      const original=selectTrainingRuns(study,{basis:'original'});
      assert.equal(original.length,6);
      assert.equal(original[0].profile_id,'llama3');
      assert.equal(original[1].profile_id,'deepseek_v3_base');
      assert.equal(selectTrainingRuns(study,{basis:'NFC'})[0].profile_id,'qwen3');
      assert.equal(selectTrainingRuns(study,{tokenizer:'qwen3',basis:'original'}).length,0);
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'bytes'})[0].profile_id,'deepseek_v3_base');
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'tokens'})[0].profile_id,'llama3');
    """
    subprocess.run([node, "--input-type=module", "-e", script, json.dumps(study)], cwd=tmp_path, check=True)


def test_training_chart_uses_real_token_units_and_excludes_nfc_from_fit(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable; chart arithmetic needs a JS runtime")
    shutil.copyfile(ROOT / "site/training-chart.js", tmp_path / "training-chart.mjs")
    study = read_json(ROOT / "site/data/model-training/results.json")
    script = """
      import assert from 'node:assert/strict';
      import {trainingEfficiencyPoints,trainingLinearFit} from './training-chart.mjs';
      const study=JSON.parse(process.argv[1]);
      const before=JSON.stringify(study);
      const points=trainingEfficiencyPoints(study.runs);
      assert.equal(points.length,7);
      const llama=points.find(row=>row.id==='llama3');
      assert.equal(llama.tokens,80307432);
      assert.equal(llama.x,80.307432);
      assert.ok(Math.abs(llama.reduction-3.486281)<1e-10);
      assert.ok(Math.abs(llama.ratio-0.0434116856589313)<1e-9);
      assert.ok(points.find(row=>row.id==='gemma3_parent').related);
      assert.equal(JSON.stringify(study),before);
      const fit=trainingLinearFit(points);
      assert.equal(fit.count,6);
      assert.ok(Math.abs(fit.slope-0.004960442629864031)<1e-12);
      assert.ok(Math.abs(fit.intercept-2.9290214172938813)<1e-10);
      assert.ok(Math.abs(fit.r2-0.0756328394624054)<1e-10);
      const exact=[{x:1,reduction:2,basis:'original'},
        {x:2,reduction:4,basis:'original'},
        {x:3,reduction:999,basis:'NFC'}];
      assert.deepEqual(trainingLinearFit(exact),{slope:2,intercept:0,r2:1,count:2});
      assert.equal(trainingLinearFit(exact.filter(row=>row.basis==='NFC')),null);
      assert.equal(trainingLinearFit([{x:1,reduction:2,basis:'original'},
        {x:1,reduction:3,basis:'original'}]),null);
      assert.throws(()=>trainingEfficiencyPoints([{status:'completed',tokenizer:'bad',
        scored_tokens:0,initial_finewiki_macro_bpb:4,final_finewiki_macro_bpb:2}]),/Invalid saved/);
    """
    subprocess.run([node, "--input-type=module", "-e", script, json.dumps(study)], cwd=tmp_path, check=True)
    selected = {path.relative_to(ROOT).as_posix() for path in publication.source_paths(ROOT)}
    assert "site/training-chart.js" in selected
