"""Saved training results must retain identity, scoring and evidence boundaries."""

import csv
import json
import runpy
import shutil
import subprocess

import pytest

from tokenizer_lab.core.io import ROOT, file_hash, read_json, write_json
from tokenizer_lab.publish import offline, publication
from tokenizer_lab.studies import training_study


@pytest.fixture
def training_root(tmp_path):
    source = ROOT / "experiments/gemma-270m-colab/training-results"
    destination = tmp_path / "experiments/gemma-270m-colab/training-results"
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", ".~lock*"))
    for row in read_json(source / "comparison.json"):
        notebook = source / row["notebook"]
        target = destination / row["notebook"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(notebook, target)
    for name in (
        "configs/registry.json",
        "docs/MODEL_TRAINING.md",
        "site/data/hub.json.gz",
        "site/data/code-study/study.json.gz",
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return tmp_path


def test_training_export_matches_evidence_and_preserves_scoring_identity(training_root):
    result = training_study.build(training_root)
    assert result["runs"] == 11 and result["related_profiles"] == 1
    payload = read_json(training_root / "site/data/model-training/results.json")
    rows = {row["profile_id"]: row for row in payload["runs"]}
    assert set(rows) == {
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
        "qwen25",
    }
    assert rows["llama3"]["scored_tokens"] == 80307432
    assert rows["deepseek_v3_base"]["final_finewiki_macro_bpb"] == 1.786081
    assert rows["o200k"]["scored_tokens"] == 66591013
    assert rows["qwen3"]["scoring_basis"] == "NFC"
    mini = rows["minimax_m3"]
    assert mini["scoring_basis"] == "NFC"
    assert mini["training_tokenizer_reference"] == "MiniMaxAI/MiniMax-M3"
    assert mini["scored_tokens"] == 66584124
    assert mini["tokens_by_context"] == {"long": 15875320, "short": 50708804}
    assert mini["final_finewiki_macro_bpb"] == 1.841950
    assert mini["scoring_bytes_per_second"] == 241418.8
    assert mini["native_ids"] == 200061 and mini["model_rows"] == 200064
    assert mini["model_parameters"] == 228366976
    assert mini["final_short_batch"] == 3 and mini["final_long_batch"] == 2
    assert mini["sampled_peak_active_gib"] == 5.537
    assert mini["sampled_peak_active_percent"] == 35.161
    assert mini["estimated_hbm_percent_of_peak"] == 59.95
    assert mini["finewiki_languages"]["ibo_Latn"]["final"] == 2.214610
    assert mini["evidence_precision"] == "displayed rounded values"
    glm = rows["glm47_flash"]
    assert glm["training_tokenizer_reference"] == "zai-org/GLM-5.3"
    assert glm["training_tokenizer_revision_requested"] == "ba32f8c19c8738e2c57c71798c601d477a7bf844"
    assert glm["training_tokenizer_sha256"] == "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
    assert "by SHA256" in glm["profile_match_note"]
    assert glm["scored_tokens"] == 75025662
    assert glm["tokens_by_context"] == {"long": 17898704, "short": 57126958}
    assert glm["final_finewiki_macro_bpb"] == 1.831796
    assert glm["scoring_bytes_per_second"] == 254400.4
    assert glm["model_parameters"] == 199435776
    assert glm["native_ids"] == 154856 and glm["model_rows"] == 154859
    assert glm["sampled_peak_active_percent"] == 34.773
    kimi = rows["kimi_k3"]
    assert kimi["training_tokenizer_reference"] == "moonshotai/Kimi-K3"
    assert kimi["training_tokenizer_revision_requested"] == "f831ab66814297da540d832a5235f8e904f29d06"
    assert kimi["scored_tokens"] == 73282161
    assert kimi["tokens_by_context"] == {"long": 17874162, "short": 55407999}
    assert kimi["final_finewiki_macro_bpb"] == 1.828441
    assert kimi["scoring_bytes_per_second"] == 246741.3
    assert kimi["native_ids"] == 163840 and kimi["model_rows"] == 163843
    assert kimi["model_parameters"] == 205185536
    assert kimi["final_short_batch"] == 3 and kimi["final_long_batch"] == 2
    assert kimi["sampled_peak_active_percent"] == 35.241
    assert kimi["finewiki_languages"]["jpn_Jpan"]["final"] == 1.589959
    assert all(
        row["scoring_basis"] == "original" for key, row in rows.items() if key not in {"qwen3", "minimax_m3", "qwen25"}
    )
    qwen25 = rows["qwen25"]
    assert qwen25["scoring_basis"] == "NFC"
    assert qwen25["training_tokenizer_reference"] == "Qwen/Qwen2.5-0.5B"
    assert qwen25["scored_tokens"] == 83012293
    assert qwen25["final_finewiki_macro_bpb"] == 1.8085
    assert qwen25["profile_match"] == "recorded_tokenizer"
    assert rows["gemma3_parent"]["profile_match"] == "related_unverified"
    assert rows["gemma3_parent"]["training_tokenizer_reference"] == "google/gemma-3-270m"
    assert "reconstructed" in rows["gemma3_parent"]["profile_match_note"]
    assert all(
        row["matrix_unit_utilization_percent"] is None and row["memory_bandwidth_utilization_percent"] is None
        for row in rows.values()
    )
    assert len(payload["provenance"]["evidence_files"]) == 21
    protocol = payload["learning_scores"]
    assert protocol["domains"]["human"]["languages"] == 24
    assert protocol["domains"]["code"]["languages"] == 32
    assert protocol["domains"]["code"]["split"] == "evaluation"
    assert len(protocol["reference_profiles"]) == 10
    for path, digest in protocol["sources"].items():
        assert file_hash(training_root / path) == digest
    expected_scores = {
        "deepseek_v3_base": (1.0556618380650906, 1.1832318583323733, 1.119446848198732),
        "llama3": (0.8772829481296219, 1.291749116874405, 1.0845160325020136),
        "qwen3": (0.7724914744183017, 1.0042186847317598, 0.8883550795750308),
        "kimi_k3": (0.7330403352413987, 0.9299737004507271, 0.8315070178460628),
    }
    for identifier, expected in expected_scores.items():
        assert tuple(rows[identifier][key] for key in training_study.SCORE_FIELDS) == pytest.approx(expected)
    for row in rows.values():
        inputs = row["learning_score_inputs"]
        assert inputs["human"]["utf8_bytes"] == 23437127
        assert inputs["code"]["utf8_bytes"] == 349950255
        assert inputs["human"]["documents"] == 5941
        assert inputs["code"]["documents"] == 25600
        assert row["learning_score_avg"] == pytest.approx(
            (row["learning_score_human"] + row["learning_score_code"]) / 2
        )
    assert rows["qwen3"]["learning_score_inputs"]["code"]["nonexact_documents"] == 17
    with (training_root / "experiments/gemma-270m-colab/training-results/comparison.csv").open() as stream:
        original_csv = list(csv.DictReader(stream))
    with (training_root / "site/data/model-training/comparison.csv").open() as stream:
        exported_csv = list(csv.DictReader(stream))
    assert len(original_csv) == len(exported_csv)
    for original, exported in zip(original_csv, exported_csv, strict=False):
        assert {key: exported[key] for key in original} == original
        run = next((row for row in rows.values() if row["version"] == original["version"]), None)
        for key in training_study.SCORE_FIELDS:
            if run:
                assert float(exported[key]) == run[key]
            else:
                assert exported[key] == ""


@pytest.mark.parametrize(
    "mutation",
    [
        "evidence",
        "aggregate",
        "reference",
        "revision",
        "minimax_evidence",
        "minimax_revision",
        "glm_revision",
        "kimi_evidence",
        "kimi_revision",
    ],
)
def test_training_export_rejects_changed_sources_before_publishing(training_root, mutation):
    source = training_root / "experiments/gemma-270m-colab/training-results"
    if mutation in {"evidence", "minimax_evidence", "kimi_evidence"}:
        version = "V4.9.1" if mutation == "kimi_evidence" else "V4.7.1" if mutation == "minimax_evidence" else "V4.2.2"
        with (source / f"evidence/{version}/cell-output.txt").open("a") as stream:
            stream.write("changed evidence\n")
    elif mutation == "aggregate":
        records = read_json(source / "comparison.json")
        records[0]["final_finewiki_macro_bpb"] = 0.1
        write_json(source / "comparison.json", records)
    else:
        version = {"kimi_revision": "V4_9_1", "glm_revision": "V4_8_1", "minimax_revision": "V4_7_1"}.get(
            mutation, "V4_5_1"
        )
        path = source.parent / f"gemma_270m_colab_v5e1_{version}.ipynb"
        text = path.read_text()
        old = (
            "f831ab66814297da540d832a5235f8e904f29d06"
            if mutation == "kimi_revision"
            else "ba32f8c19c8738e2c57c71798c601d477a7bf844"
            if mutation == "glm_revision"
            else "f0e1c1e04d40177e4673a22097036854f536e9c0"
            if mutation == "minimax_revision"
            else "Qwen/Qwen3-0.6B"
            if mutation == "reference"
            else "c1899de289a04d12100db370d81485cdf75e47ca"
        )
        path.write_text(text.replace(old, "different-tokenizer"))
    with pytest.raises((AssertionError, ValueError)):
        training_study.build(training_root)
    assert not (training_root / "site/data/model-training/results.json").exists()


def test_training_artifact_alias_rejects_hash_mismatch_even_with_valid_manifest(training_root):
    source = training_root / "experiments/gemma-270m-colab/training-results"
    evidence = source / "evidence/V4.8.1/cell-output.txt"
    original_hash = "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
    text = evidence.read_text()
    assert text.count(original_hash) == 1
    evidence.write_text(text.replace(original_hash, "0" * 64))
    manifest = read_json(source / "evidence-manifest.json")
    entry = next(entry for entry in manifest["files"] if entry["path"] == "V4.8.1/cell-output.txt")
    entry["sha256"] = file_hash(evidence)
    write_json(source / "evidence-manifest.json", manifest)
    for name, content in runpy.run_path(str(source / "build_comparison.py"))["build"]().items():
        (source / name).write_text(content)
    with pytest.raises(ValueError, match="alias tokenizer artifact differs"):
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
      assert.equal(original.length,8);
      assert.equal(original[0].profile_id,'llama3');
      assert.equal(original[1].profile_id,'deepseek_v3_base');
      assert.equal(selectTrainingRuns(study,{basis:'NFC'})[0].profile_id,'qwen25');
      assert.deepEqual(selectTrainingRuns(study,{basis:'NFC'}).map(row=>row.profile_id),['qwen25','qwen3','minimax_m3']);
      assert.equal(selectTrainingRuns(study,{tokenizer:'minimax_m3',basis:'original'}).length,0);
      assert.equal(trainingRunsForProfile(study,'minimax_m3')[0].version,'V4.7.1');
      assert.equal(trainingRunsForProfile(study,'minimax_m2').length,0);
      assert.equal(trainingRunsForProfile(study,'glm47_flash')[0].tokenizer,'GLM-5.3');
      assert.equal(trainingRunsForProfile(study,'glm45').length,0);
      assert.equal(selectTrainingRuns(study,{tokenizer:'glm47_flash',basis:'NFC'}).length,0);
      assert.equal(trainingRunsForProfile(study,'kimi_k3')[0].tokenizer,'Kimi-K3');
      assert.equal(trainingRunsForProfile(study,'kimi_k2').length,0);
      assert.equal(selectTrainingRuns(study,{tokenizer:'kimi_k3',basis:'NFC'}).length,0);
      assert.equal(selectTrainingRuns(study,{tokenizer:'qwen3',basis:'original'}).length,0);
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'bytes'})[0].profile_id,'deepseek_v3_base');
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'tokens'})[0].profile_id,'llama3');
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'learning_score_human'})[0].profile_id,'deepseek_v3_base');
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'learning_score_code'})[0].profile_id,'llama3');
      assert.equal(selectTrainingRuns(study,{basis:'original',sort:'learning_score_avg'})[0].profile_id,'deepseek_v3_base');
      assert.equal(selectTrainingRuns(study,{basis:'NFC',sort:'learning_score_avg'})[0].profile_id,'qwen25');
      const before=study.runs.find(row=>row.profile_id==='kimi_k3').learning_score_avg;
      assert.equal(selectTrainingRuns(study,{tokenizer:'kimi_k3',sort:'learning_score_avg'})[0].learning_score_avg,before);
      const missing={runs:[{tokenizer:'Missing',version:'x',scoring_basis:'original'},
        {tokenizer:'Measured',version:'y',scoring_basis:'original',learning_score_avg:0.5}]};
      assert.equal(selectTrainingRuns(missing,{sort:'learning_score_avg'})[0].tokenizer,'Measured');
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
      assert.equal(points.length,11);
      const mini=points.find(row=>row.id==='minimax_m3');
      assert.equal(mini.tokens,66584124);
      assert.equal(mini.basis,'NFC');
      assert.ok(Math.abs(mini.reduction-3.274128)<1e-10);
      assert.ok(Math.abs(mini.ratio-0.04917280281407622)<1e-12);
      const glm=points.find(row=>row.id==='glm47_flash');
      assert.equal(glm.tokens,75025662);
      assert.equal(glm.basis,'original');
      assert.ok(Math.abs(glm.reduction-3.629502)<1e-10);
      assert.ok(Math.abs(glm.ratio-0.048376807391582906)<1e-12);
      const kimi=points.find(row=>row.id==='kimi_k3');
      assert.equal(kimi.tokens,73282161);
      assert.equal(kimi.basis,'original');
      assert.ok(Math.abs(kimi.reduction-3.683932)<1e-10);
      assert.ok(Math.abs(kimi.ratio-0.050270515357755355)<1e-12);
      const llama=points.find(row=>row.id==='llama3');
      assert.equal(llama.tokens,80307432);
      assert.equal(llama.x,80.307432);
      assert.ok(Math.abs(llama.reduction-3.486281)<1e-10);
      assert.ok(Math.abs(llama.ratio-0.0434116856589313)<1e-9);
      assert.ok(points.find(row=>row.id==='gemma3_parent').related);
      assert.equal(JSON.stringify(study),before);
      const fit=trainingLinearFit(points);
      assert.equal(fit.count,8);
      assert.ok(Math.abs(fit.slope-0.008951610582717076)<1e-12);
      assert.ok(Math.abs(fit.intercept-2.7650593184134875)<1e-10);
      assert.ok(Math.abs(fit.r2-0.19006761285614882)<1e-10);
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
