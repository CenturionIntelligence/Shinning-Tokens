"""Create V4.7.1 with official MiniMax-M3 and normalized-text scoring."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "gemma_270m_colab_v5e1_V4_5_1.ipynb"
TARGET = HERE.parent / "gemma_270m_colab_v5e1_V4_7_1.ipynb"


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one anchor; found {source.count(old)}: {old[:100]}")
    return source.replace(old, new, 1)


def literals(notebook):
    cell = next(c for c in notebook["cells"] if "PROGRAM_SOURCE =" in "".join(c["source"]))
    return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse("".join(cell["source"])).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("PROGRAM_SOURCE", "CONFIG")}


def tokenizer_pin():
    tree = ast.parse((HERE / "minimax_tokenizer.py").read_text())
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
        and n.targets[0].id == "MINIMAX_TOKENIZER"))


def build_source(source):
    source = source.replace("V4.5.1", "V4.7.1")
    additions = "\n\n".join((HERE / name).read_text() for name in ("minimax_tokenizer.py", "nfc_view.py"))
    replacements = {}
    for node in ast.parse(additions).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            replacements[node.name] = ast.get_source_segment(additions, node)
        elif isinstance(node, ast.Assign):
            replacements[node.targets[0].id] = ast.get_source_segment(additions, node)
    lines = source.splitlines(True)
    for node in reversed(ast.parse(source).body):
        name = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in ("QWEN3_TOKENIZER", "Qwen3Tokenizer"):
            lines[node.lineno - 1:node.end_lineno] = []
        elif name in replacements:
            lines[node.lineno - 1:node.end_lineno] = [replacements.pop(name) + "\n"]
    source = once("".join(lines), "\ndef main():", "\n\n" + "\n\n".join(replacements.values()) + "\n\ndef main():")
    source = once(source, 'ENCODING_SCHEMA = "v451-qwen3-nfc-document-encoding-1"',
        'ENCODING_SCHEMA = "v471-minimax-m3-nfc-document-encoding-1"')
    source = once(source, '"schema": "sequence-aware-token-cache-v6-qwen3-nfc-bytes"',
        '"schema": "sequence-aware-token-cache-v8-minimax-m3-nfc-bytes"')
    source = source.replace("Qwen3", "MiniMax-M3")
    ast.parse(source)
    return source


def markdown(text):
    return {"cell_type": "markdown", "id": hashlib.sha256(text.encode()).hexdigest()[:8],
        "metadata": {}, "source": text.splitlines(True)}


def build_notebook():
    notebook = json.loads(BASE.read_text())
    values = literals(notebook)
    source = build_source(values["PROGRAM_SOURCE"])
    config = values["CONFIG"]
    pin = tokenizer_pin()
    config.update(version="V4.7.1", experiment="GEM-COLAB-V4.7.1", requirement_prefix="V4.7.1",
        implementation_revision="V4.7.1-minimax-m3-official-nfc-delayed-discovery-1",
        tokenizer_reference=pin["reference"], tokenizer_revision=pin["revision"],
        scoring_text_form="NFC-normalized UTF-8")
    notebook["metadata"]["colab"]["name"] = TARGET.name
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if "PROGRAM_SOURCE =" in text:
            tail = text[text.index('CONFIG["tokenizer_reference"]'):]
            tail = once(tail, "CONFIG[\"tokenizer_revision\"] = 'c1899de289a04d12100db370d81485cdf75e47ca'",
                'CONFIG["tokenizer_revision"] = ' + repr(pin["revision"]))
            tail = once(tail, '"V3-tokenizers" / "qwen3"', '"V3-tokenizers" / "minimax_m3"')
            tail = tail.replace("V4_5_1", "V4_7_1").replace("V4.5.1", "V4.7.1")
            text = "PROGRAM_SOURCE = " + repr(source) + "\nCONFIG = " + repr(config) + "\n" + tail
        else:
            text = text.replace("V4.5.1", "V4.7.1").replace("gemma_colab_pilot_V4_5_1", "gemma_colab_pilot_V4_7_1")
            text = text.replace("Qwen/Qwen3-0.6B", pin["reference"]).replace("Qwen3", "MiniMax-M3")
        cell["source"] = text.splitlines(True)
        if cell["cell_type"] == "code":
            ast.parse(text)
            cell.update(outputs=[], execution_count=None)
    for index, name in ((0, "INTRO.md"), (1, "REQUIREMENTS.md")):
        notebook["cells"][index] = markdown((HERE / name).read_text())
    notebook["cells"][16] = markdown("".join(notebook["cells"][16]["source"]).replace("official-Qwen3-NFC", "official-MiniMax-M3-NFC"))
    return notebook, source


def main():
    runner, provenance = HERE / "runner.py", HERE / "build_provenance.json"
    if any(path.exists() for path in (TARGET, runner, provenance)):
        raise FileExistsError("Preserving delivered artifacts; create a new version.")
    notebook, source = build_notebook()
    with runner.open("x") as stream:
        stream.write(source)
    with TARGET.open("x") as stream:
        json.dump(notebook, stream, indent=1, ensure_ascii=False)
        stream.write("\n")
    with provenance.open("x") as stream:
        json.dump({"base_notebook": BASE.name, "base_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
            "notebook_sha256": hashlib.sha256(TARGET.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(source.encode()).hexdigest(), "tokenizer": tokenizer_pin(),
            "scoring_text_form": "official MiniMax-M3 NFC-normalized UTF-8", "source_corpus_modified": False,
            "discovery_start_after_updates": 1000, "training_seconds": 1200,
            "device_tests_executed": False}, stream, indent=2)
        stream.write("\n")
    print(TARGET)


if __name__ == "__main__":
    main()
