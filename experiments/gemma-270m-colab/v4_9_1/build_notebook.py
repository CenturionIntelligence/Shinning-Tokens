"""Create V4.9.1 with the pinned Kimi K3 native tokenizer and raw-byte scoring."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "gemma_270m_colab_v5e1_V4_8_1.ipynb"
TARGET = HERE.parent / "gemma_270m_colab_v5e1_V4_9_1.ipynb"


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
    tree = ast.parse((HERE / "kimi_tokenizer.py").read_text())
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
        and n.targets[0].id == "KIMI_TOKENIZER"))


def build_source(source):
    source = source.replace("V4.8.1", "V4.9.1")
    additions = (HERE / "kimi_tokenizer.py").read_text()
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
        if name in ("GLM_TOKENIZER", "GLMTokenizer"):
            lines[node.lineno - 1:node.end_lineno] = []
        elif name in replacements:
            lines[node.lineno - 1:node.end_lineno] = [replacements.pop(name) + "\n"]
    source = once("".join(lines), "\ndef main():", "\n\n" + "\n\n".join(replacements.values()) + "\n\ndef main():")
    source = once(source, 'ENCODING_SCHEMA = "v481-glm53-byte-document-encoding-1"',
        'ENCODING_SCHEMA = "v491-kimi-k3-byte-document-encoding-1"')
    source = once(source, '"schema": "sequence-aware-token-cache-v9-glm53-bytes"',
        '"schema": "sequence-aware-token-cache-v10-kimi-k3-bytes"')
    source = source.replace("GLM-5.3", "Kimi K3")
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
    config.update(version="V4.9.1", experiment="GEM-COLAB-V4.9.1", requirement_prefix="V4.9.1",
        implementation_revision="V4.9.1-kimi-k3-delayed-discovery-memory-trigger-1",
        tokenizer_reference=pin["reference"], tokenizer_revision=pin["revision"])
    notebook["metadata"]["colab"]["name"] = TARGET.name
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if "PROGRAM_SOURCE =" in text:
            tail = text[text.index('CONFIG["tokenizer_reference"]'):]
            tail = once(tail, "CONFIG[\"tokenizer_revision\"] = 'ba32f8c19c8738e2c57c71798c601d477a7bf844'",
                'CONFIG["tokenizer_revision"] = ' + repr(pin["revision"]))
            tail = once(tail, '"V3-tokenizers" / "glm53"', '"V3-tokenizers" / "kimi_k3"')
            tail = tail.replace("V4_8_1", "V4_9_1").replace("V4.8.1", "V4.9.1")
            text = "PROGRAM_SOURCE = " + repr(source) + "\nCONFIG = " + repr(config) + "\n" + tail
        else:
            text = text.replace("V4.8.1", "V4.9.1").replace("gemma_colab_pilot_V4_8_1", "gemma_colab_pilot_V4_9_1")
            text = text.replace("zai-org/GLM-5.3", pin["reference"]).replace("GLM-5.3", "Kimi K3")
            text = text.replace("tokenizer.json", "tiktoken.model and tokenizer_config.json")
        cell["source"] = text.splitlines(True)
        if cell["cell_type"] == "code":
            ast.parse(text)
            cell.update(outputs=[], execution_count=None)
    for index, name in ((0, "INTRO.md"), (1, "REQUIREMENTS.md")):
        notebook["cells"][index] = markdown((HERE / name).read_text())
    notebook["cells"][4] = markdown("## 2. Native Kimi K3 tokenizer and corpus access\nDownload pinned tiktoken.model, tokenizer_config.json, audited tokenization source and LICENSE. Verify all hashes; the downloaded Python is audit data and is never imported. Native tiktoken uses the pinned K3 pattern, complete reserved-ID range and direct text-encoding behavior. HF_TOKEN remains for corpus sources; no pretrained weights or chat/multimodal processor.\n")
    notebook["cells"][8] = markdown("## 4. Encode Kimi K3 once; pack both contexts\nReuse the frozen 256 MiB original corpus and holdouts. Native tiktoken uses official direct text encoding, allowed_special=all, 400,000-character slices and 25,000-character consecutive-run limits. No automatic BOS/EOS, normalization or chat template. Verify exact original bytes, encode once, and pack 1,024/2,048 sequentially. Cache identity includes ranks, config, pattern, special table, text policy and chunking.\n")
    data = "".join(notebook["cells"][16]["source"])
    data = data[:data.index("\nV4.9.1 retains the frozen raw corpus")]
    data += "\nV4.9.1 keeps the frozen raw corpus and original-byte scoring. Native Kimi K3 uses the pinned ranks, regex and full 256-entry reserved/special range, including configured names. Match upstream direct text encoding with allowed_special=all and reference 400,000/25,000-character chunking. No automatic native BOS/EOS, normalization or chat/multimodal formatting. Literal native marker spellings can map to native special IDs and retain their exact source-byte lengths. Encode once, verify every document byte, and pack both contexts under a full-pipeline hash and separate Kimi cache schemas. Keep initial batches, delayed discovery, 20-minute timer, 3M/1M cycle and measurements.\n"
    notebook["cells"][16] = markdown(data)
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
            "latest_family_checked_on": "2026-10-25", "scoring_text_form": "original frozen UTF-8 bytes",
            "discovery_start_after_updates": 1000, "training_seconds": 1200,
            "device_tests_executed": False}, stream, indent=2)
        stream.write("\n")
    print(TARGET)


if __name__ == "__main__":
    main()
