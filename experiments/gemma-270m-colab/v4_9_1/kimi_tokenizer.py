"""Native Kimi K3 text encoding; exact original UTF-8 byte accounting."""
KIMI_TOKENIZER = {'reference': 'moonshotai/Kimi-K3', 'revision': 'f831ab66814297da540d832a5235f8e904f29d06', 'sha256': 'b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103', 'config_sha256': '5d0803c94db9cd78763499e0956c95fd5a225c14a727e5a6cf5db3f96f010a6e', 'source_sha256': 'f28ea66e2d862a2a5814970b2ce40c2f7d8296ff09aed90a7e7def689b906944', 'license_sha256': '20c797ce19af0c17de52c6afb144644768a591c521655f5ebf5712c9850f2887', 'vocabulary_ids': 163840, 'mergeable_ids': 163584, 'model_rows': 163843, 'expected_parameters': 205185536}
KIMI_PATTERN = "[\\p{Han}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
def kimi_text_chunks(text):
    """Match upstream 400000-character slices and 25000-character run limits."""
    for start in range(0, len(text), 400000):
        part = text[start:start + 400000]
        boundary, run_length, was_space = 0, 0, None
        for position, character in enumerate(part):
            is_space = character.isspace()
            run_length = run_length + 1 if is_space == was_space else 1
            was_space = is_space
            if run_length > 25000:
                yield part[boundary:position]
                boundary, run_length = position, 1
        if boundary < len(part):
            yield part[boundary:]


class KimiTokenizer:
    def __init__(self, ranks, specials):
        import tiktoken
        self.engine = tiktoken.Encoding(name="kimi-k3", pat_str=KIMI_PATTERN,
            mergeable_ranks=ranks, special_tokens=specials, explicit_n_vocab=163840)

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("The corpus protocol adds only its separate packing BOS/EOS.")
        ids = []
        for part in kimi_text_chunks(text):
            ids.extend(self.engine.encode(part, allowed_special="all"))
        return ids

    def decode_tokens_bytes(self, ids):
        return self.engine.decode_tokens_bytes(ids)

    def decode(self, ids):
        return self.engine.decode(ids)


def prepare_tokenizer(config, destination):
    import base64
    from huggingface_hub import hf_hub_download
    if (config["tokenizer_reference"] != KIMI_TOKENIZER["reference"]
            or config["tokenizer_revision"] != KIMI_TOKENIZER["revision"]
            or config["model_id"] != "google/gemma-3-270m"
            or importlib.metadata.version("tiktoken") != "0.14.0"):
        raise ValueError("V4.9.1 requires the pinned Kimi K3 tokenizer, tiktoken 0.14.0 and Gemma backbone.")
    destination.mkdir(parents=True, exist_ok=True)
    files = {"tiktoken.model": KIMI_TOKENIZER["sha256"],
        "tokenizer_config.json": KIMI_TOKENIZER["config_sha256"],
        "tokenization_kimi.py": KIMI_TOKENIZER["source_sha256"],
        "LICENSE": KIMI_TOKENIZER["license_sha256"]}
    for name, digest in files.items():
        source = Path(hf_hub_download(repo_id=KIMI_TOKENIZER["reference"], filename=name,
            revision=KIMI_TOKENIZER["revision"], cache_dir=config["tokenizer_cache_directory"]))
        if sha256_file(source) != digest:
            raise ValueError("Pinned Kimi K3 asset checksum differs: " + name)
        shutil.copyfile(source, destination / name)
    # Upstream Python is preserved as audit data only; it is never imported.
    lines = (destination / "tiktoken.model").read_bytes().splitlines()
    ranks = {base64.b64decode(piece, validate=True): int(index)
        for piece, index in (line.split() for line in lines)}
    if (len(lines) != 163584 or len(ranks) != 163584
            or sorted(ranks.values()) != list(range(163584))
            or any(bytes([value]) not in ranks for value in range(256))):
        raise ValueError("Expected all 163584 contiguous Kimi K3 mergeable ranks and byte coverage.")
    raw = read_json(destination / "tokenizer_config.json")
    added = {int(index): value for index, value in raw["added_tokens_decoder"].items()}
    if (len(added) != 16 or not set(added).issubset(range(163584, 163840))
            or any(value["lstrip"] or value["rstrip"] for value in added.values())):
        raise ValueError("Unexpected pinned Kimi K3 named-token definitions.")
    specials = {added[index]["content"] if index in added else f"<|reserved_token_{index}|>": index
        for index in range(163584, 163840)}
    if len(specials) != 256:
        raise ValueError("Kimi K3 reserved token spellings must be unique.")
    tokenizer = KimiTokenizer(ranks, specials)
    ids = sorted(set(ranks.values()) | set(specials.values()))
    if ids != list(range(163840)) or tokenizer.engine.n_vocab != 163840:
        raise ValueError("Expected exactly 163840 contiguous native Kimi K3 IDs.")
    mapping = {index: index + 1 for index in ids}
    rows, total = len(ids) + 3, 100326016 + (len(ids) + 3) * 640
    if rows != KIMI_TOKENIZER["model_rows"] or total != KIMI_TOKENIZER["expected_parameters"]:
        raise ValueError("Unexpected model size after Kimi K3 vocabulary adaptation.")
    constructor = {"name": "kimi-k3", "pat_str": KIMI_PATTERN,
        "mergeable_ranks_file": "tiktoken.model", "source_files_sha256": files,
        "special_tokens": specials, "tiktoken_version": importlib.metadata.version("tiktoken"),
        "allowed_special": "all", "automatic_bos_eos": False, "normalization": None,
        "max_encode_chars": 400000, "max_consecutive_chars": 25000,
        "reference_scope": "Upstream direct text encode, allow_special_tokens=True; no chat or multimodal processor"}
    pipeline_sha256 = hashlib.sha256(json.dumps(constructor, sort_keys=True).encode()).hexdigest()
    write_json(destination / "native_tiktoken.json", constructor)
    info = {"reference": KIMI_TOKENIZER["reference"], "revision": KIMI_TOKENIZER["revision"],
        "implementation": "native tiktoken 0.14.0 / pinned Kimi K3 pattern, special table and chunking",
        "tokenizer_sha256": pipeline_sha256, "tokenizer_hash_scope": "Ranks, config, audited source, regex, reserved table, text policy, chunking and tiktoken version",
        "mergeable_ranks_sha256": KIMI_TOKENIZER["sha256"], "source_files_sha256": files,
        "vocabulary_ids": len(ids), "mergeable_token_ids": len(ranks),
        "native_special_token_ids": specials, "named_token_definitions": len(added),
        "original_id_space": len(ids), "unused_native_ids": 0, "model_rows": rows,
        "pad_id": 0, "bos_id": len(ids) + 1, "eos_id": len(ids) + 2,
        "id_mapping": "native IDs -> 1..N; PAD=0, BOS=N+1, EOS=N+2",
        "expected_parameters": total, "model_type": "Kimi_K3_native_tiktoken_BPE",
        "normalization": "none", "scoring_text_form": "original frozen UTF-8 bytes",
        "text_encoding_policy": "Upstream direct text encoding with allowed_special=all and reference chunking; no automatic BOS/EOS or chat template",
        "byte_accounting": "Exact original UTF-8 token bytes, including native special spellings and partial UTF-8 fragments",
        "remote_python_executed": False,
        "reference_scope": "Text-only direct encoder; full Transformers wrapper and chat/multimodal parity are not claimed"}
    info["vocabulary_adaptation"] = {"backbone": "Gemma3_270M", "backbone_parameters": 100326016,
        "hidden_size": 640, "native_tokenizer_ids": len(ids), "protocol_tokens": 3,
        "embedding_shape": [rows, 640], "embedding_and_head_tied": True,
        "embedding_parameters": rows * 640, "total_parameters": total,
        "v4_parameters": 268100736, "parameter_delta_from_v4": total - 268100736,
        "automatic_native_special_tokens": False,
        "packing_policy": "Native IDs -> 1..163840; PAD=0, BOS=163841, EOS=163842.",
        "initialization": "Fresh random weights; shared seed/backbone digest; no checkpoint transfer.",
        "cache_policy": "Reuse frozen raw corpus; separate Kimi K3 encoding/packing schemas and full-pipeline hash."}
    write_json(destination / "identity.json", info)
    write_json(destination / "native_ids_in_dense_order.json", ids)
    print(f"Kimi K3: {len(ids):,} IDs; tied table {rows:,} x 640; model {total:,} parameters.", flush=True)
    return tokenizer, mapping, info
