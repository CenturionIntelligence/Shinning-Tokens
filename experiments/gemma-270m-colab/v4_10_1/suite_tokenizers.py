"""Tokenizer Lab snapshot bridge. Data assets are embedded, never downloaded as code."""
def load_embedded_adapter(root):
    import types
    import sys
    root = Path(root)
    package_name = '_gem_suite_tokenizers'
    for name in list(sys.modules):
        if name == package_name or name.startswith(package_name + '.'):
            del sys.modules[name]
    package = types.ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package
    io_module = types.ModuleType(package_name + '.io')
    io_module.ROOT = root
    io_module.file_hash = sha256_file
    io_module.read_json = read_json
    io_module.sha256 = lambda data: hashlib.sha256(data).hexdigest()
    def library_write(path, value, compact=False):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_json(Path(path), value)
    io_module.write_json = library_write
    sys.modules[io_module.__name__] = io_module
    for name, source in [('adapters', LAB_ADAPTERS_SOURCE), ('legacy', LAB_LEGACY_SOURCE)]:
        module = types.ModuleType(package_name + '.' + name)
        module.__package__ = package_name
        module.__file__ = str(root / (name + '.py'))
        sys.modules[module.__name__] = module
        exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return sys.modules[package_name + '.adapters'].load_adapter(TOKENIZER_SPEC['id'], download=False)


def source_byte_weights(length, ends, source_weights=None):
    """Own each input byte once; repeated native offsets receive zero extra bytes."""
    prefix = np.arange(length + 1, dtype=np.int64) if source_weights is None else np.concatenate(
        ([0], np.cumsum(source_weights, dtype=np.int64)))
    out, consumed = [], 0
    for end in ends:
        end = min(length, max(consumed, int(end)))
        out.append(int(prefix[end] - prefix[consumed]))
        consumed = end
    if out:
        out[-1] += int(prefix[-1] - prefix[consumed])
    return out


def replace_weighted(data, weights, old, new):
    """Retain exact source-byte ownership through ChatGLM1's declared escapes."""
    if old not in data:
        return data, weights
    chunks, accounted, start = [], [], 0
    while True:
        where = data.find(old, start)
        if where < 0:
            chunks.append(data[start:]); accounted.extend(weights[start:]); break
        chunks.extend((data[start:where], new))
        accounted.extend(weights[start:where])
        accounted.extend([sum(weights[where:where + len(old)])] + [0] * (len(new) - 1))
        start = where + len(old)
    return b''.join(chunks), accounted


class SuiteTokenizer:
    def __init__(self, adapter):
        self.adapter = adapter
        self.nfc = TOKENIZER_METADATA['nfc']

    def normalize(self, text):
        return __import__('unicodedata').normalize('NFC', text) if self.nfc else text

    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError('The protocol adds separate BOS/EOS; automatic native insertion is disabled.')
        return self.adapter.encode(text)

    def encode_accounted(self, text):
        a, kind = self.adapter, TOKENIZER_SPEC['kind']
        data = text.encode('utf-8')
        if kind in ('huggingface', 'local', 'legacy_gpt2'):
            encoded = a.tokenizer.encode(text, add_special_tokens=False)
            prefix = np.concatenate(([0], np.cumsum([len(c.encode('utf-8')) for c in text])))
            weights = source_byte_weights(len(data), [prefix[end] for _, end in encoded.offsets])
            ids = encoded.ids
        elif kind == 'sentencepiece':
            ids, weights = [], []
            pending = 0
            chunks = a.pattern.split(text) if a.pattern else [text]
            for chunk in chunks:
                if not chunk:
                    continue
                if chunk in a.intercept:
                    ids.append(a.intercept[chunk]); weights.append(len(chunk.encode('utf-8')) + pending)
                    pending = 0
                    continue
                transformed = chunk.encode('utf-8')
                owned = [1] * len(transformed)
                if a.native.get('remove_space') or a.native.get('do_lower_case'):
                    raise ValueError('Unreviewed legacy whitespace/case transform; preserve this run for inspection.')
                if a.native.get('transforms'):
                    for old, new in [(b'\n', b'<n>'), (b'\t', b'<|tab|>')] + [
                            (b' ' * n, ('<|blank_%d|>' % n).encode()) for n in range(80, 1, -1)]:
                        transformed, owned = replace_weighted(transformed, owned, old, new)
                proto = a.tokenizer.encode(transformed.decode('utf-8'), return_type='proto')
                ids.extend(piece.id + a.offset for piece in proto.pieces)
                part_weights = source_byte_weights(len(transformed), [piece.end for piece in proto.pieces], owned)
                if not part_weights:
                    pending += len(chunk.encode('utf-8'))
                else:
                    part_weights[0] += pending
                    pending = 0
                weights.extend(part_weights)
            if weights:
                weights[-1] += pending
        else:
            ids = a.encode(text)
            pieces = a.tokenizer.decode_tokens_bytes(ids)
            weights = [len(piece) for piece in pieces]
            if sum(weights) != len(data):
                raise ValueError('Native tiktoken byte lengths differ from the scoring input; no byte counts fabricated.')
        if ids and (len(ids) != len(weights) or sum(weights) != len(data)):
            raise ValueError('Native token offsets do not account for all input UTF-8 bytes.')
        decoded = a.decode_bytes(ids)
        unknowns = ids.count(a.unknown_id) if a.unknown_id is not None else 0
        return ids, weights, {'roundtrip': decoded == data, 'unknown_tokens': unknowns,
            'native_decoded_bytes': len(decoded), 'scoring_bytes': len(data),
            'native_ids_sha256': hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest(),
            'decoded_sha256': hashlib.sha256(decoded).hexdigest()}


def prepare_tokenizer(config, destination):
    expected = TOKENIZER_METADATA
    if (config['tokenizer_reference'] != expected['reference']
            or config['tokenizer_revision'] != expected['revision']
            or config['model_id'] != 'google/gemma-3-270m'):
        raise ValueError('This notebook is pinned to one Tokenizer Lab entry and the Gemma backbone.')
    destination.mkdir(parents=True, exist_ok=True)
    root = destination / 'assets'
    source_root = Path(config['tokenizer_asset_directory'])
    for relative, digest in TOKENIZER_METADATA['asset_hashes'].items():
        source = source_root / relative
        if sha256_file(source) != digest:
            raise ValueError('Embedded tokenizer asset checksum mismatch: ' + relative)
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    spec = dict(TOKENIZER_SPEC)
    spec.pop('structural_sha256', None)  # Exact asset SHA256 is checked above and by the native adapter.
    (root / 'configs').mkdir(parents=True, exist_ok=True)
    write_json(root / 'configs/registry.json', {'tokenizers': [spec]})
    adapter = load_embedded_adapter(root)
    ids = sorted(adapter.by_id)
    if len(ids) != expected['vocabulary_ids']:
        raise ValueError('Defined native ID count differs from the frozen suite manifest.')
    mapping = {native_id: dense + 1 for dense, native_id in enumerate(ids)}
    rows = len(ids) + 3
    total = 100326016 + rows * 640
    pipeline = {'spec': TOKENIZER_SPEC, 'asset_hashes': expected['asset_hashes'],
        'adapters_sha256': hashlib.sha256(LAB_ADAPTERS_SOURCE.encode()).hexdigest(),
        'legacy_sha256': hashlib.sha256(LAB_LEGACY_SOURCE.encode()).hexdigest(),
        'encoding_schema': ENCODING_SCHEMA,
        'packages': {name: importlib.metadata.version(name) for name in ('tokenizers', 'tiktoken', 'sentencepiece')}}
    info = {'reference': expected['reference'], 'revision': expected['revision'], 'registry_id': TOKENIZER_SPEC['id'],
        'tokenizers_version': importlib.metadata.version('tokenizers'),
        'tokenizer_sha256': hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest(),
        'pipeline': pipeline, 'vocabulary_ids': len(ids), 'original_id_space': max(ids) + 1,
        'unused_native_ids': max(ids) + 1 - len(ids), 'model_rows': rows, 'expected_parameters': total,
        'pad_id': 0, 'bos_id': len(ids) + 1, 'eos_id': len(ids) + 2,
        'id_mapping': 'Sorted defined native IDs -> 1..N; native holes omitted; PAD=0, BOS=N+1, EOS=N+2',
        'text_encoding_policy': 'Pinned Tokenizer Lab native adapter; no automatic BOS/EOS or chat formatting',
        'byte_accounting': 'Exact scored-input byte ownership from native offsets; overlapping offsets own bytes once. Non-reconstructible text disables BPB.',
        'normalization': 'NFC scoring copy' if expected['nfc'] else 'Frozen original input; native transformations audited by round-trip coverage',
        'scoring_text_form': 'NFC-normalized UTF-8' if expected['nfc'] else 'original frozen UTF-8 bytes',
        'reference_scope': TOKENIZER_SPEC.get('download_note', TOKENIZER_SPEC.get('native_requirement', 'Native Tokenizer Lab adapter')),
        'remote_python_executed': False}
    info['vocabulary_adaptation'] = {'backbone': 'Gemma3_270M', 'backbone_parameters': 100326016,
        'hidden_size': 640, 'native_tokenizer_ids': len(ids), 'protocol_tokens': 3,
        'embedding_shape': [rows, 640], 'embedding_and_head_tied': True,
        'embedding_parameters': rows * 640, 'total_parameters': total,
        'v4_parameters': 268100736, 'parameter_delta_from_v4': total - 268100736,
        'automatic_native_special_tokens': False, 'initialization': 'Fresh random weights; shared backbone fingerprint',
        'cache_policy': 'Separate suite schema and full pinned pipeline hash; shared source data retained'}
    write_json(destination / 'identity.json', info)
    write_json(destination / 'native_ids_in_dense_order.json', ids)
    write_json(destination / 'registry_entry.json', TOKENIZER_SPEC)
    (destination / 'tokenizer_lab_adapters.py').write_text(LAB_ADAPTERS_SOURCE)
    (destination / 'tokenizer_lab_legacy.py').write_text(LAB_LEGACY_SOURCE)
    print(f"{TOKENIZER_SPEC['id']}: {len(ids):,} native IDs; {total:,} model parameters; embedded assets verified.", flush=True)
    return SuiteTokenizer(adapter), mapping, info
