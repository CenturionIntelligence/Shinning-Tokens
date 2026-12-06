"""Single native encoding pass, coverage audit, and honest held-out metrics."""
def encode_corpus_once(raw, destination, tokenizer, mapping, identity, raw_digest):
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    details = {'schema': ENCODING_SCHEMA, 'cache_key': encoding_cache_key(identity['tokenizer_sha256'], raw_digest),
        'tokenizer_sha256': identity['tokenizer_sha256'], 'raw_manifest_sha256': raw_digest,
        'text_encoding_policy': identity['text_encoding_policy'], 'byte_accounting': identity['byte_accounting'],
        'languages': LANGUAGES, 'domains': DOMAINS, 'splits': {}, 'files': {},
        'bpb_available': True, 'bpb_unavailable_reason': None}
    for split in ('train', 'in_mix', 'wiki'):
        folder = destination / split
        folder.mkdir()
        counts = {'text_tokens': 0, 'original_bytes': 0, 'documents': 0, 'roundtrip_loss_documents': 0,
            'unknown_tokens': 0, 'unknown_documents': 0, 'zero_token_documents': 0,
            'native_decoded_bytes': 0, 'encode_passes': 1}
        last_progress = time.monotonic()
        examples = []
        with (raw / (split + '.jsonl')).open(encoding='utf-8') as source, \
                (folder / 'ids.bin').open('wb', buffering=8 * 1024**2) as ids_file, \
                (folder / 'byte_weights.bin').open('wb', buffering=8 * 1024**2) as weights_file, \
                (folder / 'documents.jsonl').open('w', encoding='utf-8') as docs_file:
            for line in source:
                doc = json.loads(line)
                data = doc['text'].encode('utf-8')
                if len(data) != doc['utf8_bytes'] or hashlib.sha256(data).hexdigest() != doc['sha256']:
                    raise ValueError('Scoring input bytes/hash differ from manifest before native encoding.')
                native, owned, audit = tokenizer.encode_accounted(doc['text'])
                ids = np.asarray([mapping[index] for index in native], dtype='<i4')
                weights = np.asarray(owned, dtype='<i4')
                if len(ids) != len(weights) or (len(ids) and int(weights.sum()) != len(data)):
                    raise ValueError('Native target/source-byte attribution differs: ' + doc['sha256'])
                ids_file.write(ids.tobytes()); weights_file.write(weights.tobytes())
                docs_file.write(json.dumps({'offset': counts['text_tokens'], 'tokens': len(ids),
                    'original_bytes': len(data), 'sha256': doc['sha256'],
                    'language_id': LANGUAGES.index(doc['language']), 'domain_id': DOMAINS.index(doc['domain']),
                    'native_coverage': audit}) + '\n')
                counts['text_tokens'] += len(ids); counts['original_bytes'] += len(data); counts['documents'] += 1
                counts['roundtrip_loss_documents'] += int(not audit['roundtrip'])
                counts['unknown_tokens'] += audit['unknown_tokens']
                counts['unknown_documents'] += int(audit['unknown_tokens'] > 0)
                counts['zero_token_documents'] += int(not ids.size)
                counts['native_decoded_bytes'] += audit['native_decoded_bytes']
                if (not audit['roundtrip'] or audit['unknown_tokens']) and len(examples) < 8:
                    examples.append({'sha256': doc['sha256'], 'language': doc['language'], **audit})
                if time.monotonic() - last_progress > 5:
                    print(f"{TOKENIZER_SPEC['id']}: encoded {split} once, {counts['documents']:,} documents", flush=True)
                    last_progress = time.monotonic()
        counts['roundtrip_document_fraction'] = 1 - counts['roundtrip_loss_documents'] / max(1, counts['documents'])
        counts['unknown_token_fraction'] = counts['unknown_tokens'] / max(1, counts['text_tokens'])
        counts['coverage_examples'] = examples
        details['splits'][split] = counts
        if counts['roundtrip_loss_documents'] or counts['unknown_tokens']:
            details['bpb_available'] = False
            details['bpb_unavailable_reason'] = 'Native unknown tokens or decoded text differs from scoring input. Training is native; valid text BPB is unavailable. Use held-out token loss and coverage.'
        for name in ('ids.bin', 'byte_weights.bin', 'documents.jsonl'):
            relative = split + '/' + name
            details['files'][relative] = sha256_file(destination / relative)
        print(f"{split}: {counts['text_tokens']:,} native targets; {counts['unknown_tokens']:,} unknown tokens; {counts['roundtrip_loss_documents']:,} non-reconstructible documents", flush=True)
    details['encoding_seconds'] = time.monotonic() - started
    write_json(destination / 'encoding.json', details)
    return details


def readable_evaluation(values, raw_bytes, sequence_length, text_tokens=None, bpb_available=True, scoring_text_form=None):
    ln, lb, dn, db, eos = [np.asarray(value) for value in values]
    if int(round(float(lb.sum()))) != raw_bytes or not np.isfinite(ln).all():
        raise ValueError('Evaluation scored-input byte attribution or finite-loss check failed.')
    def bpb(nats, count):
        return float(nats / (count * math.log(2))) if bpb_available and count > 0 else None
    languages = {language: {'bpb': bpb(ln[i], lb[i]), 'nll_nats': float(ln[i]), 'scored_input_utf8_bytes': int(lb[i])}
        for i, language in enumerate(LANGUAGES) if lb[i] > 0}
    domains = {domain: {'bpb': bpb(dn[i], db[i]), 'scored_input_utf8_bytes': int(db[i])}
        for i, domain in enumerate(DOMAINS) if db[i] > 0}
    selected = [languages[key]['bpb'] for key in LANGUAGES[:12] if key in languages]
    return {'bpb_status': 'available' if bpb_available else 'unavailable',
        'bpb_unavailable_reason': None if bpb_available else 'Native unknown tokens or lossy encoding; text BPB is not valid.',
        'scoring_text_form': scoring_text_form, 'pooled_bpb': bpb(ln.sum(), lb.sum()),
        'language_macro_bpb': float(np.mean([item['bpb'] for item in languages.values()])) if bpb_available and languages else None,
        'legacy_12_language_macro_bpb': float(np.mean(selected)) if bpb_available and selected else None,
        'mean_text_token_loss': float(ln.sum() / text_tokens) if text_tokens else None,
        'text_nll_nats': float(ln.sum()), 'text_tokens': text_tokens,
        'languages': languages, 'domains': domains, 'original_utf8_bytes': raw_bytes, 'scored_input_utf8_bytes': raw_bytes,
        'legacy_byte_field_note': 'original_utf8_bytes is the scored input byte count; normalization scope is explicit',
        'eos_nll_nats_separate': float(eos),
        'scoring': f'All native text targets once; virtual EOS excluded from text loss/BPB; fixed {sequence_length}-token chunk context'}


def evaluation_learning_value(report):
    return report['mean_text_token_loss']


def metric_label(report):
    return 'macro BPB' if report['bpb_status'] == 'available' else 'token loss (BPB UNAVAILABLE)'


def metric_value(report):
    return report['language_macro_bpb'] if report['bpb_status'] == 'available' else report['mean_text_token_loss']
