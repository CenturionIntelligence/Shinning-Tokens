"""Exclusively build one self-contained training notebook per frozen Lab entry."""
import ast,base64,gzip,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from portal_tracking import instrument_notebook  # noqa: E402
ROOT=HERE.parents[2]
BASE=HERE.parent/'gemma_270m_colab_v5e1_V4_8_1.ipynb'
OUT=HERE/'notebooks'
VERSION='V4.10.1'

def once(source,old,new):
    if source.count(old)!=1:raise ValueError(f'Expected one anchor, got {source.count(old)}: {old[:110]}')
    return source.replace(old,new,1)

def values(book):
    cell=next(c for c in book['cells'] if 'PROGRAM_SOURCE =' in ''.join(c['source']))
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(''.join(cell['source'])).body
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['PROGRAM_SOURCE','CONFIG']}

def markdown(text):
    return {'cell_type':'markdown','id':hashlib.sha256(text.encode()).hexdigest()[:8],'metadata':{},'source':text.splitlines(True)}

def registry_entries():
    entries=json.loads((HERE/'registry_snapshot.json').read_text())['tokenizers']
    custom=HERE/'custom_registry_snapshot.json'
    if custom.exists():entries+=json.loads(custom.read_text())['tokenizers']
    if len({s['id'] for s in entries})!=len(entries):raise ValueError('Duplicate registry IDs')
    return entries

def asset_files(spec):
    if spec['kind']=='local':main=ROOT/spec['file'];relative=spec['file']
    elif spec['kind']=='tiktoken':relative=spec.get('offline_file',f'artifacts/tiktoken/{spec["id"]}.json');main=ROOT/relative
    else:relative=f'.cache/assets/{spec["id"]}/{Path(spec["file"]).name}';main=ROOT/relative
    expected=spec.get('sha256',spec.get('offline_sha256'))
    if expected and hashlib.sha256(main.read_bytes()).hexdigest()!=expected:raise ValueError('Main asset mismatch: '+spec['id'])
    files={relative:main}
    if spec['kind']=='legacy_gpt2':files[str(Path(relative).parent/spec['native_spec']['merges_file'])]=main.parent/spec['native_spec']['merges_file']
    # Include auditable reference/config/license data already pinned by the Lab.
    for companion in spec.get('companions',[]):
        path=main.parent/companion['file']
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=companion['sha256']:raise ValueError('Companion mismatch: '+str(path))
            files[str(Path(relative).parent/companion['file'])]=path
    return files

def has_component(value,name):
    if isinstance(value,dict):return value.get('type')==name or any(has_component(v,name) for v in value.values())
    if isinstance(value,list):return any(has_component(v,name) for v in value)
    return False

def metadata(spec,inventory,files):
    nfc=spec.get('native_spec',{}).get('normalization')=='NFC'
    if spec['kind'] in ['huggingface','local']:
        raw=json.loads(next(iter(files.values())).read_text());nfc=has_component(raw.get('normalizer'),'NFC')
    return {'id':spec['id'],'name':spec['name'],'reference':spec.get('repo','tokenizer-lab/'+spec['id']),
        'revision':spec.get('revision',spec.get('sha256',spec.get('offline_sha256'))),
        'vocabulary_ids':inventory['vocabulary_ids'],'model_rows':inventory['vocabulary_ids']+3,
        'expected_parameters':100326016+(inventory['vocabulary_ids']+3)*640,'nfc':nfc,
        'registry_declared_ids':spec.get('vocabulary_size'),
        'native_id_holes':inventory['holes'],
        'asset_hashes':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}}

def build_source(spec,meta):
    source=values(json.loads(BASE.read_text()))['PROGRAM_SOURCE'].replace('V4.8.1',VERSION)
    helper='\n\n'.join((HERE/name).read_text() for name in ['suite_tokenizers.py','text_view.py','encoding_and_metrics.py'])
    replacements={}
    for n in ast.parse(helper).body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)):replacements[n.name]=ast.get_source_segment(helper,n)
        elif isinstance(n,ast.Assign):replacements[n.targets[0].id]=ast.get_source_segment(helper,n)
    lines=source.splitlines(True)
    for n in reversed(ast.parse(source).body):
        name=n.name if isinstance(n,(ast.FunctionDef,ast.ClassDef)) else n.targets[0].id if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) else None
        if name in ['GLM_TOKENIZER','GLMTokenizer']:lines[n.lineno-1:n.end_lineno]=[]
        elif name in replacements:lines[n.lineno-1:n.end_lineno]=[replacements.pop(name)+'\n']
    constants={'TOKENIZER_SPEC':spec,'TOKENIZER_METADATA':meta,
        'LAB_ADAPTERS_SOURCE':(HERE/'lab_adapters_snapshot.py').read_text(),
        'LAB_LEGACY_SOURCE':(HERE/'lab_legacy_snapshot.py').read_text()}
    addition='\n\n'.join([*(name+' = '+repr(value) for name,value in constants.items()),*replacements.values()])
    source=once(''.join(lines),'\ndef main():','\n\n'+addition+'\n\ndef main():')
    source=once(source,'ENCODING_SCHEMA = "v481-glm53-byte-document-encoding-1"','ENCODING_SCHEMA = "v4101-lab-native-offsets-coverage-1"')
    source=once(source,'"schema": "sequence-aware-token-cache-v9-glm53-bytes"','"schema": "sequence-aware-token-cache-v4101-lab-native-bytes"')
    source=once(source,'    tokenizer, mapping, identity = prepare_tokenizer(config, prepared / "tokenizer")','''    tokenizer, mapping, identity = prepare_tokenizer(config, prepared / "tokenizer")
    source_raw = raw
    raw, manifest, normalization = prepare_suite_text_view(shared, raw, tokenizer, identity, output)
    config["scoring_directory"] = str(raw)
    config["frozen_raw_manifest_sha256"] = sha256_file(source_raw / "manifest.json")
    config["scoring_text_form"] = identity["scoring_text_form"]''')
    start=source.index('    encoding_directory = None\n',source.index('def prepare_cached('))
    end=source.index('    for length in (1024, 2048):',start)
    source=source[:start]+'''    encoding_directory, encoding_details, encoding_reused = prepared_encoding(
        shared, raw, work, tokenizer, mapping, identity, raw_digest)
    for split, counts in encoding_details["splits"].items():
        if counts["original_bytes"] != manifest["original_bytes"][split]:
            raise ValueError("Encoded scored-input byte total differs: " + split)
    encoding_report = {"status": "available", "schema": ENCODING_SCHEMA,
        "cache_reused": encoding_reused, "encode_passes_this_run": 0 if encoding_reused else 1,
        "encoding_manifest": encoding_details}
    config["bpb_available"] = encoding_details["bpb_available"]
    config["bpb_unavailable_reason"] = encoding_details["bpb_unavailable_reason"]
    config["tokenization_coverage"] = encoding_details["splits"]
    write_json(output / "encoding_manifest.json", encoding_details)
    write_json(output / "coverage_report.json", {"bpb_available": config["bpb_available"],
        "reason": config["bpb_unavailable_reason"], "splits": encoding_details["splits"]})
    write_json(output / "encoding_preparation.json", encoding_report)
'''+source[end:]
    source=once(source,'    manifest = verify_raw(Path(config["shared_directory"]) / "raw")','''    source_raw = Path(config["shared_directory"]) / "raw"
    verify_raw(source_raw)
    if sha256_file(source_raw / "manifest.json") != config["frozen_raw_manifest_sha256"]:
        raise ValueError("Frozen original source manifest changed.")
    manifest = verify_raw(Path(config["scoring_directory"]))''')
    source=once(source,'        "actual_training_bytes": manifest["original_bytes"]["train"], "target_training_bytes": 256 * 1024**2,','''        "actual_training_bytes": manifest["original_bytes"]["train"], "target_training_bytes": 256 * 1024**2,
        "training_bytes_scope": identity["scoring_text_form"], "normalization": normalization,
        "frozen_source_training_bytes": normalization["source_raw_bytes"]["train"],''')
    source=once(source,'                    manifest["original_bytes"][split], config["sequence_length"])','''                    manifest["original_bytes"][split], config["sequence_length"],
                    text_tokens=tokenization["splits"][split]["text_tokens"],
                    bpb_available=config["bpb_available"], scoring_text_form=config["scoring_text_form"])''')
    source=once(source,'"006_LOSSLESS_TOKENIZATION":','"006_INPUT_BYTE_ATTRIBUTION":')
    source=source.replace("Initial FineWiki macro BPB={before['wiki']['language_macro_bpb']:.5f}","Initial FineWiki {metric_label(before['wiki'])}={metric_value(before['wiki']):.5f}")
    source=source.replace("FineWiki macro BPB: {before['wiki']['language_macro_bpb']:.6f} -> {after['wiki']['language_macro_bpb']:.6f}","FineWiki {metric_label(after['wiki'])}: {metric_value(before['wiki']):.6f} -> {metric_value(after['wiki']):.6f}")
    source=once(source,'"learning_status": "PASS" if after["wiki"]["language_macro_bpb"] < before["wiki"]["language_macro_bpb"] else "FAIL"','"learning_status": "PASS" if evaluation_learning_value(after["wiki"]) < evaluation_learning_value(before["wiki"]) else "FAIL"')
    source=once(source,'"primary_metric": "FineWiki mean of 16 per-language BPB values at fixed 1024-token context; lower is better"','''"primary_metric": ("FineWiki 16-language macro BPB on " + config["scoring_text_form"] if config["bpb_available"]
            else "Held-out mean native text-token loss; text BPB UNAVAILABLE"),
        "scoring_text_form": config["scoring_text_form"], "bpb_available": config["bpb_available"],
        "bpb_unavailable_reason": config["bpb_unavailable_reason"],
        "tokenization_coverage": config["tokenization_coverage"],
        "processed_scoring_input_bytes": bytes_processed, "scoring_input_bytes_per_second": bytes_processed / training_seconds''')
    source=once(source,'"byte_accounting_note": "CPU batch-prefix sums using tokenizer offset attribution; repeated passes included, not unique bytes"','"byte_accounting_note": "CPU row-prefix sums of exact scored-input byte ownership from native offsets; repeats included. Legacy original-byte fields use the explicitly labelled scoring text form. Unknown/lossy encoding disables BPB."')
    source=source.replace('GLM-5.3 tokenizer, expanded corpus','Tokenizer Lab native tokenizer, expanded corpus')
    # A tokenizer may natively emit zero text tokens for a nonempty document.
    # Preserve its document boundary and account its source bytes on virtual EOS.
    source=once(source,'if offset != expected_offset or count < 1:', 'if offset != expected_offset or count < 0:')
    source=once(source,'byte_weights = np.concatenate((weights[offset:offset + count], [0]))',
        'byte_weights = np.concatenate((weights[offset:offset + count], [doc["original_bytes"] if count == 0 else 0]))')
    source=once(source,'ids = np.memmap(directory / split / "ids.bin", mode="r", dtype="<i4")','ids = np.memmap(directory / split / "ids.bin", mode="r", dtype="<i4") if details["text_tokens"] else np.empty(0, dtype="<i4")')
    source=once(source,'weights = np.memmap(directory / split / "byte_weights.bin", mode="r", dtype="<i4")','weights = np.memmap(directory / split / "byte_weights.bin", mode="r", dtype="<i4") if details["text_tokens"] else np.empty(0, dtype="<i4")')
    ast.parse(source)
    return source

def intro(meta,spec):
    return f'''# {VERSION} — {meta['name']} (`{spec['id']}`)

One **20-minute / 1,200-second** Gemma training run on **one TPU v5e-1**.
Upload only this notebook and run top to bottom. Its tokenizer assets and
Tokenizer Lab adapter snapshot are embedded and verified before use.

| Item | Value |
|---|---:|
| Defined native tokenizer IDs | **{meta['vocabulary_ids']:,}** |
| Omitted native ID holes | {meta['native_id_holes']:,} |
| Tied embedding/output table | **{meta['model_rows']:,} × 640** |
| Transformer/norm parameters | **100,326,016** |
| Total parameters | **{meta['expected_parameters']:,}** |
| Initial batches | **3 × 1,024 / 1 × 2,048** |
| Discovery | After **1,000 successful updates**, earlier on recoverable memory failure |
| Training budget | **1,200 seconds**, including discovery/its compilation |
| Scored input | {'NFC-normalized copy of the frozen source' if meta['nfc'] else 'Frozen original UTF-8 source'} |

Keep the same Gemma transformer, optimizer, initialization fingerprint,
256 MiB frozen source corpus, holdouts and 3M-short/1M-long token cycle.
Discovery uses 16-update windows, +1 candidates, 85% memory admission,
2% useful-throughput acceptance and cap32; lock once without rechecking.
No checkpoint restoration or hidden restart.

Use **this exact registry entry**, its native special-token policy and pinned
adapter. No automatic native BOS/EOS or chat formatting. The model remains
Gemma with a resized tied vocabulary table. No pretrained weights are loaded.
Registered aliases share the relevant tokenizer identity; this notebook covers
one registry ID. Asset origin/reference: `{meta['reference']}` at
`{meta['revision']}`. Registry declarations and legacy wrapper limitations are
saved in `tokenizer/registry_entry.json` and `tokenizer_identity.json`.

Native text is encoded **once**, then packed at 1,024 and 2,048. Source-byte
ownership uses native offsets, so UTF-8 fragments and repeated offsets are
counted once. Unknown IDs are remapped away from protocol padding and remain
real training targets. No characters/documents are silently dropped or replaced
in the source corpus. A native zero-token document retains its protocol EOS.

**BPB is available only if all encoded inputs reconstruct exactly and contain
no unknown tokens.** Otherwise train natively and report **BPB UNAVAILABLE**,
held-out text-token loss, unknown-token rates and reconstruction coverage.
This follows the user's explicit choice. Per-tokenizer NFC normalization is
retained where declared, on a separate copy with original provenance, byte
counts and collision checks. NFC BPB uses normalized bytes and differs in text
basis from original-byte BPB. Native lossy transforms are never presented as
lossless text BPB. Token loss/tokens per second are tokenizer-dependent units.

Keep all established memory and profiling reports: matrix-unit utilization,
memory-bandwidth utilization, host/device idle time and operation timings.
Unavailable hardware counters remain labelled unavailable; compiler estimates
stay separate. BF16 compute, FP32 master weights, AdamW0.0003, warmup5,
clip1.0, decay0.01 and seed42 are unchanged. HF_TOKEN remains for corpus access.

Authoring validation uses **static and CPU tokenizer/data checks only**.
No accelerator initialization, TPU/device tests or model training were run.
'''

def build_notebook(spec,meta,files):
    nb=json.loads(BASE.read_text());data=values(nb);source=build_source(spec,meta);cfg=data['CONFIG']
    cfg.update(version=VERSION,experiment='GEM-COLAB-'+VERSION+'-'+spec['id'],requirement_prefix=VERSION+'-'+spec['id'],
        implementation_revision='V4.10.1-all-lab-native-coverage-1',tokenizer_reference=meta['reference'],
        tokenizer_revision=meta['revision'],tokenizer_registry_id=spec['id'])
    filename='gemma_270m_colab_v5e1_V4_10_1__'+spec['id']+'.ipynb'
    nb['metadata']['colab']['name']=filename
    for cell in nb['cells']:
        text=''.join(cell['source'])
        if 'PROGRAM_SOURCE =' in text:
            tail=text[text.index('CONFIG["tokenizer_reference"]'):]
            tail=once(tail,"CONFIG[\"tokenizer_revision\"] = 'ba32f8c19c8738e2c57c71798c601d477a7bf844'",'CONFIG["tokenizer_revision"] = '+repr(meta['revision']))
            tail=once(tail,'"V3-tokenizers" / "glm53"','"V3-tokenizers" / '+repr(spec['id']))
            tail=tail.replace('V4_8_1','V4_10_1__'+spec['id']).replace('V4.8.1',VERSION)
            bundle={name:base64.b64encode(gzip.compress(path.read_bytes(),compresslevel=6,mtime=0)).decode() for name,path in files.items()}
            extraction='''
import base64, gzip
TOKENIZER_ASSET_ROOT = WORK / "embedded-tokenizer"
for relative, compressed in EMBEDDED_TOKENIZER_ASSETS.items():
    destination = TOKENIZER_ASSET_ROOT / relative
    raw = gzip.decompress(base64.b64decode(compressed))
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_ASSET_HASHES[relative]:
        raise ValueError("Embedded tokenizer checksum differs: " + relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != TOKENIZER_ASSET_HASHES[relative]:
            raise ValueError("Existing tokenizer asset differs; file preserved.")
    else:
        with destination.open("xb") as stream:
            stream.write(raw)
CONFIG["tokenizer_asset_directory"] = str(TOKENIZER_ASSET_ROOT)
del EMBEDDED_TOKENIZER_ASSETS, raw, compressed
'''
            text='PROGRAM_SOURCE = '+repr(source)+'\nCONFIG = '+repr(cfg)+'\nEMBEDDED_TOKENIZER_ASSETS = '+repr(bundle)+'\nTOKENIZER_ASSET_HASHES = '+repr(meta['asset_hashes'])+'\n'+extraction+tail
        else:
            text=text.replace('Path("/content/drive/MyDrive/ShiningGem/colab-v5e1/V4.8.1")',f'Path("/content/drive/MyDrive/ShiningGem/colab-v5e1/{VERSION}__{spec["id"]}")')
            text=text.replace('V4.8.1',VERSION).replace('gemma_colab_pilot_V4_8_1','gemma_colab_pilot_V4_10_1__'+spec['id'])
        cell['source']=text.splitlines(True)
        if cell['cell_type']=='code':ast.parse(text);cell.update(outputs=[],execution_count=None)
    nb['cells'][0]=markdown(intro(meta,spec))
    nb['cells'][1]=markdown('''## Engineering contract
Preserve the established model, optimizer, package pins, data recipe, budget,
discovery policy and hardware measurements. One registry entry per notebook;
embedded exact assets, dense mapping of defined IDs, separate PAD/BOS/EOS and
shared backbone initialization check. Unknown/lossy native encoding trains as
requested and disables BPB instead of inventing valid source-text probabilities.
Native targets encode once and both contexts pack sequentially. No accelerator
tests during authoring; no checkpoint restoration or hidden retry.
''')
    nb['cells'][4]=markdown('## 2. Embedded tokenizer and corpus access\nThe tokenizer assets are embedded; no tokenizer download or remote Python is needed. HF_TOKEN is for corpus sources, including Stack-smol. No pretrained weights or chat template.\n')
    auth=''.join(nb['cells'][5]['source']);auth=once(auth,'TOKENIZER_REFERENCE = "zai-org/GLM-5.3"','TOKENIZER_REFERENCE = '+repr(meta['reference']))
    auth=auth.replace('the official GLM-5.3 tokenizer is public','the tokenizer snapshot is embedded')
    nb['cells'][5]['source']=auth.splitlines(True)
    nb['cells'][8]=markdown('## 4. Preserve source data; encode natively once and pack both contexts\nReuse frozen corpus/holdouts. Retain declared NFC on a separate provenance-preserving copy where required. Count native unknowns, exact round-trip coverage and input bytes; disable BPB on any unknown/lossy text while retaining native training. Pack1,024 and2,048 sequentially.\n')
    display=''.join(nb['cells'][13]['source'])
    display=display.replace('("Attributed original bytes/s", fmt(result["original_bytes_per_second_attributed"], 1))','("Scored input bytes/s", fmt(result["scoring_input_bytes_per_second"], 1))')
    display=display.replace('f\'{result["initial_eval"]["wiki"]["language_macro_bpb"]:.6f} → {result["final_eval"]["wiki"]["language_macro_bpb"]:.6f}\'', 'fmt(result["initial_eval"]["wiki"]["language_macro_bpb"],6) + " → " + fmt(result["final_eval"]["wiki"]["language_macro_bpb"],6)')
    display=display.replace('f\'{result["initial_eval"]["in_mix"]["pooled_bpb"]:.6f} → {result["final_eval"]["in_mix"]["pooled_bpb"]:.6f}\'', 'fmt(result["initial_eval"]["in_mix"]["pooled_bpb"],6) + " → " + fmt(result["final_eval"]["in_mix"]["pooled_bpb"],6)')
    display=once(display,"    language_rows.append(f'| {language} | {initial:.6f} | {final[\"bpb\"]:.6f} | {final[\"bpb\"] - initial:+.6f} |')",'''    change = final["bpb"] - initial if final["bpb"] is not None and initial is not None else None
    language_rows.append(f'| {language} | {fmt(initial,6)} | {fmt(final["bpb"],6)} | {fmt(change,6)} |')''')
    display+='\nprint("Scoring text form:", result["scoring_text_form"])\nprint("BPB:", "AVAILABLE" if result["bpb_available"] else "UNAVAILABLE: " + str(result["bpb_unavailable_reason"]))\nshow([("Initial → final held-out text-token loss", fmt(result["initial_eval"]["wiki"]["mean_text_token_loss"],6) + " → " + fmt(result["final_eval"]["wiki"]["mean_text_token_loss"],6))])\nprint("Native coverage:", json.dumps(result["tokenization_coverage"],indent=2))\n'
    nb['cells'][13]['source']=display.splitlines(True)
    original_data=''.join(nb['cells'][16]['source']);original_data=original_data[:original_data.index('\nV4.10.1 retains the frozen raw corpus')]
    original_data=original_data.replace('BPB excludes virtual EOS and divides original-text negative log likelihood by\noriginal UTF-8 bytes ×ln(2).','BPB excludes virtual EOS and is reported only when native text is reconstructible without unknown tokens. Its denominator uses the explicitly labelled original/NFC scoring input bytes ×ln(2); otherwise BPB is unavailable and held-out native token loss is reported.')
    nb['cells'][16]=markdown(original_data+'\nThis suite retains the frozen source recipe. No alternate corpus is substituted for old/limited tokenizers. Native unknown targets remain real training IDs, distinct from protocol padding. Coverage and scoring-form metadata accompany every result.\n')
    nb=instrument_notebook(nb)
    for cell in nb['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
    return filename,nb,source


def main():
    if OUT.exists() or (HERE/'suite_manifest.json').exists():raise FileExistsError('Preserve delivered suite; use a new revision')
    inventory={x['id']:x for x in json.loads((HERE/'inventory_snapshot.json').read_text())}
    entries=registry_entries()
    OUT.mkdir();(HERE/'runners').mkdir()
    records=[]
    for spec in entries:
        row=inventory[spec['id']]
        if 'error' in row:raise ValueError(row)
        files=asset_files(spec);meta=metadata(spec,row,files)
        filename,nb,source=build_notebook(spec,meta,files)
        target=OUT/filename
        with target.open('x') as f:json.dump(nb,f,ensure_ascii=False,indent=1);f.write('\n')
        with (HERE/'runners'/(spec['id']+'.py')).open('x') as f:f.write(source)
        records.append({'registry_id':spec['id'],'name':spec['name'],'kind':spec['kind'],'notebook':filename,
            'notebook_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'runner_sha256':hashlib.sha256(source.encode()).hexdigest(),
            **meta,'bytes':target.stat().st_size})
        print(spec['id'],meta['vocabulary_ids'],meta['expected_parameters'],target.stat().st_size,flush=True)
    manifest={'version':VERSION,'registry_sha256':hashlib.sha256((HERE/'registry_snapshot.json').read_bytes()).hexdigest(),
        'base_notebook':BASE.name,'base_sha256':hashlib.sha256(BASE.read_bytes()).hexdigest(),
        'count':len(records),'device_tests_executed':False,'training_seconds':1200,'discovery_start_after_updates':1000,
        'unknown_policy':'Train natively; BPB unavailable for unknown/lossy encoding, report text-token loss and coverage',
        'portal_reporting':'Managed runner API cells embedded; a run reports with CENTURION_RUN_TOKEN exported by the launch',
        'notebooks':records}
    with (HERE/'suite_manifest.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2);f.write('\n')
    lines=[f'# {VERSION}: {len(records)} separate Tokenizer Lab notebooks','',
        'Upload one notebook to Colab, select TPU v5e-1 and run top to bottom. Every notebook embeds its exact tokenizer assets; only that notebook is needed.',
        '', '**Each run:**1200 seconds; initial3 ×1024 /1 ×2048; discovery after1000 successful updates (earlier on recoverable memory failure);3M/1M context cycle; same Gemma backbone/optimizer/measurements. No checkpoint restoration.',
        '', '**Metrics:** original-byte scoring, or declared NFC-normalized input. If native unknowns or lossy text occur, train natively and mark BPB unavailable; use held-out native token loss and coverage. Token losses/token rates use different units across tokenizers.',
        '', '**Snapshot scope:** one notebook per registry ID, including controls and legacy adapters. Model aliases listed under one entry are not duplicate tokenizers. Exact assets/native adapter settings are embedded. Legacy ports retain their declared wrapper-parity limits; the reconstructed Gemma parent control retains its recorded provenance.',
        '', '| Registry ID / notebook | Tokenizer | Defined IDs | Model parameters | Input normalization |', '|---|---|---:|---:|---|']
    for row in records:
        lines.append(f"| [{row['registry_id']}](notebooks/{row['notebook']}) | {row['name']} | {row['vocabulary_ids']:,} | {row['expected_parameters']:,} | {'NFC copy' if row['nfc'] else 'original source'} |")
    lines+=['','**Hardware reports retained:** training memory/capacity, matrix-unit utilization, HBM bandwidth, host/device idle time and operation timings. Missing actual counters stay unavailable; estimates are separate.','', 'Authoring checks are static and CPU-only. No training or accelerator initialization. See verification_report.json for measured validation results.']
    with (HERE/'INDEX.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print('CREATED',len(records),'notebooks',sum(r['bytes'] for r in records),'bytes',flush=True)

if __name__=='__main__':main()
