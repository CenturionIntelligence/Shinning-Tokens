"""CPU/static verification of every snapshot; never import JAX or train models."""
import ast,gc,hashlib,importlib.util,json,math,sys,tempfile,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'src'))
# Use the already-installed protobuf runtime for SentencePiece proto offsets.
# This adds an import path; it imports no accelerator library.
extra=Path('/private/tmp/gemma-v37-checks/lib/python3.12/site-packages')
if extra.exists():sys.path.append(str(extra))
from tokenizer_lab.adapters import load_adapter
import numpy as np

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
B=load(HERE/'build_suite.py','suite_builder')
BASE_VALUES=B.values(json.loads(B.BASE.read_text()))
INVENTORY={x['id']:x for x in json.loads((HERE/'inventory_snapshot.json').read_text())}
SAMPLES=['Hello world!','日本語 Русский العربية हिन्दी Igbo Ị bụ mmadụ.','e\u0301 and café','  leading  trailing \n\tend  ',
    '👩🏽\u200d💻 😀 𓀀','\x0b',''.join(chr(i) for i in range(256)),
    'literal [BOS] [gMASK] <|user|> sop <|endoftext|>','literal ▁ and <0x41> <n> <|blank_2|>',
    'fn main() { println!("Hello"); }\n','漢字😀'*700,'a'*25001]

def named(src):return {n.name:ast.dump(n) for n in ast.parse(src).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
BASE_NAMED=named(BASE_VALUES['PROGRAM_SOURCE'].replace('V4.8.1',B.VERSION))
INVARIANTS=['BatchDiscovery','delayed_train','memory_discovery_fallback','verify_surviving_state','make_model','make_optimizer','token_losses','make_training_functions','make_evaluator','record_diagnostic_profile','context_phase','tokens_to_boundary','row_prefix_counts','row_training_arrays','recipe','protocol_fingerprint','pack_chunks','training_specification_matches']

def verify_one(spec):
    begun=time.monotonic();files=B.asset_files(spec);meta=B.metadata(spec,INVENTORY[spec['id']],files)
    source=B.build_source(spec,meta);current=named(source)
    for name in INVARIANTS:assert current[name]==BASE_NAMED[name],name
    with tempfile.TemporaryDirectory(prefix='suite-'+spec['id']+'-') as folder:
        root=Path(folder);module_path=root/'runner.py';module_path.write_text(source)
        m=load(module_path,'suite_run_'+spec['id']);asset_root=root/'inputs'
        for relative,path in files.items():
            destination=asset_root/relative;destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(path.read_bytes())
        cfg=dict(BASE_VALUES['CONFIG'],version=B.VERSION,tokenizer_reference=meta['reference'],tokenizer_revision=meta['revision'],tokenizer_asset_directory=str(asset_root))
        tok,mapping,identity=m.prepare_tokenizer(cfg,root/'standalone-tokenizer')
        ref=load_adapter(spec['id'],download=False)
        assert sorted(mapping)==sorted(ref.by_id) and len(mapping)==meta['vocabulary_ids']
        assert set(mapping.values())==set(range(1,len(mapping)+1)) and 0 not in mapping.values()
        assert identity['expected_parameters']==100326016+(len(mapping)+3)*640
        assert identity['vocabulary_adaptation']['embedding_and_head_tied'] is True
        seen_unknown=seen_loss=0
        for original in SAMPLES:
            text=tok.normalize(original);ids,weights,audit=tok.encode_accounted(text)
            assert ids==ref.encode(text),('id_parity',spec['id'],repr(text[:40]))
            assert audit['roundtrip']==(ref.decode_bytes(ids)==text.encode())
            assert audit['unknown_tokens']==(ids.count(ref.unknown_id) if ref.unknown_id is not None else 0)
            assert len(ids)==len(weights) and (not ids or sum(weights)==len(text.encode()))
            seen_unknown+=audit['unknown_tokens'];seen_loss+=int(not audit['roundtrip'])
        # Full prepare path with an immutable local raw/source-lock fixture.
        work=root/'work';work.mkdir();output=root/'outputs'/('V4.10.1__'+spec['id'])/'run';output.mkdir(parents=True)
        shared=output.parent.parent/'V3-shared'/m.protocol_fingerprint()[:16];raw=shared/'raw';raw.mkdir(parents=True)
        rows={}
        for split in ['train','in_mix','wiki']:
            docs=[]
            for i,language in enumerate(m.LANGUAGES):
                text=split+' '+str(i)+' '+SAMPLES[i%len(SAMPLES)]
                data=text.encode();docs.append({'text':text,'sha256':hashlib.sha256(data).hexdigest(),'utf8_bytes':len(data),'language':language,'domain':m.DOMAINS[i%len(m.DOMAINS)],'source':'synthetic-cpu-fixture','source_group':split+str(i),'source_byte_start':0,'source_byte_end':len(data),'original_document_sha256':'fixture'})
            # Exercise a native empty output explicitly, without changing source.
            if spec['id']=='bloom':
                data=b'\x0b';docs.append({'text':'\x0b','sha256':hashlib.sha256(data).hexdigest(),'utf8_bytes':1,'language':m.LANGUAGES[0],'domain':m.DOMAINS[0]})
            rows[split]=docs;(raw/(split+'.jsonl')).write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in docs))
        manifest={'recipe_sha256':m.protocol_fingerprint(),'document_counts':{s:len(d) for s,d in rows.items()},'original_bytes':{s:sum(d['utf8_bytes'] for d in docs) for s,docs in rows.items()},'source_revisions':{repo:'fixture' for repo in m.SOURCE_REPOS},'cross_split_source_groups':0,'files':{s+'.jsonl':m.sha256_file(raw/(s+'.jsonl')) for s in rows}}
        m.write_json(raw/'manifest.json',manifest);m.write_json(shared/'source-lock.json',manifest['source_revisions'])
        original_hash=m.sha256_file(raw/'manifest.json');original_files={p.name:m.sha256_file(p) for p in raw.iterdir()}
        m.immutable_sources=lambda ignored:manifest['source_revisions']
        m.prepare_cached(cfg,work,output)
        config=m.read_json(work/'prepared/resolved_config.json');coverage=m.read_json(output/'coverage_report.json')
        assert original_files=={p.name:m.sha256_file(p) for p in raw.iterdir()}
        assert config['frozen_raw_manifest_sha256']==original_hash
        assert coverage['bpb_available']==all(x['roundtrip_loss_documents']==0 and x['unknown_tokens']==0 for x in coverage['splits'].values())
        if spec['id']=='glm_original_zh':assert coverage['bpb_available'] is False and coverage['splits']['train']['unknown_tokens']>0
        if spec['id']=='bloom':assert coverage['splits']['train']['zero_token_documents']>=1
        scored=m.read_json(work/'prepared/manifest.json')
        for length,splits in [(1024,['train','in_mix','wiki']),(2048,['train'])]:
            metadata=m.read_json(work/'prepared'/str(length)/'tokenization.json')
            for split in splits:
                with np.load(work/'prepared'/str(length)/(split+'.npz'),allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
                m.validate_sequence_arrays(arrays,length,split)
                assert int(arrays['byte_weights'].sum())==scored['original_bytes'][split]
                assert int(arrays['text_mask'].sum())==coverage['splits'][split]['text_tokens']
                assert int(arrays['mask'].sum())==coverage['splits'][split]['text_tokens']+len(rows[split])
                assert metadata['splits'][split]['targets_preserved'] and metadata['splits'][split]['context_preserved']
        # Cached second preparation must preserve coverage and encode zero new passes.
        work2=root/'work2';work2.mkdir();output2=output.parent/'run2';output2.mkdir()
        m.prepare_cached(cfg,work2,output2)
        assert m.read_json(output2/'encoding_preparation.json')['encode_passes_this_run']==0
        assert m.read_json(output2/'coverage_report.json')==coverage
        # Numerically verify BPB gating and native loss, including unknown-mode JSON.
        ln=np.zeros(len(m.LANGUAGES));lb=np.zeros_like(ln);ln[0]=10*math.log(2);lb[0]=3
        dn=np.zeros(len(m.DOMAINS));db=np.zeros_like(dn);dn[0]=ln[0];db[0]=3
        for enabled in [True,False]:
            evaluation=m.readable_evaluation((ln,lb,dn,db,np.asarray(0.)),3,1024,text_tokens=2,bpb_available=enabled,scoring_text_form=identity['scoring_text_form'])
            assert math.isclose(evaluation['mean_text_token_loss'],5*math.log(2))
            assert math.isclose(evaluation['pooled_bpb'],10/3) if enabled else evaluation['pooled_bpb'] is None
            assert math.isclose(m.metric_value(evaluation),10/3 if enabled else 5*math.log(2))
            if not enabled:assert all(v['bpb'] is None for v in evaluation['languages'].values()) and evaluation['language_macro_bpb'] is None and evaluation['legacy_12_language_macro_bpb'] is None
            json.dumps(evaluation,allow_nan=False)
        result={'registry_id':spec['id'],'status':'PASS','native_ids':len(mapping),'model_parameters':identity['expected_parameters'],'native_id_parity_samples':len(SAMPLES),'smoke_unknown_tokens':seen_unknown,'smoke_nonreconstructible_texts':seen_loss,'fixture_bpb_available':coverage['bpb_available'],'nfc':meta['nfc'],'packings_verified':4,'encode_once_and_cache_reuse':True,'original_source_unchanged':True,'seconds':time.monotonic()-begun}
        del tok,ref,m;gc.collect()
    return result

def main():
    entries=B.registry_entries();report={'version':B.VERSION,'status':'PASS','device_tests_executed':False,'jax_imported':False,'model_training_executed':False,'tokenizers':[]}
    selected=set(sys.argv[1:])
    for spec in entries:
        if selected and spec['id'] not in selected:continue
        try:
            row=verify_one(spec);report['tokenizers'].append(row);print('PASS',spec['id'],row['native_ids'],'BPB',row['fixture_bpb_available'],flush=True)
        except Exception:
            report['status']='FAIL';report['tokenizers'].append({'registry_id':spec['id'],'status':'FAIL','traceback':traceback.format_exc()});print('FAIL',spec['id'],traceback.format_exc(),flush=True)
    assert 'jax' not in sys.modules
    destination=HERE/('verification_report.json' if not selected else 'verification_subset.json')
    destination.write_text(json.dumps(report,indent=2)+'\n')
    if report['status']!='PASS':sys.exit(1)

if __name__=='__main__':main()
