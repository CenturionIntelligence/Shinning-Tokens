"""Validate generated notebooks and execute only their CPU asset/config cell."""
import ast,base64,gc,gzip,hashlib,importlib.util,json,shutil,sys,tempfile
from pathlib import Path
import nbformat
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('suite_builder_static',HERE/'build_suite.py');B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
manifest=json.loads((HERE/'suite_manifest.json').read_text());cpu=json.loads((HERE/'verification_report.json').read_text())
assert cpu['status']=='PASS' and len(cpu['tokenizers'])==manifest['count']==54
assert {r['registry_id'] for r in manifest['notebooks']}=={s['id'] for s in B.registry_entries()}
assert {r['registry_id'] for r in cpu['tokenizers']}=={r['registry_id'] for r in manifest['notebooks']}
base_book=json.loads(B.BASE.read_text());base=B.values(base_book)
def setup_literals(book):
    result={}
    for c in book['cells']:
        if c['cell_type']!='code':continue
        for n in ast.parse(''.join(c['source'])).body:
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['REQUIREMENTS_INPUT','RESOLVED_DEPENDENCY_LOCK']:
                result[n.targets[0].id]=ast.literal_eval(n.value)
    return result
base_pins=setup_literals(base_book)
for row in manifest['notebooks']:
    target=HERE/'notebooks'/row['notebook'];book=json.loads(target.read_text());nbformat.validate(nbformat.from_dict(book))
    assert hashlib.sha256(target.read_bytes()).hexdigest()==row['notebook_sha256']
    assert len(book['cells'])==len(base_book['cells'])
    assert book['metadata']['colab']['name']==target.name
    for cell in book['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']));assert cell['outputs']==[] and cell['execution_count'] is None
    vals=B.values(book);runner=(HERE/'runners'/(row['registry_id']+'.py')).read_text()
    assert vals['PROGRAM_SOURCE']==runner
    assert hashlib.sha256(runner.encode()).hexdigest()==row['runner_sha256']
    assert setup_literals(book)==base_pins
    preserved={k:v for k,v in base['CONFIG'].items() if k not in ['version','experiment','requirement_prefix','implementation_revision','tokenizer_reference','tokenizer_revision']}
    assert all(vals['CONFIG'][k]==v for k,v in preserved.items())
    assert vals['CONFIG']['tokenizer_registry_id']==row['registry_id']
    # Asset/config cell writes only verified data and source; it never runs the runner.
    with tempfile.TemporaryDirectory(prefix='suite-notebook-static-') as temp:
        root=Path(temp);work=root/'work';work.mkdir();output=root/'output';output.mkdir()
        namespace={'WORK':work,'OUTPUT':output,'hashlib':hashlib,'json':json,'shutil':shutil,
            'TOKENIZER_REFERENCE':row['reference'],'NOTEBOOK_START_MONOTONIC':0.,'SETUP_SECONDS':0.}
        code=next(''.join(c['source']) for c in book['cells'] if 'PROGRAM_SOURCE =' in ''.join(c['source']))
        exec(compile(code,target.name+':asset-config-cell','exec'),namespace)
        assert namespace['PROGRAM_PATH'].read_text()==runner
        assert namespace['CONFIG']['tokenizer_revision']==row['revision']
        asset_root=Path(namespace['CONFIG']['tokenizer_asset_directory'])
        for relative,digest in row['asset_hashes'].items():assert hashlib.sha256((asset_root/relative).read_bytes()).hexdigest()==digest
        assert namespace['CONFIG']['tokenizer_reference']==row['reference']
        assert json.loads((work/'config.json').read_text())['tokenizer_registry_id']==row['registry_id']
    # None-valued BPB must display as UNAVAILABLE, without formatting exceptions.
    display_source=''.join(book['cells'][13]['source']);tree=ast.parse(display_source)
    def fmt(value,digits=3):return f'{value:,.{digits}f}' if isinstance(value,(int,float)) else 'UNAVAILABLE'
    stub={'initial_eval':{'wiki':{'language_macro_bpb':None,'languages':{'eng_Latn':{'bpb':None}}},'in_mix':{'pooled_bpb':None}},
          'final_eval':{'wiki':{'language_macro_bpb':None,'languages':{'eng_Latn':{'bpb':None}}},'in_mix':{'pooled_bpb':None}}}
    for node in ast.walk(tree):
        if isinstance(node,ast.Tuple) and len(node.elts)==2 and isinstance(node.elts[0],ast.Constant) and isinstance(node.elts[0].value,str) and node.elts[0].value in ['Initial → final FineWiki macro BPB','Initial → final in-mixture pooled BPB']:
            value=eval(compile(ast.Expression(node.elts[1]),'<bpb-ui-check>','eval'),{'fmt':fmt,'result':stub})
            assert value=='UNAVAILABLE → UNAVAILABLE'
    start=display_source.index('language_rows = []');end=display_source.index('print("Historical comparison:',start)
    captures=[]
    exec(display_source[start:end],{'result':stub,'fmt':fmt,'display':captures.append,'Markdown':lambda x:x})
    assert captures and 'UNAVAILABLE' in captures[0]
    del book,vals,runner;gc.collect()
    print('PASS',row['registry_id'],'schema, pins, source, embedded extraction, BPB display',flush=True)
assert 'jax' not in sys.modules
cpu['generated_notebook_validation']={'status':'PASS','count':54,'nbformat_schema':True,'all_code_cells_parse':True,'all_outputs_cleared':True,'embedded_asset_extraction_executed_on_cpu':True,'embedded_asset_hashes_verified':True,'runner_embedded_source_matches':True,'package_pins_and_training_config_preserved':True,'bpb_unavailable_display_executed':True,'accelerator_initialized':False}
(HERE/'verification_report.json').write_text(json.dumps(cpu,indent=2)+'\n')
print('ALL 54 GENERATED NOTEBOOKS PASS; no JAX imported, device tests or training')
