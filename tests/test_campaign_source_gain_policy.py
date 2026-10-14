"""CPU controller fixtures; no model/backend execution or runtime admission."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
from orchestrate.campaign import merge, source_gain_policy as policy
from orchestrate.campaign import source_gain_review as reviews
from orchestrate.gate_registry import capability
from enginetailor.models.minicpm import bench_dspark_pair as bench, gate_dspark_gain as gate
from enginetailor.models.minicpm import bench_dspark
from enginetailor.models.minicpm import dspark_contract
from enginetailor.models.minicpm.contract import canonical_hash
from test_minicpm_dspark_pair import fixture, BASE, CANDIDATE

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def setup(tmp_path, monkeypatch, ratio=.999):
    reference = Path('/Users/haiyan-mini/Agent4Kernel/EngineTailor/campaigns/minicpm5-m4-dspark-24h/reference/oracle.json')
    # Real immutable corpus bytes, read CPU-only. Installed backend is not imported.
    monkeypatch.setattr(dspark_contract, 'REFERENCE_PATH', reference)
    cases = json.loads(reference.read_bytes())['cases']
    original = json.loads((reference.parent.parent/'original-output/original.json').read_bytes())['answers']
    originals = {r['id']: r for r in original}
    arms = fixture(ratio)
    for arm in arms:
        for index, row in enumerate(arm['rows']):
            row.update({k: cases[index % 16][k] for k in ('id','category','language')})
            row.update(reviews.payload(originals[row['id']]))
            row['output_sha256']=canonical_hash(reviews.payload(row))
            row['tpot_ms']=(row['latency_ms']-row['ttft_ms'])/(len(row['token_ids'])-1)
        arm['summary'] = bench.summarize(arm['rows'][16:])
    paired = bench.decide(arms, BASE, CANDIDATE, cases)
    paired.update(reference_sha256=dspark_contract.REFERENCE_SHA256,
                  original_sha256=dspark_contract.ORIGINAL_SHA256,
                  benchmark_sha256=sha(Path(bench.__file__)),
                  base_runtime_bindings=arms[0]['runtime_bindings'],candidate_runtime_bindings=arms[1]['runtime_bindings'])
    records = [dict(source_commit=CANDIDATE,base_commit=BASE, trusted_gate_sha256=sha(Path(gate.__file__)),
        corrupt=False,passed=True,control_passed=False,default_on=False,default_on_admission=False,
        quality={'passed':True},source_pair=paired),
        dict(source_commit=CANDIDATE,base_commit=BASE,trusted_gate_sha256=sha(Path(gate.__file__)),
        corrupt=True,passed=False,control_passed=True,default_on=False,default_on_admission=False,
        quality={'control_passed':True},source_pair=None)]
    directory=tmp_path/'campaigns/sample/independent';directory.mkdir(parents=True)
    contract=tmp_path/'contract.json';contract.write_text(json.dumps({'source':'tasks/sample.md','acceptance':{'gate_module':'enginetailor.models.minicpm.gate_dspark_gain'}}))
    task={'candidate_commit':CANDIDATE,'base_commit':BASE,'worktree':str(tmp_path),
          'task_material':{'contract_snapshot':str(contract)},'integration_policy':'automated',
          'verify':{'green':True,'candidate_commit':CANDIDATE}}
    summary={'present':True,'task_done':True,'verdict':'ENABLE','gate':'PASS','default_on':False,
        'strategic_merge':False,'win_bar_met':True,'has_regression':False,'metric_level':'L2',
        'metric_delta':{'before':100.,'after':100.*ratio,'direction':'lower'}}
    # Material fixtures mock only immutable TASK validation; raw receipt and
    # all complete pair rows are actually hashed/validated/recomputed.
    monkeypatch.setattr(policy.commit_pin,'validate_task_material',lambda _: (True,''))
    monkeypatch.setattr(merge,'REPO',tmp_path)
    subprocess.run(['git','init','-b','main',str(tmp_path)],check=True,capture_output=True)
    subprocess.run(['git','-C',str(tmp_path),'config','user.email','fixture@example.invalid'],check=True)
    subprocess.run(['git','-C',str(tmp_path),'config','user.name','CPU Fixture'],check=True)
    worker_dir=tmp_path/'runs/sample/evidence';worker_dir.mkdir(parents=True)
    worker_path=worker_dir/'source-pair-review.json';worker_raw=worker_dir/'source-pair.json'
    header={'schema_version':1,'reviewer':'CPU Fixture','base_commit':BASE,'candidate_commit':CANDIDATE,
        'original_sha256':dspark_contract.ORIGINAL_SHA256,'reference_sha256':dspark_contract.REFERENCE_SHA256}
    primary=copy.deepcopy(paired)
    worker_rows=[r for a in primary['arms'] for r in a['rows']]
    unique={reviews.review_key(r):r for r in worker_rows}
    worker_review={**header,'payload_reviews':[{'review_key':key,'id':r['id'],'source_commit':r['source_commit'],
        'output':reviews.payload(r),'original':reviews.payload(originals[r['id']]),
        'verdict':'identical','reason':'Complete original and source answer unchanged.','reviewer':'CPU Fixture'}
        for key,r in unique.items()], 'occurrences':[reviews.occurrence(r) for r in worker_rows]}
    ledger={**header,'payload_reviews':[]}
    comparisons=[]
    for protocol,name in (('normal-eos','comparison-normal'),('fixed64','comparison-fixed64')):
        data={**primary['identity'],'status':'completed','source_commit':CANDIDATE,'repeats':5,
            'protocol':'fixed64 diagnostic' if protocol=='fixed64' else 'normal EOS max256',
            'original_sha256':dspark_contract.ORIGINAL_SHA256,'reference_sha256':dspark_contract.REFERENCE_SHA256,
            'benchmark_sha256':sha(Path(bench_dspark.__file__)),'speed_admission':False,'arms':[],'rows':[]}
        full=[]
        for source_arm in primary['arms']:
            mode='off' if source_arm['role']=='base' else 'on'
            arm={'repeat':source_arm['repeat'],'mode':mode,'preparation_peak_upper_bound_bytes':1000,
                 'peak_memory_bytes':800,'lifecycle_peak_upper_bound_bytes':1000,'warmup':[]}
            for source_row in source_arm['rows']:
                row=copy.deepcopy(source_row);row.update(role=mode,mode=mode,source_commit=CANDIDATE,protocol=protocol)
                if mode=='off':
                    for key in ('proposal_calls','proposed_tokens','accepted_proposals','verify_calls'):row['stats'][key]=0
                if protocol=='fixed64':
                    row['token_ids']=(row['token_ids']+[2]*64)[:64]
                    row['raw_text']+=' Complete fixed64 diagnostic post-EOS tail.'
                    row['finish_reason']='length'
                row['output_sha256']=canonical_hash(reviews.payload(row))
                row['tpot_ms']=(row['latency_ms']-row['ttft_ms'])/(len(row['token_ids'])-1)
                (arm['warmup'] if row['warmup'] else data['rows']).append(row)
                full.append(row)
            data['arms'].append(arm)
        data['summary']={mode:bench.summarize([r for r in full if r['mode']==mode and not r['warmup']]) for mode in ('off','on')}
        unique={reviews.review_key(r):r for r in full}
        decisions=[]
        for key,row in unique.items():
            if protocol=='normal-eos':continue # exact complete worker payload reuse
            original_payload=reviews.payload(originals[row['id']])
            decisions.append({'review_key':key,'id':row['id'],'source_commit':CANDIDATE,
                'output':reviews.payload(row),'original':original_payload,'verdict':'diagnostic',
                'reason':'Full first-EOS answer and retained post-EOS continuation read as fixed64 diagnostic.',
                'reviewer':'CPU Fixture','original_excerpt':original_payload['raw_text'],
                'candidate_excerpt':row['raw_text']})
        review={'protocol':protocol,'path':f'runs/sample/{name}/comparison.json',
            'payload_reviews':decisions,'occurrences':[reviews.occurrence(r) for r in full]}
        comparisons.append((data,review))
    ledger['comparison_reviews']=[r for _,r in comparisons]
    def save_worker():
        worker_raw.write_text(json.dumps(primary))
        worker_review['source_pair_artifact']={'path':str(worker_raw.relative_to(tmp_path)),
            'sha256':sha(worker_raw),'format':'pair_json'}
        worker_path.write_text(json.dumps(worker_review))
    save_worker()
    def seal():
        for data,review in comparisons:
            comparison_path=tmp_path/review['path'];comparison_path.parent.mkdir(parents=True,exist_ok=True)
            comparison_path.write_text(json.dumps(data));review['sha256']=sha(comparison_path)
        stdout=directory/'stdout.log';stdout.write_text(''.join('MEASUREMENT_JSON '+json.dumps(r)+'\n' for r in records))
        stderr=directory/'stderr.log';stderr.write_text('')
        receipt={'kind':'independent_verification','status':'complete','green':True,
            'source_tools_unchanged':True,'candidate_commit':CANDIDATE,'base_commit':BASE,
            'task_material':task['task_material'],'selected_gate':'enginetailor.models.minicpm.gate_dspark_gain',
            'raw_output':[{'path':p.name,'sha256':sha(p),'size_bytes':p.stat().st_size} for p in (stdout,stderr)],
            **{prefix+'_'+suffix:[] for prefix in ('tools','source','inputs') for suffix in ('before','after')}}
        path=directory/'receipt.json';path.write_text(json.dumps(receipt))
        task['verify']['evidence']={'path':str(path.relative_to(tmp_path)),'sha256':sha(path),'green':True}
        ledger.update(independent_receipt_sha256=sha(path),worker_review_sha256=sha(worker_path),
            worker_artifact_sha256=sha(worker_raw),task_material=task['task_material'],
            occurrences=[reviews.occurrence(r) for a in records[0]['source_pair']['arms'] for r in a['rows']])
        ledger_path=tmp_path/f'campaigns/{dspark_contract.CAMPAIGN}/source-gain-reviews/sample/{sha(path)}.json'
        ledger_path.parent.mkdir(parents=True,exist_ok=True);ledger_path.write_text(json.dumps(ledger))
        subprocess.run(['git','-C',str(tmp_path),'add',str(ledger_path)],check=True)
        subprocess.run(['git','-C',str(tmp_path),'commit','--allow-empty','-m','Bind CPU review fixture'],check=True,capture_output=True)
        seal.ledger_path=ledger_path
    seal.primary,seal.worker_review,seal.ledger=primary,worker_review,ledger
    seal.comparisons=comparisons
    seal.save_worker,seal.worker_path,seal.worker_raw=save_worker,worker_path,worker_raw
    seal()
    return task,summary,records,seal,directory

def test_manual_subpercent_source_gain_merges_without_default_on_or_strategic(tmp_path,monkeypatch):
    task,summary,_,_,_=setup(tmp_path,monkeypatch)
    assert merge.decide(summary,True)['action']=='archive'  # historical policy unchanged
    actual=merge.decide_for_task(summary,True,task)
    assert actual['action']=='merge' and 'defaultOFF preserved' in actual['reason']
    assert capability('enginetailor.models.minicpm.gate_dspark_gain').incremental_source_gain
    assert not capability('enginetailor.models.minicpm.gate_dspark').incremental_source_gain

def test_manual_major_win_merges_but_smaller_win_requires_enable(tmp_path,monkeypatch):
    task,summary,_,_,_=setup(tmp_path,monkeypatch,.94);summary['verdict']='WIN'
    assert merge.decide_for_task(summary,True,task)['action']=='merge'
    summary['metric_delta']['after']=99.9
    assert merge.decide_for_task(summary,True,task)['action']=='archive'

@pytest.mark.parametrize('change',['default_on','strategic','bar','regression','level','zero','nan','red','stop','no_done'])
def test_manual_source_gain_metadata_cannot_waive_requirements(tmp_path,monkeypatch,change):
    task,s,_,_,_=setup(tmp_path,monkeypatch)
    if change=='default_on':s['default_on']=True
    elif change=='strategic':s['strategic_merge']=True
    elif change=='bar':s['win_bar_met']=False
    elif change=='regression':s['has_regression']=True
    elif change=='level':s['metric_level']='L1'
    elif change=='zero':s['metric_delta']['after']=100.
    elif change=='nan':s['metric_delta']['after']=float('nan')
    elif change=='red':s['gate']='FAIL'
    elif change=='stop':s['verdict']='STOP'
    elif change=='no_done':s['task_done']=False
    assert merge.decide_for_task(s,True,task)['action']!='merge'

@pytest.mark.parametrize('change',['missing_control','duplicate_faithful','old_commit','old_base','wrong_gate_hash',
    'quality_red','control_red','pair_red','pair_summary','missing_row','cold_peak','stale_bench','stale_corpus',
    'receipt_tamper','stream_tamper','missing_stream','missing_receipt','wrong_selected_gate'])
def test_manual_gain_authenticates_and_recomputes_independent_evidence(tmp_path,monkeypatch,change):
    task,s,records,seal,directory=setup(tmp_path,monkeypatch)
    a=records[0];pair=a['source_pair']
    if change=='missing_control':records.pop()
    elif change=='duplicate_faithful':records.append(copy.deepcopy(a))
    elif change=='old_commit':a['source_commit']='c'*40
    elif change=='old_base':a['base_commit']='c'*40
    elif change=='wrong_gate_hash':a['trusted_gate_sha256']='c'*64
    elif change=='quality_red':a['quality']['passed']=False
    elif change=='control_red':records[1]['control_passed']=False
    elif change=='pair_red':
        for row in pair['arms'][1]['rows']:row['latency_ms']=101.;row['tpot_ms']=100./(len(row['token_ids'])-1)
        pair['arms'][1]['summary']=bench.summarize(pair['arms'][1]['rows'][16:])
    elif change=='pair_summary':pair['median_gain']=.5
    elif change=='missing_row':pair['arms'][0]['rows'].pop()
    elif change=='cold_peak':pair['arms'][0]['preparation_peak_memory_bytes']=bench.LIMIT+1
    elif change=='stale_bench':pair['benchmark_sha256']='c'*64
    elif change=='stale_corpus':pair['reference_sha256']='c'*64
    seal()
    if change=='receipt_tamper':(directory/'receipt.json').write_text('{}')
    elif change=='stream_tamper':(directory/'stdout.log').write_text('GATE PASS\n')
    elif change=='missing_stream':(directory/'stderr.log').unlink()
    elif change=='missing_receipt':task['verify'].pop('evidence')
    elif change=='wrong_selected_gate':
        p=directory/'receipt.json';d=json.loads(p.read_text());d['selected_gate']='enginetailor.models.minicpm.gate_dspark';p.write_text(json.dumps(d));task['verify']['evidence']['sha256']=sha(p)
    assert merge.decide_for_task(s,True,task)['action']=='archive'

def test_legacy_strategic_support_decision_is_preserved(tmp_path,monkeypatch):
    task,s,_,_,_=setup(tmp_path,monkeypatch)
    p=Path(task['task_material']['contract_snapshot']);p.write_text(json.dumps({'acceptance':{'gate_module':'enginetailor.models.minicpm.gate_dspark'}}))
    s['strategic_merge']=True;s['win_bar_met']=False
    assert merge.decide_for_task(s,True,task)==merge.decide(s,True)

def test_material_or_red_independent_verification_blocks_manual_gain(tmp_path,monkeypatch):
    task,s,_,_,_=setup(tmp_path,monkeypatch)
    assert merge.decide_for_task(s,False,task)['action']=='archive'
    monkeypatch.setattr(policy.commit_pin,'validate_task_material',lambda _: (False,'stale'))
    assert merge.decide_for_task(s,True,task)['action']=='archive'

@pytest.mark.parametrize('change',['one_negative_pair','missing_arm','missing_row','summary','runtime','corpus','raw_tamper','symlink'])
def test_preserved_worker_draw_is_recomputed_without_a_redraw(tmp_path,monkeypatch,change):
    task,s,_,seal,_=setup(tmp_path,monkeypatch)
    pair=seal.primary
    if change=='one_negative_pair':
        for row in pair['arms'][1]['rows']:
            row['latency_ms']=101.;row['tpot_ms']=100./(len(row['token_ids'])-1)
        pair['arms'][1]['summary']=bench.summarize(pair['arms'][1]['rows'][16:])
        pair.update(bench.decide(pair['arms'],BASE,CANDIDATE,json.loads(dspark_contract.REFERENCE_PATH.read_bytes())['cases']))
    elif change=='missing_arm':pair['arms'].pop()
    elif change=='missing_row':pair['arms'][0]['rows'].pop()
    elif change=='summary':pair['median_gain']=.5
    elif change=='runtime':pair['base_runtime_bindings']={}
    elif change=='corpus':pair['original_sha256']='c'*64
    seal.save_worker();seal()
    if change=='raw_tamper':seal.worker_raw.write_text('{}')
    elif change=='symlink':
        copy_path=seal.worker_raw.with_name('copy.json');copy_path.write_bytes(seal.worker_raw.read_bytes())
        seal.worker_raw.unlink();seal.worker_raw.symlink_to(copy_path)
    assert merge.decide_for_task(s,True,task)['action']=='archive'

@pytest.mark.parametrize('change',['missing_review','missing_occurrence','reordered','stale_source','stale_original',
    'blank_reviewer','blank_reason','uncertain','wrong_full_original','wrong_full_output','duplicate_decision',
    'missing_decision','missing_ledger','uncommitted_ledger','stale_receipt','stale_worker_review','stale_material',
    'missing_independent_occurrence','unseen_independent'])
def test_all_worker_and_independent_occurrences_require_full_bound_decisions(tmp_path,monkeypatch,change):
    task,s,records,seal,_=setup(tmp_path,monkeypatch)
    review=seal.worker_review
    if change=='missing_occurrence':review['occurrences'].pop()
    elif change=='reordered':review['occurrences'][0],review['occurrences'][1]=review['occurrences'][1],review['occurrences'][0]
    elif change=='stale_source':review['candidate_commit']='c'*40
    elif change=='stale_original':review['original_sha256']='c'*64
    elif change=='blank_reviewer':review['payload_reviews'][0]['reviewer']=' '
    elif change=='blank_reason':review['payload_reviews'][0]['reason']=' '
    elif change=='uncertain':review['payload_reviews'][0]['verdict']='uncertain'
    elif change=='wrong_full_original':review['payload_reviews'][0]['original']['raw_text']='keywords only'
    elif change=='wrong_full_output':review['payload_reviews'][0]['output']['raw_text']='keywords only'
    elif change=='duplicate_decision':review['payload_reviews'].append(copy.deepcopy(review['payload_reviews'][0]))
    elif change=='missing_decision':review['payload_reviews'].pop()
    elif change=='unseen_independent':
        row=records[0]['source_pair']['arms'][1]['rows'][0]
        row['raw_text']+=' Complete unseen answer.';row['output_sha256']=canonical_hash(reviews.payload(row))
    seal.save_worker();seal()
    if change=='missing_review':seal.worker_path.unlink()
    elif change=='missing_ledger':seal.ledger_path.unlink()
    elif change in ('uncommitted_ledger','stale_receipt','stale_worker_review','stale_material','missing_independent_occurrence'):
        ledger=json.loads(seal.ledger_path.read_bytes())
        if change=='uncommitted_ledger':ledger['reviewer']='Different local reviewer'
        elif change=='stale_receipt':ledger['independent_receipt_sha256']='c'*64
        elif change=='stale_worker_review':ledger['worker_review_sha256']='c'*64
        elif change=='stale_material':ledger['task_material']={}
        else:ledger['occurrences'].pop()
        seal.ledger_path.write_text(json.dumps(ledger))
        if change!='uncommitted_ledger':
            subprocess.run(['git','-C',str(tmp_path),'add',str(seal.ledger_path)],check=True)
            subprocess.run(['git','-C',str(tmp_path),'commit','-m','Alter CPU ledger fixture'],check=True,capture_output=True)
    actual=merge.decide_for_task(s,True,task)
    assert actual['action']!='merge'
    if change in ('missing_review','missing_ledger','uncommitted_ledger','missing_decision','unseen_independent'):
        assert actual['action']=='escalate'

def test_changed_independent_payload_can_be_reviewed_on_preserved_receipt_without_timing_redraw(tmp_path,monkeypatch):
    task,s,records,seal,directory=setup(tmp_path,monkeypatch)
    row=records[0]['source_pair']['arms'][1]['rows'][0]
    original=reviews.payload(row)
    row['raw_text']+=' Equivalent wording.';row['output_sha256']=canonical_hash(reviews.payload(row))
    seal()
    assert merge.decide_for_task(s,True,task)['action']=='escalate'
    raw_before=(directory/'stdout.log').read_bytes();receipt_before=task['verify']['evidence'].copy()
    ledger=json.loads(seal.ledger_path.read_bytes())
    ledger['payload_reviews']=[{'review_key':reviews.review_key(row),'id':row['id'],
        'source_commit':row['source_commit'],'output':reviews.payload(row),'original':original,
        'verdict':'non_regressing','reason':'Full added text preserves the original action and arguments.',
        'reviewer':'Controller CPU Fixture','original_excerpt':original['raw_text'],
        'candidate_excerpt':'Equivalent wording.'}]
    seal.ledger_path.write_text(json.dumps(ledger))
    subprocess.run(['git','-C',str(tmp_path),'add',str(seal.ledger_path)],check=True)
    subprocess.run(['git','-C',str(tmp_path),'commit','-m','Review preserved new full payload'],check=True,capture_output=True)
    actual=merge.decide_for_task(s,True,task)
    assert actual['action']=='merge'
    assert actual['source_gain_evidence']['worker_occurrences']==320
    assert actual['source_gain_evidence']['independent_occurrences']==320
    assert actual['source_gain_evidence']['comparison_occurrences']==640
    assert (directory/'stdout.log').read_bytes()==raw_before and task['verify']['evidence']==receipt_before

@pytest.mark.parametrize('missing',['original_excerpt','candidate_excerpt'])
def test_changed_payload_requires_both_bound_excerpts(tmp_path,monkeypatch,missing):
    task,s,records,seal,_=setup(tmp_path,monkeypatch)
    row=records[0]['source_pair']['arms'][1]['rows'][0];original=reviews.payload(row)
    row['raw_text']+=' Equivalent wording.';row['output_sha256']=canonical_hash(reviews.payload(row))
    seal.ledger['payload_reviews']=[{'review_key':reviews.review_key(row),'id':row['id'],
        'source_commit':row['source_commit'],'output':reviews.payload(row),'original':original,
        'verdict':'non_regressing','reason':'Complete changed answer retains meaning.','reviewer':'CPU Fixture',
        'original_excerpt':original['raw_text'],'candidate_excerpt':'Equivalent wording.'}]
    del seal.ledger['payload_reviews'][0][missing];seal()
    assert merge.decide_for_task(s,True,task)['action']=='archive'

@pytest.mark.parametrize('change',['missing_study','missing_measured','missing_warmup','arm_order','stale_commit',
    'stale_hash','changed_tail','lost_tail','missing_occurrence','reordered','uncertain','blank_reason','blank_reviewer',
    'diagnostic_normal','missing_full_decision','memory','cold_memory','summary','producer','input','off_draft','no_on_draft'])
def test_both_comparison_studies_and_all640_full_outputs_block_incomplete_admission(tmp_path,monkeypatch,change):
    task,s,_,seal,_=setup(tmp_path,monkeypatch)
    data,review=seal.comparisons[1]
    if change=='missing_study':seal.ledger['comparison_reviews'].pop()
    elif change=='missing_measured':data['rows'].pop()
    elif change=='missing_warmup':data['arms'][0]['warmup'].pop()
    elif change=='arm_order':data['arms'].reverse()
    elif change=='stale_commit':data['source_commit']='c'*40
    elif change=='changed_tail':
        row=data['rows'][0];row['raw_text']+=' Unread changed tail.';row['output_sha256']=canonical_hash(reviews.payload(row))
    elif change=='lost_tail':data['rows'][0]['token_ids'].pop()
    elif change=='missing_occurrence':review['occurrences'].pop()
    elif change=='reordered':review['occurrences'][0],review['occurrences'][1]=review['occurrences'][1],review['occurrences'][0]
    elif change=='uncertain':review['payload_reviews'][0]['verdict']='uncertain'
    elif change=='blank_reason':review['payload_reviews'][0]['reason']=' '
    elif change=='blank_reviewer':review['payload_reviews'][0]['reviewer']=' '
    elif change=='diagnostic_normal':
        normal=seal.comparisons[0][1];normal['payload_reviews']=[copy.deepcopy(seal.worker_review['payload_reviews'][16])]
        normal['payload_reviews'][0]['verdict']='diagnostic'
    elif change=='missing_full_decision':review['payload_reviews'].pop()
    elif change=='memory':data['arms'][0]['peak_memory_bytes']=17179869185
    elif change=='cold_memory':data['arms'][0]['lifecycle_peak_upper_bound_bytes']=800
    elif change=='summary':data['summary']['on']['samples']=1
    elif change=='producer':data['benchmark_sha256']='c'*64
    elif change=='input':data['inputs_sha256']='stale'
    elif change=='off_draft':data['arms'][0]['warmup'][0]['stats']['proposal_calls']=1
    elif change=='no_on_draft':
        for row in data['arms'][1]['warmup']+data['rows'][16:32]:
            for key in ('proposal_calls','proposed_tokens','accepted_proposals'):row['stats'][key]=0
    seal()
    if change=='stale_hash':(tmp_path/review['path']).write_text('{}')
    assert merge.decide_for_task(s,True,task)['action']!='merge'
