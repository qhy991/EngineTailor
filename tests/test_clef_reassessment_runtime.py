"""CPU fixtures for archived reassessment and exactly four remaining requests."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enginetailor.models.clef_flash import explore_gate as screen, reassess_gate as gate, request_budget as budget
from enginetailor.models.clef_flash.review import expected_answer

ROOT=Path(__file__).resolve().parents[1]


def fixture():
    cases=[];labels={};stock=[]
    p=math.exp(2)/(math.exp(2)+1)
    for cid in budget.CASE_IDS:
        question={'type':'choice','criteria':{'a':'first','b':'second'}}
        record={'state':{'inventory':[{'sku':'x'}]},'questions':{'q':question}}
        encoded={'input_ids':[1,2,3],'media':None,'questions':[{'question_id':'q','question_type':1,'option_ids':['a','b'],'question_span':[0,1],'option_spans':[[1,2],[2,3]]}]}
        probabilities={'q':{'a':p,'b':1-p}}
        cases.append({'id':cid,'record':record,'suite':'fixture'})
        labels[cid]={'gold':{'q':'a'},'language':'en','category':'fixture'}
        stock.append({'id':cid,'status':'ok','encoded':encoded,'logits':[[2.,0.]],'probabilities':probabilities,
                      'systemone':{'model':'fixture','answers':{'q':expected_answer(question,probabilities['q'])},'usage':{'input_tokens':3,'output_tokens':0}}})
    scope={'round_id':'old-round','contract_sha256':'1'*64,'baseline_commit':'a'*40,'candidate_commit':'b'*40,
           'amendment_path':'cap.md','amendment_sha256':'2'*64,'original_manifest_sha256':'3'*64,'environment_sha256':'4'*64,'protocol_sha256':'5'*64,
           'cases':[{'id':c['id'],'record_sha256':budget.digest(c['record']),'request_sha256':'6'*64,'encoded_sha256':budget.digest(s['encoded'])} for c,s in zip(cases,stock)],'limits':dict(budget.LIMITS)}
    scope['schedule']=budget.schedule(scope)
    return cases,labels,stock,scope


class ReassessmentRuntimeTests(unittest.TestCase):
    def test_strict_fraction_no_new_denominator(self):
        cases,_,_,_=fixture()
        def arms(values):
            return {side:{'rows':[{'id':c['id'],'purpose':'timed','request_ms':100 if side=='A' else v} for c,v in zip(cases[:6],values)]} for side in ('A','B')}
        report=screen.performance(arms([90,90,90,90,90,100.3]),'worker',.04,True)
        self.assertEqual((report['positive_cases'],report['timed_cases']),(5,6))
        for values in ([90,90,90,90,100,100],[99,99,99,99,99,100.3],[90,90,90,90,90,104]):
            with self.assertRaises(ValueError):screen.performance(arms(values),'worker',.04,True)
        bad=arms([90]*6);bad['A']['rows'].pop();bad['B']['rows'].pop()
        with self.assertRaisesRegex(ValueError,'fixed six'):screen.performance(bad,'worker',.04,True)

    def test_anchor_positive_and_memory_unchanged(self):
        cases,labels,stock,_=fixture();row=next(r for r in stock if r['id']==budget.ANCHOR_ID)
        arms={s:{'rows':[dict(deepcopy(row),purpose=p,request_ms=t,active=100,cache=0,peak=100) for p,t in [('warmup',10),('timed',10 if s=='A' else 9)]]} for s in ('A','B')}
        screen.compare_observations(cases,labels,stock,arms,'verifier');screen.performance(arms,'verifier',.04,True)
        arms['B']['rows'][1]['active']+=2*1024**2+1
        with self.assertRaisesRegex(ValueError,'growth'):screen.compare_observations(cases,labels,stock,arms,'verifier')

    def test_four_calls_control_zero_second_faithful_rejected(self):
        cases,labels,stock,scope=fixture()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();ledger=root/'old-round.jsonl';destination=root/'new-evidence';destination.mkdir()
            budget.initialize(ledger,scope)
            for item in scope['schedule'][:16]:budget.claim(ledger,scope,role=item['role'],arm=item['arm'],case_id=item['case_id'],purpose=item['purpose'],source_commit=item['source_commit'])
            original=ledger.read_bytes();manifest={'ledger_prefix_sha256':gate.hashlib.sha256(original).hexdigest()}
            binding={'new_candidate_commit':'c'*40,'old_candidate_commit':'b'*40,'runtime_equivalence':{'equal':True}}
            audit={'candidate_outputs':stock,'controls':screen.corruption_controls(cases,labels,stock,stock),'performance':{'candidate_ms':90},'historical_gate':'FAIL'}
            worker={'binding':binding,'actual_model_requests':0};screen.save(destination/'worker.json',worker)
            screen.save(destination/'worker-seal.json',{'sha256':gate.sha256(destination/'worker.json'),'binding':binding})
            calls=[]
            def context():return ledger,'verifier',manifest,scope,budget.verify(ledger,scope),cases,labels,stock,.04,{},destination,binding
            @contextmanager
            def checkout(repo,commit):yield root/commit
            def child(argv,**kwargs):
                side=argv[argv.index('--side')+1];output=Path(argv[argv.index('--output')+1]);claim_source=scope['candidate_commit' if side=='B' else 'baseline_commit']
                def predict(model,record):
                    budget.require_authorized_call(record);calls.append(side);return deepcopy(stock[3])
                with patch.dict(os.environ,{'ENGINETAILOR_REQUEST_BUDGET':str(ledger),'ENGINETAILOR_REQUEST_ROLE':'verifier'}),redirect_stdout(io.StringIO()):
                    rows=screen.execute_requests(None,predict,lambda:None,lambda:{'active':100,'cache':0,'peak':100},checkout_commit=claim_source,ledger=ledger,scope=scope,role='verifier',arm=side,cases=cases)
                for row in rows:row['request_ms']=9 if side=='B' else 10
                screen.save(output,{'rows':rows})
            patches=[patch.object(gate,'context',side_effect=context),patch.object(gate,'audit_saved',return_value=audit),
                     patch.object(gate,'arm_evidence'),patch.object(gate,'ledger_prefix',side_effect=lambda *a:(scope,budget.verify(ledger,scope))),
                     patch.object(gate,'validate_bindings'),patch.object(gate,'validate_environment'),patch.object(gate,'source_commit',return_value='c'*40),
                     patch.object(gate,'runtime_equivalence',return_value={'equal':True}),patch.object(gate,'mirror_ledger'),
                     patch('enginetailor.models.clef_flash.bench.baseline_tree',checkout),patch('enginetailor.models.clef_flash.bench.run_child',side_effect=child)]
            for p in patches:p.start()
            try:
                with redirect_stdout(io.StringIO()):gate.faithful();gate.faithful(True)
                self.assertEqual(calls,['B','B','A','A']);self.assertEqual(len(budget.verify(ledger,scope)),20);self.assertTrue(ledger.read_bytes().startswith(original))
                with self.assertRaisesRegex(ValueError,'already has a receipt'):gate.faithful()
                self.assertEqual(len(calls),4)
            finally:
                for p in reversed(patches):p.stop()

    def test_real_archived_data_reassesses_without_model_import(self):
        source=gate.data_path(gate.CAMPAIGN_PATH).parents[1]
        builder_path=ROOT/gate.CAMPAIGN_PATH/'reassessment-v3/build_manifest.py'
        spec=importlib.util.spec_from_file_location('build_reassessment',builder_path);builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        manifest=builder.build(source,ROOT)
        with tempfile.TemporaryDirectory() as temp:
            ledger=Path(temp).resolve()/'old.jsonl';canonical_ledger=source/manifest['ledger_path'];ledger.write_bytes(canonical_ledger.read_bytes());ledger.with_name(ledger.name+'.head.json').write_bytes(canonical_ledger.with_name(canonical_ledger.name+'.head.json').read_bytes())
            scope,events=gate.ledger_prefix(ledger,manifest)
        all_cases,all_labels,originals=gate.load_experiment();by_id={c['id']:c for c in all_cases};frozen={r['id']:r for r in originals}
        cases=[by_id[cid] for cid in budget.CASE_IDS];labels={cid:all_labels[cid] for cid in budget.CASE_IDS};stock=[frozen[cid] for cid in budget.CASE_IDS]
        identity=gate.read_json(gate.data_path(gate.CAMPAIGN_PATH+'/original/identity.json').read_text())
        result=gate.audit_saved(manifest,scope,events,cases,labels,stock,.04074596377288886,identity)
        self.assertTrue(result['performance']['passed']);self.assertEqual(result['performance']['positive_cases'],5);self.assertEqual(result['historical_gate'],'FAIL')

    def test_real_old_artifacts_fake_four_and_control_preserve_canonical_ledger(self):
        builder_path=ROOT/gate.CAMPAIGN_PATH/'reassessment-v3/build_manifest.py'
        spec=importlib.util.spec_from_file_location('build_real_reassessment',builder_path);builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        manifest=builder.build(gate.data_path(gate.CAMPAIGN_PATH).parents[1],ROOT)
        canonical=gate.data_path(manifest['ledger_path']);before=canonical.read_bytes();head_before=canonical.with_name(canonical.name+'.head.json').read_bytes()
        all_cases,all_labels,originals=gate.load_experiment();by_id={c['id']:c for c in all_cases};frozen={r['id']:r for r in originals}
        cases=[by_id[cid] for cid in budget.CASE_IDS];labels={cid:all_labels[cid] for cid in budget.CASE_IDS};stock=[frozen[cid] for cid in budget.CASE_IDS]
        identity=gate.read_json(gate.data_path(gate.CAMPAIGN_PATH+'/original/identity.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();ledger=root/canonical.name;ledger.write_bytes(before);ledger.with_name(ledger.name+'.head.json').write_bytes(head_before)
            scope,_=gate.ledger_prefix(ledger,manifest);destination=root/'new-task'/'request-reassessment'
            binding={'new_candidate_commit':'c'*40,'old_candidate_commit':scope['candidate_commit'],'runtime_equivalence':{'fixture':'CPU only'}}
            role=['worker'];calls=[]
            def context():return ledger,role[0],manifest,scope,budget.verify(ledger,scope),cases,labels,stock,.04074596377288886,identity,destination,binding
            @contextmanager
            def checkout(repo,commit):yield root/commit
            def child(argv,**kwargs):
                side=argv[argv.index('--side')+1];output=Path(argv[argv.index('--output')+1]);source=scope['candidate_commit' if side=='B' else 'baseline_commit']
                def predict(model,record):
                    budget.require_authorized_call(record);calls.append(side);return deepcopy(frozen[budget.ANCHOR_ID])
                with patch.dict(os.environ,{'ENGINETAILOR_REQUEST_BUDGET':str(ledger),'ENGINETAILOR_REQUEST_ROLE':'verifier'}),redirect_stdout(io.StringIO()):
                    rows=screen.execute_requests(None,predict,lambda:None,lambda:{'active':100,'cache':0,'peak':100},checkout_commit=source,ledger=ledger,scope=scope,role='verifier',arm=side,cases=cases)
                for row in rows:row['request_ms']=9 if side=='B' else 10
                archived=gate.read_json(gate.data_path(manifest['artifacts']['worker_'+side]).read_text())
                archived.update(role='verifier',rows=rows);screen.save(output,archived)
            def mirror():
                destination.mkdir(parents=True,exist_ok=True)
                for source in (ledger,ledger.with_name(ledger.name+'.head.json')):(destination/source.name).write_bytes(source.read_bytes())
            patches=[patch.object(gate,'context',side_effect=context),patch.object(gate,'validate_bindings'),patch.object(gate,'validate_environment'),
                     patch.object(gate,'source_commit',return_value='c'*40),patch.object(gate,'runtime_equivalence',return_value={'fixture':'CPU only'}),
                     patch.object(gate,'mirror_ledger',side_effect=mirror),patch('enginetailor.models.clef_flash.bench.baseline_tree',checkout),
                     patch('enginetailor.models.clef_flash.bench.run_child',side_effect=child)]
            for p in patches:p.start()
            try:
                with redirect_stdout(io.StringIO()):
                    gate.faithful();self.assertFalse(calls);role[0]='verifier';gate.faithful();gate.faithful(True)
                self.assertEqual(calls,['B','B','A','A']);self.assertEqual(len(budget.verify(ledger,scope)),20)
                self.assertTrue(ledger.read_bytes().startswith(before))
                with self.assertRaisesRegex(ValueError,'already has a receipt'):gate.faithful()
                self.assertEqual(canonical.read_bytes(),before);self.assertEqual(canonical.with_name(canonical.name+'.head.json').read_bytes(),head_before)
                receipt=gate.read_json((destination/'verifier.json').read_text());self.assertEqual(receipt['historical_gate'],'FAIL')
                self.assertEqual(receipt['round_total_model_requests'],20)
            finally:
                for p in reversed(patches):p.stop()

    def test_reassessment_predict_boundary_blocks_before_model_import(self):
        from enginetailor.models.clef_flash import run
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'.task-contract.json').write_text(json.dumps({'request_protocol':{'validation_scope':'reassessment'}}))
            with patch.object(run,'__file__',str(root/'enginetailor/models/clef_flash/run.py')),patch.dict(os.environ,{},clear=True):
                with self.assertRaisesRegex(ValueError,'shared round request ledger'):run.predict(None,{})
                os.environ['ENGINETAILOR_REQUEST_BUDGET']=str(root/'old.jsonl')
                os.environ['ENGINETAILOR_REQUEST_ROLE']='worker'
                with self.assertRaisesRegex(ValueError,'zero actual'):run.predict(None,{})
                os.environ['ENGINETAILOR_REQUEST_ROLE']='verifier'
                with self.assertRaisesRegex(ValueError,'unused matching'):run.predict(None,{})

    def test_prediction_math_and_arm_helpers_unchanged(self):
        import ast,subprocess
        prior='c508902f46c26d9871311d0fda320bd18b3f23cd'
        for filename,names in [('run.py',['predict']),('explore_gate.py',['arm','execute_requests','compare_observations','corruption_controls'])]:
            old=ast.parse(subprocess.check_output(['git','show',prior+':'+gate.FAMILY+'/'+filename],cwd=ROOT,text=True))
            new=ast.parse((ROOT/gate.FAMILY/filename).read_text())
            for name in names:
                select=lambda tree:ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
                self.assertEqual(select(old),select(new),name)

    def test_archive_destination_uses_new_slug_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();ledgers=root/'canonical-ledgers';ledgers.mkdir();ledger=ledgers/'old-round.jsonl';ledger.write_text('old evidence\n')
            contract={'request_protocol':{'validation_scope':'reassessment','round_id':'new-round','ledger_round_id':'old-round'}}
            (root/'.task-contract.json').write_text(json.dumps(contract))
            with patch.object(gate,'ROOT',root),patch.object(gate,'data_path',return_value=ledgers),patch.dict(os.environ,{'ENGINETAILOR_REQUEST_BUDGET':str(ledger)}):
                gate.mirror_ledger();self.assertTrue((root/'runs/new-round/request-reassessment/old-round.jsonl').is_file())
                self.assertFalse((root/'runs/old-round').exists())
                contract['request_protocol']['round_id']='../../escape';(root/'.task-contract.json').write_text(json.dumps(contract))
                with self.assertRaisesRegex(ValueError,'invalid new'):gate.mirror_ledger()

    def test_runtime_equivalence_rejects_helper_exemption(self):
        manifest={'old_candidate_commit':'a'*40,'runtime_inventory':{},'protected_source_differences':{gate.FAMILY+'/loader.py':{}}}
        with patch.object(gate,'source_inventory',return_value={}):
            with self.assertRaisesRegex(ValueError,'prediction/helper'):gate.runtime_equivalence(ROOT,'b'*40,manifest)


if __name__=='__main__':unittest.main()
