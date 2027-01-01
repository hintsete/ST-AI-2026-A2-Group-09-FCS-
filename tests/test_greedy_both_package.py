import ast
import hashlib
import json
from pathlib import Path
import runpy

import pytest


@pytest.fixture
def generated(tmp_path):
    package=runpy.run_path('scripts/package_greedy_both.py')
    t=package['template']()
    _,_,helper,auto=t['sources']('femnist')
    hp,ap=tmp_path/'helper.py',tmp_path/'auto.py'
    hp.write_text(helper);ap.write_text(auto)
    return package,hp,ap,runpy.run_path(str(hp)),runpy.run_path(str(ap))


def test_all_120_original_greedy_specs_exactly_once(generated):
    _,_,_,helper,auto=generated
    original={s['run_id']:s for s in helper['d'].plan('ablation') if s['method']=='cached_greedy'}
    seen=[]
    for task in ('femnist','cifar10'):
        for piece in ('1/3','2/3','3/3'):
            specs=[s for n in auto['numbers'](piece) for s in helper['assignment'](task,n,'ablation')[1]]
            assert len(specs)==20
            assert {s['method'] for s in specs}=={'cached_greedy'}
            assert all(s==original[s['run_id']] for s in specs)
            seen.extend(s['run_id'] for s in specs)
    assert len(seen)==len(set(seen))==len(original)==120


def test_notebook_both_tasks_defaults_source_hashes_and_shared_budget(generated):
    package,*_=generated
    nb=package['notebook']()
    for cell in nb['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
    setup=''.join(nb['cells'][1]['source'])
    literals=package['template']()['literals'](setup)
    assert literals['TASKS']==('femnist','cifar10')
    assert literals['RUN_EXPERIMENTS'] is False and literals['RUN_SCALABILITY'] is False
    assert literals['STUDY_SHARD']=='1/3' and literals['PHASE']=='ablation'
    for prefix in ('AUTO','CONTROLLER'):
        assert hashlib.sha256(literals[prefix+'_BYTES']).hexdigest()==literals[prefix+'_SHA']
    assert 'automatic-{task}-greedy-' in setup
    assert 'max_requests' not in ''.join(nb['cells'][3]['source'])
    assert 'MAX_HOURS-(time.monotonic()-session_started)/3600' in ''.join(nb['cells'][3]['source'])
    assert 'TRAIN' not in literals['AUTO_BYTES'].decode()  # wrapper schedules original run IDs only


def test_empty_prepare_export_restore_one_arm(generated,tmp_path,monkeypatch):
    _,hp,_,helper,auto=generated
    d,b=helper['d'],helper['b']
    monkeypatch.setattr(d,'verify_bundle',lambda _:dict(identity='fake'))
    monkeypatch.setattr(b,'preflight',lambda *a:dict(environment=dict(key='same')))
    monkeypatch.setattr(b,'environment_key',lambda e:e['key'])
    bundle,inputs=tmp_path/'bundle',tmp_path/'inputs'
    bundle.mkdir();inputs.mkdir()
    for task in ('femnist','cifar10'):
        root=tmp_path/task
        p=auto['prepare'](bundle,root,task,'ablation','1/3',hp,inputs)
        assert p['total']==p['pending']==20
        m=d.read(root/'AUTO_SESSION_MANIFEST.json')
        assert m['selected_methods']==['cached_greedy'] and m['reduced_ablation_total']==120
        archive=auto['export'](root)
        assert archive.name==f'greedy-output-{task}-1of3.zip'
        (inputs/archive.name).write_bytes(archive.read_bytes())
        p=auto['prepare'](bundle,tmp_path/(task+'-restored'),task,'ablation','1/3',hp,inputs)
        assert p['pending']==20 and p['completed']==0


def test_greedy_uses_existing_factory_without_changing_credit_or_cache():
    from fcs.baselines import BaselineClient
    from fcs.revision.final_methods import policy_factory
    clients=tuple(BaselineClient(str(i),100,.1,.1) for i in range(2))
    options=dict(clients_per_round=10,request_rate=.1,coverage_weight=1.,reference_seed=7,options={})
    full=policy_factory('abc_cached',clients,123,**options)
    greedy=policy_factory('cached_greedy',clients,123,**options)
    assert full.enabled is True and greedy.enabled is False
    assert full.credit==greedy.credit=='accepted'
    assert full.mode==greedy.mode=='abc_cached' and full.seed==greedy.seed
    assert full.bee_config==greedy.bee_config
