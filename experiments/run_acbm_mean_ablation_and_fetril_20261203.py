"""Locked training-only ablations, followed by a single sealed test phase."""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / '.local_packages'), str(ROOT), str(ROOT / 'src')]
sys.dont_write_bytecode = True
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '4'
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import subprocess
import time
import numpy as np
np.linalg.lstsq(np.eye(1), np.ones(1), rcond=None)
import torch
from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

BASE = shared.PROTOCOL_DIR
OUT = ROOT / 'experiments/baselines/acbm_mean_ablation_and_fetril_20261203'
METHODS = ['FeTrIL-CfC-mean', 'ACBM-mean-no-pseudo', 'ACBM-mean-no-cbm', 'ACBM-mean-no-kd']
FULL = 'ACBM-full (mean)'
CONTRASTS = [(FULL, METHODS[0]), (FULL, METHODS[1]), (METHODS[2], METHODS[0]),
             (METHODS[3], METHODS[2]), (FULL, METHODS[3])]
METRICS = ['final_all_seen_class_macro_accuracy', 'final_old_class_macro_accuracy',
           'final_new_class_macro_accuracy', 'class_average_forgetting', 'qiao_A_T', 'qiao_F_T']
DEVICE = torch.device('cuda')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, data):
    # Shared serializer handles scalar NumPy values; convert arrays explicitly.
    def clean(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, dict): return {str(k): clean(x) for k,x in v.items()}
        if isinstance(v, (tuple, list)): return [clean(x) for x in v]
        return v
    shared.write_json(Path(path), clean(data))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def snapshot():
    paths = []
    for folder in (BASE, ROOT / 'paper_sync/2026-12-03'):
        paths.extend(p for p in folder.rglob('*') if p.is_file())
    paths += [shared.PIPE, ROOT/'src/trunk/acbm_model.py', ROOT/'src/trunk/descriptors.py']
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}

def prepare():
    if (OUT/'protocol_locked.json').exists(): return
    parent = read(BASE/'protocol_locked.json')
    p = {
        'protocol_id': 'ACBM-mean-ablation-and-fetril-20261203', 'status': 'LOCKED_BEFORE_TRAINING',
        'locked_unix': time.time(), 'date': '2026-12-03', 'parent_protocol': str(BASE/'protocol_locked.json'),
        'datasets': parent['datasets'], 'class_incremental_setup': parent['class_incremental_setup'],
        'model_seeds': shared.MODEL_SEEDS, 'order_seeds': shared.ORDER_SEEDS,
        'split_paths': {d: str(shared.SPLIT_DIR / (s+'_fixed_split.npz')) for d,s in
                        [('uci_har','uci_har'), ('wisdm_local_6class','wisdm'), ('uwave','uwave')]},
        'split_sha256': {s: digest(shared.SPLIT_DIR/(s+'_fixed_split.npz')) for s in ['uci_har','wisdm','uwave']},
        'pooling': 'arithmetic mean of ALL temporal states; attention parameters absent',
        'encoder_reuse': 'Read-only Task-1 full-mean checkpoint. Strict tensor equality and bitwise per-row latent equality on all train/validation rows between source and restored model, before any head training. All conditions use that same state and Task-1 normalization. No backbone retraining.',
        'normalization': parent['preprocessing'], 'encoder_selection': parent['training_and_selection'],
        'head_rng': 'Each condition starts from b.set_seed(model_seed) and constructs the same mean model before loading its frozen state. Task-1 encoder training consumes no global RNG (dropout=0 and DataLoader private generator); verify both CBM Task-1 heads exactly against full. Subsequent tasks follow original pipeline RNG without reseeding.',
        'conditions': {
            METHODS[0]: {'input_dim':48,'descriptors':False,'cbm':False,'pseudo':True,'kd':False,'head':'V3 ridge, lambda=0.1; float64 solve with unpenalized intercept'},
            METHODS[1]: {'input_dim':56,'descriptors':True,'cbm':True,'pseudo':False,'beta':1},
            METHODS[2]: {'input_dim':56,'descriptors':True,'cbm':False,'pseudo':True,'kd':False,'head':'same sparse linear classifier as full; L1=0.0007'},
            METHODS[3]: {'input_dim':56,'descriptors':True,'cbm':True,'pseudo':True,'beta':0}},
        'cbm_hyperparameters': {'concepts_per_class':8,'sigmoid':True,'alignment':'normalized cubic cosine',
            'projector_epochs':100,'projector_lr':0.05,'warmstart':False,'classifier_epochs':300,
            'classifier_lr':0.05,'sparsity_lambda':0.0007,'joint_training':False},
        'pseudo_generation':'all current rows of nearest current class by cosine; source-center shift to stored old-class center; no raw old-window replay',
        'comparisons': CONTRASTS, 'metrics': METRICS + ['A_1..A_T'],
        'statistics':'n=8 paired runs; sample SD; two-sided 95% paired t intervals and p; one Holm family per dataset comprising all five contrasts for all six headline metrics (30 tests). A_i contrasts: separate five-test dataset/task families. CIs are marginal, not simultaneous.',
        'interpretation_limits': ['FeTrIL uses ridge while no-cbm uses L1: their contrast combines descriptors, geometry/source selection and classifier; it does not isolate descriptors causally.',
            'The requested four ablations plus full are targeted component contrasts, not a complete factorial 2x2 crossing; no interaction effect is identified.',
            'Concept bottleneck contrast includes its class-conditioned descriptor alignment objective and dimension change.',
            'Model seed and order seed are paired together, not independently crossed; inference is across these eight paired streams.',
            'Unequal parameter/memory/time budgets: performance contrasts; historical official-test exposure acknowledged.'],
        'test_seal':'All 96 new condition/dataset/seed fits must be SEALED before test arrays are decoded. One evaluation phase; one forward evaluation per task checkpoint. Full metrics read-only reuse, zero full test forwards.',
        'outputs': str(OUT), 'source_runner_sha256': digest(__file__),
        'source_pipeline_sha256': digest(shared.PIPE), 'source_model_sha256':digest(ROOT/'src/trunk/acbm_model.py'),
        'protected_snapshot': 'protected_before.json', 'full_retraining':False,
    }
    OUT.mkdir(parents=True, exist_ok=False)
    write(OUT/'protected_before.json', snapshot())
    write(OUT/'protocol_locked.json', p)
    print('LOCKED before any new head training', flush=True)

def run_pair(dataset, run):
    protocol = read(OUT/'protocol_locked.json')
    assert protocol['status'] == 'LOCKED_BEFORE_TRAINING'
    amendment = OUT/'protocol_addendum_01.json'
    assert digest(__file__) == (read(amendment)['source_runner_sha256'] if amendment.exists() else protocol['source_runner_sha256'])
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    raw,y,names,adapter = shared.load_train_data(dataset)
    split = np.load(protocol['split_paths'][dataset])
    train, val = split['train'].astype(np.int64), split['validation'].astype(np.int64)
    source_dir = BASE/'training'/dataset/f'run_{run:02d}'
    manifest = read(source_dir/'run_manifest.json')
    assert manifest['model_seed'] == shared.MODEL_SEEDS[run-1]
    order = manifest['class_order']; tasks = manifest['tasks']; seed = manifest['model_seed']
    key = 'uwave' if dataset == 'uwave' else 'uci_har_and_wisdm'
    assert order == protocol['class_incremental_setup']['class_orders'][key][run-1]
    ids1 = train[np.isin(y[train], tasks[0])]
    mu = raw[ids1].astype(np.float64).mean((0,1),keepdims=True)
    sd = raw[ids1].astype(np.float64).std((0,1),keepdims=True)+1e-6
    assert np.array_equal(mu.ravel(), manifest['input_mean_task1'])
    assert np.array_equal(sd.ravel(), manifest['input_denom_task1'])
    x = ((raw-mu)/sd).astype(np.float32)
    ck = torch.load(source_dir/'ACBM-CfC-full_task1.pt', map_location='cpu', weights_only=False)
    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    pipe.b.CLASSES = names; pipe.b.TASKS = tasks
    pipe.cbm.CLASSES = [n.upper() for n in names]; pipe.cbm.TASKS = tasks
    pipe.cbm.raw_concept_features = lambda arr: shared.describe(adapter,arr)[0]
    pipe.SEED = seed
    source = build_classifier('CfC',raw.shape[-1],48,len(names)).to(DEVICE)
    restored = build_classifier('CfC',raw.shape[-1],48,len(names)).to(DEVICE)
    for m in (source,restored):
        m.load_state_dict(ck['encoder'],strict=True); m.eval()
        assert not any('attention' in k for k in m.state_dict())
        assert not any(isinstance(q,torch.nn.Dropout) and q.p > 0 for q in m.modules())
    audit_start = time.perf_counter()
    # Use every train/validation row, in one fixed batch layout; no test arrays.
    latent = pipe.extract_cfc_latent(source,x,np.arange(len(y)),DEVICE)
    other = pipe.extract_cfc_latent(restored,x,np.arange(len(y)),DEVICE)
    assert np.array_equal(latent,other)
    signal = pipe.cbm.raw_concept_features(raw)
    stats = (signal[ids1].mean(0),signal[ids1].std(0)+1e-3)
    assert all(np.array_equal(a,b) for a,b in zip(stats,ck['signal_stats']))
    sig = np.clip((signal-stats[0])/(stats[1]+1e-6),-6,6).astype(np.float32)
    joint = np.concatenate([latent,sig],axis=1).astype(np.float32)
    for c in tasks[0]:
        assert np.allclose(joint[ids1[y[ids1]==c]].mean(0),ck['class_means'][c],rtol=1e-5,atol=1e-6)
    audit_seconds = time.perf_counter()-audit_start
    audit = {'dataset':dataset,'run_index':run,'rows_compared':len(y),'all_rows_bitwise_equal':True,
             'max_abs_error':float(np.max(np.abs(latent-other))), 'normalization_exact':True,
             'signal_stats_exact':True,'attention_parameters':0,'source_checkpoint':str(source_dir/'ACBM-CfC-full_task1.pt'),
             'source_checkpoint_sha256':digest(source_dir/'ACBM-CfC-full_task1.pt'),
             'audit_and_cache_seconds':audit_seconds,'test_arrays_loaded':False}
    write(OUT/'representation_audits'/dataset/f'run_{run:02d}.json',audit)
    original_joint = pipe.make_joint
    # Preserve the original task-specific batch shapes, including each final
    # partial batch: GPU GEMM rounding depends on batch dimensions.
    task_joint = {}
    for new in tasks:
        ids = train[np.isin(y[train],new)]
        task_joint[tuple(ids.tolist())] = original_joint(source,x,raw,ids,DEVICE,stats)
    del source,restored,other
    def frozen_train(model,*args,**kwargs):
        model.load_state_dict(ck['encoder'],strict=True)
        return read(source_dir/'training_task_records.json')[0]['encoder_epochs']
    pipe.train_cfctask = frozen_train
    pipe.b.split_task_train_validation = lambda _y,_pool,new,*args: (
        train[np.isin(y[train],new)],val[np.isin(y[val],new)])
    for method in METHODS:
        dest = OUT/'training'/method/dataset/f'run_{run:02d}'
        if (dest/'run_manifest.json').exists() and read(dest/'run_manifest.json')['status']=='TRAINING_SEALED_TEST_NOT_READ':
            continue
        dest.mkdir(parents=True,exist_ok=False)
        pipe.OUT = dest; pipe.b.OUT_DIR = dest; pipe.cbm.HERE = dest
        start = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        print(f'START {dataset} run={run} {method}',flush=True)
        if method == METHODS[0]:
            pipe.b.set_seed(seed)
            model = build_classifier('CfC',raw.shape[-1],48,len(names)).to(DEVICE)
            model.load_state_dict(ck['encoder'],strict=True)
            centers = {}; records = []
            for ti,new in enumerate(tasks,1):
                seen=order[:2*ti]; old=seen[:-2]
                ids=train[np.isin(y[train],new)]; z=task_joint[tuple(ids.tolist())][:,:48]
                current={c:z[y[ids]==c].mean(0) for c in new}
                parts=[z]; labels=[y[ids]]; count=0
                for c in old:
                    source_class=max(new,key=lambda k:float(np.dot(centers[c],current[k])/(np.linalg.norm(centers[c])*np.linalg.norm(current[k])+1e-8)))
                    src=z[y[ids]==source_class]
                    parts.append(src-current[source_class]+centers[c]); labels.append(np.full(len(src),c,np.int64));count+=len(src)
                centers.update(current)
                zz=np.concatenate(parts).astype(np.float64)
                zz=np.concatenate([zz,np.ones((len(zz),1))],axis=1)
                loc={c:i for i,c in enumerate(seen)}
                targets=np.eye(len(seen))[np.asarray([loc[int(v)] for v in np.concatenate(labels)])]
                reg=np.eye(49)*0.1;reg[-1,-1]=0
                ridge=np.linalg.solve(zz.T@zz+reg,zz.T@targets).astype(np.float32)
                torch.save({'encoder':ck['encoder'],'ridge':ridge,'seen':seen,'class_means':copy.deepcopy(centers),
                    'pooling':'mean','signal_stats':None,'seed':seed},dest/f'{method}_task{ti}.pt')
                records.append({'task':ti,'pseudo_features':count,'encoder_epochs':0})
        else:
            pipe.make_joint=lambda model,_x,_raw,ids,*args: task_joint[tuple(ids.tolist())].copy()
            empty=np.empty((0,raw.shape[1],raw.shape[2]),np.float32)
            records=pipe.fit_cbm_condition(x,y,empty,np.empty(0,np.int64),raw,empty,train,DEVICE,
                condition=method,warmstart=False,joint_training=False,use_distillation=False,staged_training=False,
                use_concept_bottleneck=method!=METHODS[2], use_pseudo_features=method!=METHODS[1],
                use_concept_distillation=method!=METHODS[3],pseudo_generation='pooled_shift')
            if method in (METHODS[1],METHODS[3]):
                first=torch.load(dest/f'{method}_task1.pt',map_location='cpu',weights_only=False)
                for key2 in ('projector','classifier'):
                    assert all(torch.equal(t,ck[key2][k]) for k,t in first[key2].items()), f'Task1 RNG mismatch: {method} {key2}'
        elapsed=time.perf_counter()-start
        last=torch.load(dest/f'{method}_task{len(tasks)}.pt',map_location='cpu',weights_only=False)
        for k,t in last['encoder'].items(): assert torch.equal(t,ck['encoder'][k])
        info={**manifest,'status':'TRAINING_SEALED_TEST_NOT_READ','method':method,'protocol_id':protocol['protocol_id'],
            'elapsed_seconds':elapsed,'reused_encoder_training_seconds':manifest['elapsed_seconds'],
            'reused_encoder_training_seconds_note':'Original full pipeline training time; includes CBM fitting, not encoder-only time.',
            'shared_audit_cache_seconds':audit_seconds,'peak_gpu_allocated_bytes_training':torch.cuda.max_memory_allocated(),
            'source_checkpoint':audit['source_checkpoint'],'encoder_retrained':False,'all_training_rows_latent_equality':True,
            'task1_cbm_head_exact_full':method in (METHODS[1],METHODS[3]),'test_arrays_loaded':False,'test_forwards':0,'completed_unix':time.time()}
        write(dest/'training_task_records.json',records)
        write(dest/'run_manifest.json',info)
        (dest/'REPORT.md').write_text(f'# {method} / {dataset} / run {run}\n\nTraining sealed; test not read.\n\nModel seed {seed}; class order {order}. Frozen mean encoder reused after all-row equality audit.\n\nNew fitting: {elapsed:.3f} seconds on {info["device"]}. Raw replay: 0. Root REPORT.md supplies paired statistics.\n',encoding='utf-8')
        print(f'SEALED {dataset} run={run} {method} seconds={elapsed:.2f}',flush=True)
    pipe.make_joint=original_joint

def evaluator():
    path=ROOT/'experiments/baselines/tscil_eight_method_qiao_extension_v1/evaluate_eight_methods_v1.py'
    spec=importlib.util.spec_from_file_location('mean_ablation_metrics',path)
    e=importlib.util.module_from_spec(spec);sys.modules[spec.name]=e;spec.loader.exec_module(e)
    return e

def evaluate():
    assert read(OUT/'training_complete.json')['groups']==96
    for d in shared.DATASETS:
        for r in range(1,9):
            for m in METHODS:
                assert read(OUT/'training'/m/d/f'run_{r:02d}'/'run_manifest.json')['status']=='TRAINING_SEALED_TEST_NOT_READ'
    e=evaluator();torch.set_num_threads(4)
    protocol=read(OUT/'protocol_locked.json')
    manifest_path=OUT/'evaluation_manifest.json'
    if manifest_path.exists(): raise FileExistsError('Evaluation phase already opened; inspect saved results before any recovery.')
    write(manifest_path,{'status':'EVALUATING','started_unix':time.time(),'training_groups':96,'all_training_complete_before_test':True})
    summaries=read(BASE/'test_evaluation/new_acbm_run_summaries.json')
    for row in summaries:
        row['method']=FULL;row['identity']='read_only_completed_mean_baseline'
    taskrows=[];resources=[]
    with (BASE/'test_evaluation/task_metrics.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['method']=='ACBM-CfC-full':
                row['method']=FULL;taskrows.append(row)
    with (BASE/'test_evaluation/resource_ledger.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['method']=='ACBM-CfC-full':
                row['method']=FULL;resources.append(row)
    pipe=shared.load_pipeline();pipe.b.SequenceClassifier=shared.mean_model_class()
    def state_for(method,dataset,channels,classes,seen,ck):
        model=build_classifier('CfC',channels,48,classes).to(DEVICE)
        model.load_state_dict(ck['encoder'],strict=True);model.eval()
        if method==METHODS[0]: return ('ridge',model,ck['ridge'])
        projector=None
        if ck['projector'] is not None:
            projector=torch.nn.Linear(56,8*len(seen),bias=False).to(DEVICE)
            projector.load_state_dict(ck['projector'],strict=True);projector.eval()
        dim=8*len(seen) if projector is not None else 56
        head=torch.nn.Linear(dim,len(seen)).to(DEVICE)
        head.load_state_dict(ck['classifier'],strict=True);head.eval()
        return ('acbm',model,projector,head)
    def logits_for(method,dataset,state,x,raw,y,seen,signal_stats=None):
        start=time.perf_counter()
        model=state[1];ids=np.arange(len(y))
        z=pipe.extract_cfc_latent(model,x,ids,DEVICE)
        if state[0]=='ridge':
            # Match V3 test evaluation: float32 GPU matmul with intercept.
            with torch.no_grad():
                zz=torch.from_numpy(np.concatenate([z,np.ones((len(z),1),np.float32)],axis=1)).to(DEVICE)
                logits=(zz@torch.as_tensor(state[2],device=DEVICE)).cpu().numpy()
        else:
            adapter={'uci_har':'uci_har','wisdm_local_6class':'wisdm','uwave':'uwave'}[dataset]
            sig=shared.describe(adapter,raw)[0];sm,ss=signal_stats
            sig=np.clip((sig-sm)/(ss+1e-6),-6,6).astype(np.float32)
            zz=torch.from_numpy(np.concatenate([z,sig],axis=1)).to(DEVICE)
            with torch.no_grad():
                cc=torch.sigmoid(state[2](zz)) if state[2] is not None else zz
                logits=state[3](cc).cpu().numpy()
        return logits,time.perf_counter()-start
    # Reuse exact published metrics routine; adapt only checkpoint schema and optional projector.
    import inspect
    source=inspect.getsource(e.evaluate_run)
    source=source.replace('if method.startswith("ACBM-"):', 'if True:')
    source=source.replace('([ck[k] for k in ("encoder", "projector", "classifier")] if method.startswith("ACBM-")\n                       else [ck["model"]])', '[ck[k] for k in ("encoder", "projector", "classifier") if ck.get(k) is not None]')
    exec(compile(source,'<shared_metric_evaluation>','exec'),e.__dict__)
    e.model_for_condition=state_for;e.evaluate_logits=logits_for
    e.task_checkpoint_path=lambda method,folder,ti:folder/f'{method}_task{ti}.pt'
    for m in METHODS:e.METHOD_TO_ROOT[m]=OUT/'training'/m
    for dataset in shared.DATASETS:
        raw,y=e.load_test_data(dataset)
        print(f'TEST_OPEN {dataset} rows={len(y)} after all 96 fits',flush=True)
        for run in range(1,9):
            for method in METHODS:
                folder=OUT/'training'/method/dataset/f'run_{run:02d}'
                # Temporary in-memory augmentation of ridge checkpoints for generic resource accounting.
                original_load=e.torch.load
                def load_ck(*args,**kwargs):
                    ck=original_load(*args,**kwargs)
                    if 'ridge' in ck:
                        w=torch.from_numpy(ck['ridge'][:-1].T.copy());b=torch.from_numpy(ck['ridge'][-1].copy())
                        ck['classifier']={'weight':w,'bias':b};ck['projector']=None
                    return ck
                e.torch.load=load_ck
                try: summary,tasks,matrix,res=e.evaluate_run(protocol,dataset,method,run,raw,y)
                finally:e.torch.load=original_load
                summaries.append(summary);taskrows.extend(tasks)
                # Fill an explicit resource ledger from actual persisted state, not estimates.
                info=read(folder/'run_manifest.json')
                for rr in res:
                    ti=rr['task'];ck=original_load(folder/f'{method}_task{ti}.pt',map_location='cpu',weights_only=False)
                    statsbytes=sum(np.asarray(v).nbytes for v in ck.get('class_means',{}).values())
                    if ck.get('signal_stats') is not None:statsbytes+=sum(np.asarray(v).nbytes for v in ck['signal_stats'])
                    statsbytes+=sum(np.asarray(v).nbytes for pair in ck.get('profiles',{}).values() for v in pair)
                    statsbytes+=16*raw.shape[-1]
                    rr.update(raw_replay_windows=0,raw_replay_window_bytes=0,class_and_normalization_statistics_bytes=statsbytes,
                        peak_gpu_memory_train_bytes=info['peak_gpu_allocated_bytes_training'],device=info['device'],
                        shared_audit_cache_seconds=info['shared_audit_cache_seconds'],encoder_retrained=False,
                        budget_note='Incremental new fitting time excludes reused backbone and shared audit/cache; no equal-compute claim')
                resources.extend(res)
                write(OUT/'evaluation_runs'/method/dataset/f'run_{run:02d}.json',{'summary':summary,'tasks':tasks,'matrix':matrix,'resources':res})
                print(f'EVALUATED {dataset} {run} {method} macro={summary[METRICS[0]]:.5f}',flush=True)
        del raw,y
    for rr in resources:
        if rr['method']==FULL:
            folder=BASE/'training'/rr['dataset']/f'run_{int(rr["run_index"]):02d}'
            rr.update(device=read(folder/'run_manifest.json')['device'],encoder_retrained=False,budget_note='Historical full training time, includes backbone; read-only metrics reuse')
    for row in summaries:
        d,m,r=row['dataset'],row['method'],int(row['run_index'])
        selected=sorted([t for t in taskrows if t['dataset']==d and t['method']==m and int(t['run_index'])==r],key=lambda t:int(t['task_index']))
        for i,t in enumerate(selected,1):row[f'A_{i}']=float(t['qiao_A_i'])
        row['model_seed']=shared.MODEL_SEEDS[r-1];row['class_order_seed']=shared.ORDER_SEEDS[r-1]
    write(OUT/'run_summaries.json',summaries)
    e.write_csv(OUT/'task_metrics.csv',taskrows);e.write_csv(OUT/'resource_ledger.csv',resources)
    aggregate(e,summaries,resources)
    after=snapshot();before=read(OUT/'protected_before.json')
    assert before==after,'Read-only source artifact drift'
    write(OUT/'protected_verification.json',{'passed':True,'files':len(before),'all_sha256_unchanged':True})
    write(manifest_path,{'status':'COMPLETE','new_runs':96,'reused_full_runs':24,'new_task_checkpoints':320,
        'full_test_forwards':0,'all_training_complete_before_test':True,'finished_unix':time.time()})

def aggregate(e,summaries,resources):
    methods=[FULL]+METHODS;table=[];contrasts=[]
    for d in shared.DATASETS:
        metrics=METRICS+[f'A_{i}' for i in range(1,5 if d=='uwave' else 4)]
        for m in methods:
            rows=[r for r in summaries if r['dataset']==d and r['method']==m];assert len(rows)==8
            row={'dataset':d,'method':m,'n_runs':8}
            for k in metrics:
                vals=[r[k] for r in rows];row[k+'_mean']=float(np.mean(vals));row[k+'_sd']=e.sample_sd(vals)
            table.append(row)
        family=[]
        for k in metrics:
            taskfamily=[]
            for ci,(a,b) in enumerate(CONTRASTS,1):
                aa=sorted([r for r in summaries if r['dataset']==d and r['method']==a],key=lambda r:r['run_index'])
                bb=sorted([r for r in summaries if r['dataset']==d and r['method']==b],key=lambda r:r['run_index'])
                assert all(x['class_order']==z['class_order'] and x['model_seed']==z['model_seed'] for x,z in zip(aa,bb))
                row={'dataset':d,'contrast_id':ci,'method_a':a,'method_b':b,'metric':k,
                    'per_run_difference_pp':[100*(x[k]-z[k]) for x,z in zip(aa,bb)],**e.paired_stats([r[k] for r in aa],[r[k] for r in bb])}
                if k in METRICS:family.append(row);row['holm_family']=d+':six_metrics_five_contrasts';row['holm_family_size']=30
                else:taskfamily.append(row);row['holm_family']=d+':'+k;row['holm_family_size']=5
                contrasts.append(row)
            if taskfamily:e.holm_adjust(taskfamily)
        e.holm_adjust(family)
    e.write_csv(OUT/'method_summary.csv',table);e.write_csv(OUT/'paired_contrasts.csv',contrasts)
    report(table,contrasts,resources)

def report(table,contrasts,resources):
    lines=['# 均值池化主线：FeTrIL 对齐与组件消融','',
        '完成：96 组新读出训练、320 个任务检查点评估；完整 mean ACBM 的 24 组结果只读复用。每条件每数据集 n=8；模型种子 11/22/33/44/55/66/77/88 与类序种子 101/202/303/404/505/606/707/808 按下标配对，非交叉设计。',
        '', '## 协议与证据边界','',
        '协议在新训练前锁定。全部使用 src/trunk/acbm_model.py 全时间步等权均值，0 个注意力参数；冻结首任务 CfC-48，复用原 mean 基线的同种子检查点。24 份 representation_audits 逐样本验证全部训练/验证行的恢复表征逐位一致，输入及描述符统计量精确一致；no-pseudo/no-kd 的首任务投影器与分类器也逐张量精确等于 full。原基线、paper_sync/2026-12-03 及读取的历史实现均只读，见 protected_verification.json。',
        '固定拆分与类序沿用父协议；UCI-HAR/WISDM 验证集选首任务检查点，UWave 固定12轮末检查点。新增部分只训练读出：投影器100轮、分类器300轮，Adam lr=0.05、L1=0.0007，无早停、选参或测试驱动重试；所有负结果保留。测试数组在全部96组封存后才在单一评估阶段解码，每个任务检查点评估一次。官方测试集已有历史接触，本轮不是盲测。',
        'FeTrIL 保留 V3 ridge λ=0.1（48维，无描述符/瓶颈）；no-cbm 按指定使用56维联合特征与L1稀疏头。因此 no-cbm−FeTrIL 同时包含描述符、最近类选择几何与分类器差异，属于描述符相关系统差值。no-kd−no-cbm 保持同稀疏分类器/56维原始联合空间/伪特征规则，比较有监督概念投影整套模块（含维度改变）；full−no-kd 比较 β=1 与 β=0；full−no-pseudo 比较旧类伪特征。请求的条件是5组定向组件对照，尚非完整2×2因子设计，未估计交互作用。',
        '指标定义直接复用 paper_sync 源评估器 metric_bundle/evaluate_run：A_i 为已见任务子集准确率等权平均（任务内部按样本）；F_T 为旧任务在此前边界最佳准确率减末边界准确率的均值；class_average_forgetting 对旧类逐类同样计算，允许负值。下表均为百分数/百分点，CSV保留0–1比例。样本SD；双侧95%配对t区间为边际区间。每数据集6项主要指标×5对照共30项为Holm家族；A_i每数据集/任务另成5项家族。', '']
    for d in shared.DATASETS:
        lines += [f'## {d}：均值 ± 样本SD','', '|条件|末任务全部类 %|旧类 %|新类 %|类遗忘 pp|Qiao A_T %|Qiao F_T pp|','|---|---:|---:|---:|---:|---:|---:|']
        for row in table:
            if row['dataset']==d:lines.append('|'+row['method']+'|'+'|'.join(f'{100*row[k+"_mean"]:.3f} ± {100*row[k+"_sd"]:.3f}' for k in METRICS)+'|')
        lines += ['', '|条件|A1 %|A2 %|A3 %|A4 %|','|---|---:|---:|---:|---:|']
        for row in table:
            if row['dataset']==d:lines.append('|'+row['method']+'|'+'|'.join(f'{100*row[f"A_{i}_mean"]:.3f} ± {100*row[f"A_{i}_sd"]:.3f}' if f'A_{i}_mean' in row else 'NA' for i in range(1,5))+'|')
        lines += ['', '|对比（前减后）|指标|差值 pp|双侧95% CI pp|p|Holm p|','|---|---|---:|---:|---:|---:|']
        for r in contrasts:
            if r['dataset']==d and r['metric'] in METRICS:
                lines.append(f'|{r["contrast_id"]}: {r["method_a"]} − {r["method_b"]}|{r["metric"]}|{100*r["paired_mean_difference"]:+.3f}|[{100*r["ci95_low"]:+.3f}, {100*r["ci95_high"]:+.3f}]|{r["p_two_sided"]:.6g}|{r["p_holm"]:.6g}|')
    lines += ['', '## 描述符与概念瓶颈假说判定','',
        '预定判据：主要结局为末任务全部类宏准确率；正差、95%区间下界>0且Holm p<0.05视为该数据集上的正向支持；相反方向且区间上界<0且Holm p<0.05为反向证据，其余为证据不足。单一数据集上的结果只作条件性发现；跨数据集机制主张要求至少两个数据集同向证据。']
    for d in shared.DATASETS:
        for ci,label in [(3,'描述符相关系统差值'),(4,'无蒸馏概念瓶颈模块'),(5,'概念蒸馏')]:
            r=next(x for x in contrasts if x['dataset']==d and x['contrast_id']==ci and x['metric']==METRICS[0])
            verdict='正向支持' if r['ci95_low']>0 and r['p_holm']<.05 else '反向证据，正向假说未获支持' if r['ci95_high']<0 and r['p_holm']<.05 else '证据不足，正向假说未确立'
            lines.append(f'- {d}，{label}：{100*r["paired_mean_difference"]:+.3f} pp，95% CI [{100*r["ci95_low"]:+.3f}, {100*r["ci95_high"]:+.3f}]，Holm p={r["p_holm"]:.6g}；{verdict}。'+('该对照含分类器差异，描述符本身的因果假说仍待相同头对照。' if ci==3 else ''))
    support=[d for d in shared.DATASETS if any(x['dataset']==d and x['contrast_id']==4 and x['metric']==METRICS[0] and x['ci95_low']>0 and x['p_holm']<.05 for x in contrasts)]
    lines += ['', f'无蒸馏瓶颈模块在 {len(support)}/3 数据集达到上述正向支持判据（{", ".join(support) or "无"}）。所有方向、零效应与反向结果均保留；描述符本身的净因果效应未被本设计单独识别。',
        '', '## 资源账本','', '|数据集|条件|参数数|末检查点字节（均值）|持久张量+统计字节（均值）|原始回放窗口|训练秒/运行 均值±SD|设备|', '|---|---|---:|---:|---:|---:|---:|---|']
    for d in shared.DATASETS:
        for m in [FULL]+METHODS:
            rs=[r for r in resources if r['dataset']==d and r['method']==m and int(r['task'])==(4 if d=='uwave' else 3)]
            seconds=[float(r['training_seconds']) for r in rs]
            persistent=[float(r['persistent_state_tensor_bytes'])+float(r['class_and_normalization_statistics_bytes'] or 0) for r in rs]
            lines.append(f'|{d}|{m}|{np.mean([float(r["parameter_count"]) for r in rs]):.0f}|{np.mean([float(r["checkpoint_serialized_bytes"]) for r in rs]):.0f}|{np.mean(persistent):.0f}|0|{np.mean(seconds):.3f} ± {np.std(seconds,ddof=1):.3f}|{rs[0]["device"]}|')
    lines += ['', '新条件训练秒数仅计实际新增读出拟合，原full包含骨干训练，二者计算预算不同；逐运行resource_ledger另列共享恢复审计/特征缓存耗时及峰值GPU分配。持久张量含已冻结首任务辅助头；ridge按实际持久权重计参数。末检查点容器字节与额外规范化元数据分开，原full检查点身份不改写。MACs未测，记NA；GPU小时来自实测训练时长，并非FLOPs。共享表征缓存是本轮运行工作集，按任务切片进入拟合，不作为任何条件的持久回放记忆。',
        '复现：python -B src/trunk/run_acbm_mean_ablation_and_fetril_20261203.py --all。逐运行任务记录、恢复审计、检查点及完整矩阵见training/、representation_audits/、evaluation_runs/。论文正文与同步目录未写入。','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--all',action='store_true');parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--dataset',choices=shared.DATASETS);parser.add_argument('--run-index',type=int);args=parser.parse_args()
    prepare()
    if args.prepare:return
    if args.dataset:
        run_pair(args.dataset,args.run_index);return
    if not args.all:parser.error('choose --all, --prepare or --dataset/--run-index')
    completed=0
    for d in shared.DATASETS:
        for run in range(1,9):
            log=OUT/'logs'/f'{d}_run_{run:02d}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a',encoding='utf-8') as f:
                subprocess.run([sys.executable,'-B',__file__,'--dataset',d,'--run-index',str(run)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
            completed+=4
            write(OUT/'progress.json',{'phase':'TRAINING','completed':completed,'total':96,'dataset':d,'run_index':run})
            print(f'COMPLETE {completed}/96 {d} run={run}',flush=True)
    write(OUT/'training_complete.json',{'groups':96,'task_checkpoints':320,'test_read':False,'completed_unix':time.time()})
    evaluate()
    print('COMPLETE: 96 new runs, read-only full baseline, all tables and report',flush=True)

if __name__=='__main__':main()
