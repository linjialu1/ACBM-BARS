"""E1+E2: immutable source adapters, locked budgets, sealed train/evaluate phases."""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'.local_packages'), str(ROOT), str(ROOT/'src')]
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]='4'
import argparse, copy, csv, hashlib, importlib.util, inspect, itertools, json, math, random, time, traceback, zipfile
import numpy as np
np.linalg.lstsq(np.eye(1),np.ones(1),rcond=None)
import torch
from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

OUT=ROOT/'experiments/baselines/unified_mean_baselines_convergence_20261204'
BASE=shared.PROTOCOL_DIR
ABL=ROOT/'experiments/baselines/acbm_mean_ablation_and_fetril_20261203'
EXT=ROOT/'experiments/baselines/tscil_eight_method_qiao_extension_v1'
CLASSIC=shared.PARENT_DIR/'run_classic_baselines_v3.py'
METHODS=['FT-CfC','EWC-CfC','LwF-CfC','ER-CfC','DER++-CfC','FeTrIL-CfC','PASS-CfC-TS','DT2W-CfC-TS','MIND-CfC-TS','Joint-CfC']
DATASETS=shared.DATASETS
METRICS=['final_all_seen_class_macro_accuracy','final_old_class_macro_accuracy','final_new_class_macro_accuracy','class_average_forgetting','qiao_A_T','qiao_F_T']
PHASE='PREPARE'
BUDGET='A'
ACTIVE=None
TRAIN_CACHE={}
READS=set()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    def clean(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [clean(v) for v in x]
        if isinstance(x,np.generic):return clean(x.item())
        if isinstance(x,float) and not math.isfinite(x):return None
        return x
    shared.write_json(Path(p),clean(v))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def csvwrite(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def display(m):return m+'-mean'
def rdir(b,m,d,r):return OUT/b/'training'/m/d/f'run_{r:02d}'
def history_path(b,m,d,r):return OUT/b/'curves'/display(m)/d/f'run_{r:02d}_history.csv'

def gate(event,args):
    if PHASE!='TRAIN' or event!='open' or not isinstance(args[0],(str,bytes)):return
    p=os.fsdecode(args[0]).replace('\\','/').lower()
    if '/data/' not in p:return
    if '/test/' in p or '_test.' in p or '_test_' in p:
        raise RuntimeError('PHASE1_TEST_FILE_ACCESS_BLOCKED: '+p)
    READS.add(p)
sys.addaudithook(gate)
_zipopen=zipfile.ZipFile.open
def guarded_zipopen(self,name,*a,**kw):
    n=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
    if PHASE=='TRAIN' and '/raw/phone/accel/data_' in n:
        members=sorted(x for x in self.namelist() if '/raw/phone/accel/data_' in x and x.endswith('_accel_phone.txt'))
        heldout=set(sorted(int(Path(x).name.split('_')[1]) for x in members)[::5])
        assert int(Path(n).name.split('_')[1]) not in heldout,'PHASE1_WISDM_TEST_SUBJECT_BLOCKED'
        READS.add(n)
    return _zipopen(self,name,*a,**kw)
zipfile.ZipFile.open=guarded_zipopen

def snapshot():
    files=[ROOT/'AGENTS.md',ROOT/'admin/MAIN_TRUNK.md',ROOT/'admin/MIGRATION_MAP.md',Path(shared.__file__),ROOT/'src/trunk/acbm_model.py',CLASSIC,ROOT/'src/trunk/descriptors.py',ROOT/'src/trunk/acbm_interface.py']
    for folder in (shared.PARENT_DIR,EXT,BASE,ABL):
        files.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files.extend(shared.SPLIT_DIR.glob('*fixed_split.npz'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}
def verify_protected():
    before=read(OUT/'protected_before.json')
    changed=[p for p,h in before.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    write(OUT/'protected_verification.json',{'passed':not changed,'files':len(before),'changed':changed,'checked_unix':time.time()})
    assert not changed,changed
def check_lock():
    p=OUT/'protocol_locked.json';lock=read(p)
    assert sha(p)==(OUT/'protocol_locked.json.sha256').read_text().split()[0]
    assert sha(__file__)==lock['runner_sha256']
    for p,h in lock['source_sha256'].items():assert sha(ROOT/p)==h,p
    for d,p in lock['split_paths'].items():assert sha(p)==lock['split_sha256'][d]
    return lock

def make_model(pipeline,dataset,n_channels,n_classes,seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=build_classifier('CfC',n_channels,48,n_classes)
    if ACTIVE=='PASS-CfC-TS':model.rotation_head=torch.nn.Linear(48,4)
    assert not any('attention' in k for k in model.state_dict())
    assert model.pooling=='mean'
    return model.to('cuda')

def record_epoch(model,x,y,ids,seen,logs,task,epoch,va,vl,phase='fit'):
    ta,tl,_=AD.eval_model(model,x,y,ids,seen)
    row={'task':task,'epoch':epoch,'phase':phase,'train_loss':tl,'train_acc':ta,'val_loss':vl,'val_macro_acc':va,
         'validation_seen_macro_accuracy':va,'validation_loss':vl,'train_loss_definition':'post_epoch_current_training_pool_CE','train_acc_definition':'class_macro',
         'val_role':'diagnostic_only' if CONTEXT['dataset']=='uwave' else 'checkpoint_and_stopping'}
    assert all(np.isfinite(row[k]) for k in ('train_loss','train_acc','val_loss','val_macro_acc'))
    logs.append(row)
    csvwrite(history_path(BUDGET,ACTIVE,CONTEXT['dataset'],CONTEXT['run']),logs)
    print(f"EPOCH {BUDGET} {ACTIVE} {CONTEXT['dataset']} {CONTEXT['run']} task={task} epoch={epoch} train={tl:.5f} val={vl:.5f}",flush=True)

def adapt_sources(ad):
    # Read-only reuse of historical method equations; every replacement is counted.
    def replace(s,a,b,n=1):
        assert s.count(a)==n,(a,s.count(a));return s.replace(a,b)
    s=inspect.getsource(ad.train_epochs)
    s=replace(s,'fixed=dataset=="uwave";max_epochs=12;actual=0',
              'fixed=dataset=="uwave";max_epochs=(12 if BUDGET=="A" else (50 if fixed else 80));actual=0')
    s=replace(s,'        logs.append({"task":task,"epoch":epoch,"validation_seen_macro_accuracy":va,"validation_loss":vl})',
              '        record_epoch(model,x,y,train_ids,seen,logs,task,epoch,va,vl)')
    s=replace(s,'if va-tracker_acc>=0.005 or tracker_loss-vl>=0.001:',
              'if va-tracker_acc >= (0.005 if BUDGET=="A" else 0.002) or tracker_loss-vl >= (0.001 if BUDGET=="A" else 0.0005):')
    s=replace(s,'if not fixed and epoch>=3 and stagnant>=2:break',
              'if not fixed and epoch >= (3 if BUDGET=="A" else 12) and stagnant >= (2 if BUDGET=="A" else 10):break')
    mind=inspect.getsource(ad._train_mind_task)
    mind=replace(mind,'    epochs = 9\n    if dataset == "uwave": epochs = 12',
                 '    fixed = dataset == "uwave"\n    epochs = 9 if BUDGET=="A" else (47 if fixed else 77)\n    tracker_acc=-1.;tracker_loss=float("inf");stagnant=0')
    mind=replace(mind,'        logs.append({"task": task, "epoch": epoch, "validation_seen_macro_accuracy": va, "validation_loss": vl, "phase": "MIND_free_weight_fit"})',
                 '        record_epoch(model,x,y,train_ids,seen,logs,task,epoch,va,vl,"MIND_free_weight_fit")')
    mind=replace(mind,'        if (va, -vl) > best_key:', '        if fixed or (va, -vl) > best_key:')
    mind=replace(mind,'        actual = epoch',
                 '        actual = epoch\n        if va-tracker_acc>=0.002 or tracker_loss-vl>=0.0005:\n            tracker_acc=max(tracker_acc,va);tracker_loss=min(tracker_loss,vl);stagnant=0\n        else:stagnant+=1\n        if BUDGET=="B" and not fixed and epoch>=12 and stagnant>=10:break')
    mind=replace(mind,'        logs.append({"task": task, "epoch": epochs + epoch, "validation_seen_macro_accuracy": va, "validation_loss": vl, "phase": "MIND_self_distillation"})',
                 '        record_epoch(model,x,y,train_ids,seen,logs,task,actual+epoch,va,vl,"MIND_self_distillation")')
    mind=replace(mind,'"actual_epochs": epochs + 3, "selected_epoch": selected',
                 '"actual_epochs": actual + 3, "selected_epoch": actual + 3, "free_fit_selected_epoch": selected')
    run=inspect.getsource(ad.train_run)
    run=replace(run,'"LOCKED_BEFORE_EXTENSION_TRAINING"','"LOCKED_BEFORE_UNIFIED_MEAN_TRAINING"')
    run=replace(run,'(HERE/"protocol_locked.json.sha256")','(OUT/"protocol_locked.json.sha256")')
    run=replace(run,'pipeline.b.SequenceClassifier=pipeline.TemporalAttentionSequenceClassifier','pipeline.b.SequenceClassifier=shared.mean_model_class()')
    # Stable metadata is written by the wrapper after the source run seals.
    return {'train_epochs':s,'_train_mind_task':mind,'train_run':run}

AD=load_module('unified_mean_readonly_adapters',EXT/'run_adapted_methods_v1.py')
SOURCES=adapt_sources(AD)
CONTEXT={}
AD.METHODS=METHODS
AD.make_model=make_model
AD.shared=shared
AD.PROTOCOL=OUT/'protocol_locked.json'
AD.OUT=OUT
AD.record_epoch=record_epoch
for source in SOURCES.values():exec(compile(source,'<unified_mean_locked_adapter>','exec'),AD.__dict__)

def prepare():
    assert not OUT.exists(),str(OUT)
    parent=read(BASE/'protocol_locked.json')
    source_paths=[Path(__file__),Path(shared.__file__),ROOT/'src/trunk/acbm_model.py',CLASSIC,EXT/'run_adapted_methods_v1.py',EXT/'evaluate_eight_methods_v1.py',shared.PIPE,ROOT/'src/trunk/descriptors.py',ROOT/'src/trunk/acbm_interface.py']
    lock={'protocol_id':'unified-mean-baselines-convergence-20261204','status':'LOCKED_BEFORE_UNIFIED_MEAN_TRAINING','locked_unix':time.time(),
          'datasets':parent['datasets'],'class_incremental_setup':parent['class_incremental_setup'],
          'model_seeds':shared.MODEL_SEEDS,'order_seeds':shared.ORDER_SEEDS,
          'split_paths':{d:str(shared.SPLIT_DIR/(s+'_fixed_split.npz')) for d,s in zip(DATASETS,['uci_har','wisdm','uwave'])},
          'split_sha256':{d:sha(shared.SPLIT_DIR/(s+'_fixed_split.npz')) for d,s in zip(DATASETS,['uci_har','wisdm','uwave'])},
          'methods':[display(m) for m in METHODS],'new_training_runs':480,'reused_fetril':False,
          'model':{'factory':'src.trunk.acbm_model.build_classifier','kind':'CfC','hidden_size':48,'pooling':'all states arithmetic mean; zero parameters','assert_no_attention_on_every_construction':True},
          'budgets':{'A':{'max_epochs':12,'min_epochs':3,'patience':2,'min_delta_acc':0.005,'min_delta_loss':0.001,'uwave_fixed_epochs':12},
                     'B':{'max_epochs':80,'min_epochs':12,'patience':10,'min_delta_acc':0.002,'min_delta_loss':0.0005,'uwave_fixed_epochs':50}},
          'checkpoint_rule':'UCI/WISDM lexicographic max(val_macro,-val_loss), earlier exact tie; stopping uses significant improvement in EITHER metric with running maxima/minima. UWave last predetermined epoch. No validation hyperparameter search.',
          'optimizer':{'type':'Adam','lr':0.001,'weight_decay':0.,'batch_size':128,'clip_grad_norm':5.},
          'preprocessing':parent['preprocessing'],'normalization':'float64 Task-1 train-only channel mean/std+1e-6; normalized input float32, exactly as existing mean runs',
          'losses':'Historical source equations unchanged: EWC lambda10 sample-Fisher32/class; LwF T2 lambda1; ER CE current+all-buffer CE; DER++ current CE+0.5 replay CE+0.5 MSE saved logits; FeTrIL shift nearest cosine class+ridge0.1; PASS rotation+10 feature KD+10 prototype; DT2W 0.01 SoftDTW24steps+T2 KD+10 prototype.',
          'replay':'min(20,available train windows) per class without replacement. UWave has only 12/class: retain all 12; no duplication. Float32 normalized raw windows, original row IDs, int64 labels; DER++ also stores float32 historical logits. Exact component nbytes and serialized bytes reported.',
          'MIND':'A:9 free-fit+3 self-distillation (12 total; fixes historical UWave15). B:free-fit max77 (UWave47), validation early stopping min12/patience10, then exactly3 distillation epochs. UWave free-fit last epoch. Returned model is final distillation state. Historical allocation/mask equations retained, including task-dependent allocation denominator; this is an adapter, not an official reproduction.',
          'Joint':'Cumulative all-seen train rows, same sequential warm-start and Adam state as historical Joint; report as offline cumulative joint reference.',
          'curves':'Every task epoch: post-epoch unregularized CE on its fitting pool and class-macro train acc; seen-class val CE/macro. Curves aggregate available runs without carrying stopped values; n shown; sample SD ddof1. Objective curves are not compared as if identical losses.',
          'convergence_diagnostic':'Per run/task last min(10,n) train-CE linear slope and relative drop; plateau if abs(slope)/max(meanCE,1e-8)<=0.01 and abs(first-last)/max(abs(first),1e-8)<=0.05. Descriptive precommitted criterion; no checkpoint or budget changes. At max budget with falling loss report NOT_PLATEAU.',
          'test_isolation':'Phase1 audit denies official test paths and WISDM held-out accel member decoding. WISDM shared zip containers may be read but test subject raw files remain unopened. All480 runs+checkpoint hashes sealed in training_complete.json test_read=false before Phase2. Exactly one evaluation phase, cached checkpoint results, no adaptive retraining after test.',
          'references':{'ACBM-Direct':str(ABL/'run_summaries.json'),'ACBM-Concept':str(BASE/'test_evaluation/new_acbm_run_summaries.json')},
          'statistics':{'n':8,'metrics':METRICS,'contrast_direction':'baseline minus reference; percentage points; positive accuracy favors baseline, negative forgetting favors baseline',
                        'families':'one family per dataset, pooled over BOTH budgets, 10 methods x2 references x6 metrics x2 budgets = k240; paired B-A 10 methods x6 metrics =60 additional tests in SAME family => k300. All t p Holm corrected once per dataset (single table). Marginal two-sided95% paired t CIs; df7.',
                        'wilcoxon':'Exact sign enumeration of average ranks on nonzero paired differences (zeros discarded); ties allowed via ranks; two-sided probability |W+-sumranks/2| >= observed; all zeros p1. Raw p only.'},
          'limits':['ACBM references retain original 12-epoch Task1 frozen encoders; B contrasts assess additional optimization budget and are performance contrasts, not equal-compute claims.','Same architecture, not identical learned representation after end-to-end training; random auxiliary PASS head adds parameters.','Historical official-test exposure acknowledged. Fixed hyperparameters, no post-test ranking preservation.','Model/order seeds paired, not crossed. Method-specific state, replay and compute budgets differ.'],
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths},'runner_sha256':sha(__file__),
          'transformed_sources':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in SOURCES.items()}}
    assert parent['class_incremental_setup']['class_order_generation_seeds']==shared.ORDER_SEEDS
    assert parent['class_incremental_setup']['model_initialization_seeds']==shared.MODEL_SEEDS
    reference_checks=[]
    for d in DATASETS:
        key='uwave' if d=='uwave' else 'uci_har_and_wisdm'
        for r in range(1,9):
            order=parent['class_incremental_setup']['class_orders'][key][r-1]
            assert sorted(order)==list(range(parent['datasets'][d]['classes']))
            a=read(BASE/'training'/d/f'run_{r:02d}'/'run_manifest.json')
            direct=read(ABL/'training/ACBM-mean-no-cbm'/d/f'run_{r:02d}'/'run_manifest.json')
            for man in (a,direct):
                assert man['pooling']=='mean' and man['class_order']==order and man['model_seed']==shared.MODEL_SEEDS[r-1]
                assert man['input_mean_task1']==a['input_mean_task1'] and man['input_denom_task1']==a['input_denom_task1']
            ck=torch.load(BASE/'training'/d/f'run_{r:02d}'/'ACBM-CfC-full_task1.pt',map_location='cpu',weights_only=False)
            assert not any('attention' in k for k in ck['encoder'])
            reference_checks.append({'dataset':d,'run_index':r,'model_seed':shared.MODEL_SEEDS[r-1],'order_seed':shared.ORDER_SEEDS[r-1],
                                     'class_order':order,'normalization_exact':True,'mean_state_confirmed':True})
    lock['reference_preflight']=reference_checks
    OUT.mkdir(parents=True)
    write(OUT/'protected_before.json',snapshot())
    for k,v in SOURCES.items():(OUT/(k+'_adapted_source.txt')).write_text(v,encoding='utf-8')
    write(OUT/'protocol_locked.json',lock)
    (OUT/'protocol_locked.json.sha256').write_text(sha(OUT/'protocol_locked.json')+'  protocol_locked.json\n',encoding='ascii')
    write(OUT/'progress.json',{'status':'LOCKED','completed':0,'total':480})
    (OUT/'REPORT.md').write_text('# E1 + E2 unified mean baselines\n\nProtocol locked before training. Status: PENDING_TRAINING. No test results.\n',encoding='utf-8')
    verify_protected()
    print('LOCKED 480 new runs; 1600 task checkpoints; test closed',flush=True)

_train_loader=shared.load_train_data
def cached_train_data(dataset):
    if dataset not in TRAIN_CACHE:TRAIN_CACHE[dataset]=_train_loader(dataset)
    return TRAIN_CACHE[dataset]
shared.load_train_data=cached_train_data

def tensorbytes(v):
    if isinstance(v,torch.Tensor):return v.numel()*v.element_size()
    if isinstance(v,np.ndarray):return v.nbytes
    if isinstance(v,dict):return sum(tensorbytes(x) for x in v.values())
    if isinstance(v,(list,tuple)):return sum(tensorbytes(x) for x in v)
    return 0

def train_one(b,m,d,r):
    global BUDGET,ACTIVE,CONTEXT,PHASE
    PHASE='TRAIN';BUDGET=b;ACTIVE=m;CONTEXT={'dataset':d,'run':r};AD.BUDGET=b
    folder=rdir(b,m,d,r)
    if (folder/'unified_seal.json').exists():
        seal=read(folder/'unified_seal.json')
        for p,h in seal['members'].items():assert sha(folder/p)==h,p
        return
    assert not folder.exists(),'Unsealed partial run; preserve and inspect before recovery: '+str(folder)
    AD.TRAIN_ROOT=OUT/b/'training'
    print(f'START {b} {display(m)} {d} run={r}',flush=True)
    AD.train_run(d,r,m)
    manifest=read(folder/'run_manifest.json')
    manifest.update(budget=b,pooling='mean',model_entry='src.trunk.acbm_model.build_classifier',display_method=display(m),
                    order_seed=shared.ORDER_SEEDS[r-1],test_read=False,epoch_selection=('fixed_final_12' if b=='A' else 'fixed_final_50') if d=='uwave' else 'validation_best',
                    runner_sha256=sha(__file__))
    write(folder/'run_manifest.json',manifest)
    resources=[]
    for p in sorted(folder.glob('task*.pt')):
        ck=torch.load(p,map_location='cpu',weights_only=False)
        assert not any('attention' in k for k in ck['model'])
        memory=ck['memory'];state=ck.get('method_state',{})
        resources.append({'task':ck['task'],'parameter_count':sum(v.numel() for v in ck['model'].values()),
                          'model_state_bytes':tensorbytes(ck['model']),'raw_replay_windows':sum(len(v['x']) for v in memory),
                          'raw_replay_window_bytes':sum(v['x'].nbytes for v in memory),'replay_label_bytes':sum(v['y'].nbytes for v in memory),
                          'replay_row_id_bytes':sum(v['ids'].nbytes for v in memory),'replay_logits_bytes':sum(v['logits'].nbytes if v['logits'] is not None else 0 for v in memory),
                          'replay_total_tensor_bytes':tensorbytes(memory),'ewc_state_bytes':tensorbytes(ck['ewc']),
                          'method_state_bytes':tensorbytes(state),'statistics_bytes':tensorbytes(ck['class_centers'])+tensorbytes(ck['normalization_mean'])+tensorbytes(ck['normalization_sd']),
                          'ridge_bytes':tensorbytes(ck['ridge']),'persistent_tensor_bytes':sum(tensorbytes(ck[k]) for k in ['model','memory','ewc','class_centers','normalization_mean','normalization_sd','ridge','method_state']),
                          'checkpoint_serialized_bytes':p.stat().st_size,'training_seconds':manifest['elapsed_seconds'],
                          'peak_gpu_allocated_bytes':manifest['peak_gpu_allocated_bytes'],'device':manifest['device'],
                          'epochs':ck['selected']['actual_epochs'],'selected_epoch':ck['selected']['selected_epoch']})
    write(folder/'resource_components.json',resources)
    members={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name not in ('run_artifact_seal.json','unified_seal.json')}
    write(folder/'run_artifact_seal.json',{'status':'SEALED','members':members,'protocol_sha256':sha(OUT/'protocol_locked.json')})
    write(folder/'unified_seal.json',{'members':members,'test_read':False,'budget':b,'method':display(m),'completed_unix':time.time()})

def train_all():
    global PHASE
    check_lock();PHASE='TRAIN'
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    count=0
    # Dataset-local cache, sequential GPU execution. Interleave budgets for paired progress.
    for d in DATASETS:
        for m in METHODS:
            for r in range(1,9):
                for b in ('A','B'):
                    train_one(b,m,d,r);count+=1
                    write(OUT/'progress.json',{'status':'TRAINING','completed':count,'total':480,'last':[b,display(m),d,r],'test_read':False,'updated_unix':time.time()})
        TRAIN_CACHE.clear()
    verify_protected()
    seals={str(p.relative_to(OUT)):sha(p) for p in OUT.glob('*/training/*/*/run_*/unified_seal.json')}
    assert len(seals)==480
    write(OUT/'training_complete.json',{'status':'SEALED','groups':480,'task_checkpoints':1600,'test_read':False,'protocol_sha256':sha(OUT/'protocol_locked.json'),'seals':seals,'phase1_read_inventory':sorted(READS),'completed_unix':time.time()})
    print('PHASE1 COMPLETE: 480 runs sealed, test_read=false',flush=True)

def exact_wilcoxon(diff):
    from scipy.stats import rankdata
    d=np.asarray(diff);d=d[d!=0]
    if not len(d):return 1.
    ranks=rankdata(np.abs(d));center=ranks.sum()/2;observed=abs(ranks[d>0].sum()-center)
    values=[sum(rank for rank,sign in zip(ranks,signs) if sign) for signs in itertools.product((0,1),repeat=len(d))]
    return float(np.mean(np.abs(np.asarray(values)-center)>=observed-1e-12))

def evaluate():
    global PHASE,ACTIVE
    lock=check_lock();seal=read(OUT/'training_complete.json');assert seal['groups']==480 and seal['test_read'] is False
    for p,h in seal['seals'].items():assert sha(OUT/p)==h
    verify_protected()
    ep=OUT/'evaluation_manifest.json'
    assert not ep.exists(),'Evaluation already opened; preserve single evaluation phase.'
    write(ep,{'status':'EVALUATING','all_training_complete_before_test':True,'training_complete_sha256':sha(OUT/'training_complete.json'),'started_unix':time.time()})
    PHASE='EVALUATE'
    e=load_module('unified_mean_readonly_metrics',EXT/'evaluate_eight_methods_v1.py')
    e.load_pipeline=shared.load_pipeline
    def restore(method,dataset,channels,classes,seen,ck):
        global ACTIVE
        ACTIVE=method
        model=make_model(None,dataset,channels,classes,ck['seed']);model.load_state_dict(ck['model'],strict=True);model.eval()
        return ('classic',model,ck.get('ridge'))
    e.model_for_condition=restore
    summaries=[];tasks=[];resources=[]
    references=read(ABL/'run_summaries.json')
    full=read(BASE/'test_evaluation/new_acbm_run_summaries.json')
    for source,rows,target,method in [(ABL, references,'ACBM-Direct','ACBM-mean-no-cbm'),(BASE,full,'ACBM-Concept',None)]:
        selected=[copy.deepcopy(v) for v in rows if method is None or v['method']==method]
        assert len(selected)==24
        for row in selected:
            d,r=row['dataset'],int(row['run_index']);row.update(method=target,budget='REFERENCE',identity='read_only_mean_reference')
            man=read(BASE/'training'/d/f'run_{r:02d}'/'run_manifest.json')
            assert man['model_seed']==shared.MODEL_SEEDS[r-1] and man['class_order']==row['class_order']
            summaries.append(row)
    for d in DATASETS:
        raw,y=e.load_test_data(d)
        for b in ('A','B'):
            for m in METHODS:
                e.METHOD_TO_ROOT[m]=OUT/b/'training'/m
                for r in range(1,9):
                    folder=rdir(b,m,d,r);rs=read(folder/'unified_seal.json')
                    for p,h in rs['members'].items():assert sha(folder/p)==h
                    summary,trows,matrix,res=e.evaluate_run(lock,d,m,r,raw,y)
                    for row in [summary]+trows+res:row.update(method=display(m),budget=b,model_seed=shared.MODEL_SEEDS[r-1],order_seed=shared.ORDER_SEEDS[r-1])
                    components=read(folder/'resource_components.json')
                    for row,c in zip(res,components):row.update(c)
                    summaries.append(summary);tasks.extend(trows);resources.extend(res)
                    write(OUT/'evaluation_runs'/b/display(m)/d/f'run_{r:02d}.json',{'summary':summary,'tasks':trows,'matrix':matrix,'resources':res})
                    print(f'EVALUATED {b} {m} {d} {r} macro={summary[METRICS[0]]:.5f}',flush=True)
        del raw,y
    write(OUT/'run_summaries.json',summaries);csvwrite(OUT/'task_metrics.csv',tasks);csvwrite(OUT/'resource_ledger.csv',resources)
    aggregate(summaries)
    plot_and_diagnose()
    verify_protected()
    write(ep,{'status':'COMPLETE','new_runs':480,'reused_reference_runs':48,'new_task_checkpoints':1600,'all_training_complete_before_test':True,'test_loaded_once_per_dataset':True,'finished_unix':time.time()})
    write(OUT/'progress.json',{'status':'COMPLETE','completed':480,'total':480,'evaluation_complete':True})

def aggregate(summaries):
    from scipy.stats import t,ttest_1samp
    indexed={(v.get('budget','REFERENCE'),v['method'],v['dataset'],int(v['run_index'])):v for v in summaries}
    contrasts=[];table=[]
    def add(d,label,left,right,metric):
        dif=np.asarray([100*(indexed[(*left,d,r)][metric]-indexed[(*right,d,r)][metric]) for r in range(1,9)])
        sd=dif.std(ddof=1);mean=dif.mean();half=t.ppf(.975,7)*sd/np.sqrt(8)
        p=float(ttest_1samp(dif,0).pvalue) if sd>0 else (1. if mean==0 else 0.)
        contrasts.append({'dataset':d,'contrast':label,'budget':left[0],'method':left[1],'reference':right[1],'reference_budget':right[0],'metric':metric,'n':8,'mean_difference_pp':mean,'ci95_low_pp':mean-half,'ci95_high_pp':mean+half,'t_p_raw':p,'wilcoxon_exact_two_sided_p':exact_wilcoxon(dif),'wilcoxon_nonzero_n':int(np.count_nonzero(dif))})
    for d in DATASETS:
        for b in ('A','B'):
            for m in METHODS:
                for metric in METRICS:
                    vals=np.asarray([indexed[(b,display(m),d,r)][metric] for r in range(1,9)])*100
                    table.append({'dataset':d,'budget':b,'method':display(m),'metric':metric,'n':8,'mean_percent':vals.mean(),'sd_percent':vals.std(ddof=1)})
                    for ref in ('ACBM-Direct','ACBM-Concept'):add(d,'baseline_minus_reference',(b,display(m)),('REFERENCE',ref),metric)
        for m in METHODS:
            for metric in METRICS:add(d,'B_minus_A',('B',display(m)),('A',display(m)),metric)
        family=[v for v in contrasts if v['dataset']==d];assert len(family)==300
        order=sorted(family,key=lambda x:x['t_p_raw']);prev=0.
        for i,row in enumerate(order):
            prev=max(prev,min(1.,row['t_p_raw']*(300-i)));row.update(t_p_holm=prev,holm_family_k=300,holm_family=d)
    csvwrite(OUT/'paired_contrasts.csv',contrasts);csvwrite(OUT/'method_summary.csv',table)
    lines=['# E1 + E2 统一均值池化基线与收敛实验','',
           '状态：480 次新训练、1600 个任务检查点已封存并完成单阶段测试评估；两个 ACBM 参照的 48 次历史均值模型结果只读引用。',
           '','协议：三数据集固定划分，8 组 model_seed 11..88 / order_seed 101..808 配对流；CfC-48 全状态算术均值，每次构建断言无 attention 参数。A 档最多12轮；B 档 UCI/WISDM 最多80轮、min12/patience10/Δacc0.002/Δloss0.0005；UWave 固定12/50轮末检查点。',
           '','MIND A 档9+3轮，B 档自由拟合最多77轮后3轮自蒸馏（UWave47+3）；自由阶段验证选优，最终返回自蒸馏末状态。Joint 是保留历史顺序热启动的累计联合训练参考。FeTrIL 两档均新训首任务后冻结骨干。',
           '','回放：每类 min(20,可用训练窗口)，UWave 每类只有12条，保留全部12条；精确原始窗口、标签、行ID、DER logits、EWC/方法状态字节见 resource_ledger.csv。时间是整条任务流实测墙钟秒数；参数量、GPU峰值及序列化存储均单列。附加训练诊断前向计入耗时。预算不同的结果属于性能对照。',
           '','测试隔离：Phase1 路径审计阻断官方测试路径，并阻断 WISDM 留出被试原始成员解码；共享ZIP容器可读取，其留出成员在训练阶段保持关闭。全部新训练先封存 training_complete.json(test_read=false)，随后只进入一次 Phase2；测试从未参与选择或早停。历史测试暴露照实承认。',
           '','统计：每数据集单族 k=300：两档×10方法×2参照×6指标=240，再加10方法×6指标的B−A=60；统一 Holm 校正双侧配对t检验原始p。95%双侧t区间为边际区间、df7。精确双侧Wilcoxon按非零差绝对值平均秩枚举全部符号，零差剔除，平秩保留；全零差p=1。差值为基线减参照；准确率正值、遗忘负值有利于基线。种子和类别顺序成对变化，未独立交叉。',
           '','## 末任务全已见类宏准确率（均值 ± 样本 SD，%）','', '|数据集|方法|A|B|','|---|---|---:|---:|']
    for d in DATASETS:
        for m in METHODS:
            vals=[]
            for b in ('A','B'):
                row=next(v for v in table if v['dataset']==d and v['budget']==b and v['method']==display(m) and v['metric']==METRICS[0])
                vals.append(f"{row['mean_percent']:.2f} ± {row['sd_percent']:.2f}")
            lines.append('|'+d+'|'+display(m)+'|'+'|'.join(vals)+'|')
        for ref in ('ACBM-Direct','ACBM-Concept'):
            vals=np.asarray([indexed[('REFERENCE',ref,d,r)][METRICS[0]] for r in range(1,9)])*100
            lines.append(f'|{d}|{ref}（历史12轮预算）|{vals.mean():.2f} ± {vals.std(ddof=1):.2f}|只读参照|')
    lines+=['','## ER / DER++ / Joint 充分训练的配对证据','']
    for d in DATASETS:
        for m in ('ER-CfC','DER++-CfC','Joint-CfC'):
            for ref in ('ACBM-Direct','ACBM-Concept'):
                row=next(v for v in contrasts if v['dataset']==d and v['budget']=='B' and v['method']==display(m) and v['reference']==ref and v['metric']==METRICS[0])
                lines.append(f"- {d} {display(m)} − {ref}: {row['mean_difference_pp']:+.2f} pp，95%CI [{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}]，原始p={row['t_p_raw']:.5g}，Holm p={row['t_p_holm']:.5g}，精确Wilcoxon p={row['wilcoxon_exact_two_sided_p']:.5g}。")
    lines+=['','## 解释边界','', 'ACBM 参照仅首任务编码器训练后冻结，端到端方法后续表征会变化；同底座表示架构、随机种子、划分和类序一致，不表示训练后的权重相同。PASS 带独立旋转头。B 档结果与历史12轮 ACBM 参照存在训练预算差异。结果不预设原排名，也不从单数据集推出机制普适性。', '', '逐轮训练损失为当前拟合池的后验交叉熵，ER/DER++ 回放与正则项未混入该曲线；验证损失覆盖全部已见类。收敛仅按预先写死的末10轮斜率与相对变化作描述，未达平台与验证早停均如实报告。详细见 convergence_diagnostics.csv；图中样本数随早停变化，不作末值填充。','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

def plot_and_diagnose():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    histories={};diagnostics=[]
    for b,m,d,r in itertools.product(('A','B'),METHODS,DATASETS,range(1,9)):
        with history_path(b,m,d,r).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        histories[(b,m,d,r)]=rows
        for task in sorted(set(int(v['task']) for v in rows)):
            selected=[v for v in rows if int(v['task'])==task];tail=selected[-10:]
            y=np.asarray([float(v['train_loss']) for v in tail]);slope=float(np.polyfit(np.arange(len(y)),y,1)[0]) if len(y)>1 else 0.
            relative=abs(y[0]-y[-1])/max(abs(y[0]),1e-8);normalized=abs(slope)/max(y.mean(),1e-8)
            diagnostics.append({'budget':b,'method':display(m),'dataset':d,'run_index':r,'task':task,'epochs':len(selected),'tail_n':len(y),'tail_slope':slope,'relative_tail_change':relative,'normalized_abs_slope':normalized,'plateau':normalized<=.01 and relative<=.05,'hit_max_budget':len(selected)==(12 if b=='A' else (50 if d=='uwave' else 80))})
    csvwrite(OUT/'convergence_diagnostics.csv',diagnostics)
    for b in ('A','B'):
        for m in ('Joint-CfC','ER-CfC','DER++-CfC'):
            fig,axes=plt.subplots(3,4,figsize=(16,10),squeeze=False)
            for di,d in enumerate(DATASETS):
                nt=4 if d=='uwave' else 3
                for ti in range(1,5):
                    ax=axes[di,ti-1]
                    if ti>nt:ax.axis('off');continue
                    taskrows=[[v for v in histories[(b,m,d,r)] if int(v['task'])==ti] for r in range(1,9)]
                    maximum=max(map(len,taskrows));epochs=np.arange(1,maximum+1);counts=[]
                    for field,color,label in [('train_loss','#2676b8','Train CE'),('val_loss','#ce5d24','Validation CE')]:
                        means=[];sds=[]
                        for ep in epochs:
                            vals=[float(v[ep-1][field]) for v in taskrows if len(v)>=ep]
                            means.append(np.mean(vals));sds.append(np.std(vals,ddof=1) if len(vals)>1 else np.nan)
                            if field=='train_loss':counts.append(len(vals))
                        means=np.asarray(means);sds=np.asarray(sds)
                        ax.plot(epochs,means,color=color,label=label,lw=1.4);ax.fill_between(epochs,means-sds,means+sds,color=color,alpha=.16)
                    ax.set_title(f'{d} / task {ti} / n={counts[0]}→{counts[-1]}',fontsize=9);ax.set_xlabel('Epoch');ax.set_ylabel('Cross entropy');ax.grid(alpha=.2)
                    if di==0 and ti==1:ax.legend(fontsize=8)
            fig.suptitle(f'{display(m)} / budget {b} / available-run mean ± sample SD')
            fig.tight_layout();dest=OUT/'figures';dest.mkdir(exist_ok=True)
            fig.savefig(dest/f'{m}_{b}_convergence.png',dpi=180);fig.savefig(dest/f'{m}_{b}_convergence.pdf');plt.close(fig)
    report=OUT/'REPORT.md'
    with report.open('a',encoding='utf-8') as f:
        f.write('\n## 收敛诊断\n\n')
        for b in ('A','B'):
            for m in ('Joint-CfC','ER-CfC','DER++-CfC'):
                for d in DATASETS:
                    rows=[v for v in diagnostics if v['budget']==b and v['method']==display(m) and v['dataset']==d]
                    f.write(f"- {b} / {display(m)} / {d}：{sum(v['plateau'] for v in rows)}/{len(rows)} 个任务训练达到预设描述性平台；{sum(v['hit_max_budget'] and not v['plateau'] for v in rows)} 个任务到预算末仍未达平台。\n")

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','train','evaluate','check']);args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='check':check_lock();verify_protected();print('LOCK AND PROTECTED HASHES PASS')
    else:
        try:
            if args.action in ('run','train'):train_all()
            if args.action in ('run','evaluate'):evaluate()
        except BaseException:
            write(OUT/'execution_failure.json',{'phase':PHASE,'context':CONTEXT,'budget':BUDGET,'method':ACTIVE,'traceback':traceback.format_exc(),'time':time.time()})
            raise
if __name__=='__main__':main()
