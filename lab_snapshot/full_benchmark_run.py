"""All 14 datasets, 30 seeds: exact full-Z RNG and unchanged cosine refinement."""
import os
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMBA_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import argparse,copy,fcntl,hashlib,json,logging,math,random,resource,subprocess,sys,time,traceback
from pathlib import Path
from importlib.metadata import version
HERE=Path(__file__).resolve().parent
ROOT=Path('/media/work/romulorocha')
SOURCE=ROOT/'vgae_delaunay_hybrid_pipeline'
REFERENCE=ROOT/'vgae_delaunay_edgeflip_experiments'
sys.path[:0]=[str(SOURCE),str(REFERENCE)]
import numpy as np
import pandas as pd
import torch
from src.data.loaders import GraphLoader
from src.models.gnn import build_gnn,GNNParams
from run_edgeflip_pilot import apply_nested_split
from core import (acquire_local_lock,atomic_json,atomic_csv,atomic_npz,candidate_bank,
                  edge_set,edge_array,fingerprint,split_hash,scores,fit_reference,rewired)
OUT=HERE/'outputs'
PACKAGES=['torch','torch-geometric','numpy','scipy','pandas','numba']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def config():return json.loads((HERE/'config.json').read_text())
def setup():
    resource.setrlimit(resource.RLIMIT_AS,(24*1024**3,)*2)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False

def verify(c):
    for name,digest in c['hashes'].items():
        if sha(name)!=digest:raise RuntimeError('Frozen dependency changed: '+name)
    for name,expected in c['versions'].items():
        if version(name)!=expected:raise RuntimeError('Library version changed: '+name)

def keys(c):return {(d,s,b) for d in c['datasets'] for s in c['seeds'] for b in c['backbones']}
def paths(dataset):return REFERENCE/'outputs/pilot_20261118/checkpoints'/dataset.lower().replace('-','_')
def params_for(dataset):return {b:GNNParams(**v) for b,v in json.loads((paths(dataset)/'shared_gnn_params.json').read_text())['params'].items()}

def blocking_lock(identity):
    name='/tmp/rng_full_'+hashlib.sha256(str(Path(identity).resolve()).encode()).hexdigest()+'.lock'
    handle=open(name,'a');fcntl.flock(handle,fcntl.LOCK_EX);return handle

def candidate_graphs(base,z,bank,ratios):
    normalized=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    old=edge_array(base)
    old_values=np.einsum('ij,ij->i',normalized[old[:,0]],normalized[old[:,1]])
    graphs={};metadata={}
    for ratio in ratios:
        name=f'rng_r_{ratio:.2f}'
        graphs[name],audit=rewired(base,bank['pairs'],old_values,bank['cosine'],ratio)
        metadata[name]={**audit,'ratio':ratio,'graph_sha256':fingerprint(graphs[name]),'edges':len(graphs[name])}
    return graphs,metadata

def prepare_dataset(dataset,nodes,c):
    folder=OUT/'representations'/dataset;folder.mkdir(parents=True,exist_ok=True)
    lock=blocking_lock(folder)
    try:
        audit_path=folder/'graphs.json';z_path=paths(dataset)/'shared_vgae_embeddings.npy'
        if audit_path.exists():
            info=json.loads(audit_path.read_text())
            if info['Z_sha256']!=sha(z_path) or info['nodes']!=nodes:raise RuntimeError('Dataset geometry input changed')
            with np.load(folder/'graphs.npz') as f:graphs={k:{tuple(map(int,e)) for e in f[k]} for k in f.files}
            for k,g in graphs.items():
                if fingerprint(g)!=info['graphs'][k]['graph_sha256']:raise RuntimeError('Stored graph changed')
            return graphs,info['graphs']
        z=np.load(z_path)
        if z.ndim!=2 or len(z)!=nodes or not np.isfinite(z).all():raise RuntimeError('Invalid full embedding')
        # Byte-for-byte copy: no normalization or dimension reduction before RNG.
        import shutil
        shutil.copyfile(z_path,folder/'Z.npy')
        if sha(folder/'Z.npy')!=sha(z_path):raise RuntimeError('Full embedding copy changed')
        origin=c['dataset_sources'].get(dataset)
        old_audit=None
        if origin:
            previous=Path(origin)/'outputs/shared'/dataset/'seed_12345'
            prior=json.loads((previous/'Z.json').read_text())
            if prior['sha256']!=sha(z_path):raise RuntimeError('Historical geometry embedding changed')
            with np.load(previous/'rng.npz') as f:base={tuple(map(int,e)) for e in f['edges']}
            old_audit=json.loads((Path(origin)/'outputs/rng/graphs'/dataset/'12345.json').read_text()) if (Path(origin)/'outputs/rng/graphs'/dataset/'12345.json').exists() else json.loads((Path(origin)/'outputs/rng/graphs'/dataset/'seed_12345.json').read_text())
            if fingerprint(base)!=old_audit['graphs']['rng_r_0.00']['graph_sha256']:raise RuntimeError('Prior RNG geometry changed')
            geometry_source=str(previous/'rng.npz')
        else:
            geometry_source='computed_exact_full_Z'
            subprocess.run([sys.executable,str(HERE/'geometry.py'),str(folder/'Z.npy'),str(folder/'rng.npz'),'rng'],check=True,timeout=c['geometry_timeout_seconds'])
            with np.load(folder/'rng.npz') as f:base={tuple(map(int,e)) for e in f['edges']}
        atomic_npz(folder/'rng.npz',edges=edge_array(base))
        bank=candidate_bank(z,folder/'candidate_bank.npz',global_count=math.ceil(len(base)*1.55)+1)
        graphs,metadata=candidate_graphs(base,z,bank,c['ratios'])
        if old_audit and any(metadata[k]['graph_sha256']!=old_audit['graphs'][k]['graph_sha256'] for k in graphs):
            # Preserve prior tie resolution if a wider historical bank was used.
            matched=False
            for bank_path in sorted(previous.glob('vgae_bank_*.npz')):
                with np.load(bank_path) as f:prior_bank={k:f[k] for k in f.files}
                trial,details=candidate_graphs(base,z,prior_bank,c['ratios'])
                if all(details[k]['graph_sha256']==old_audit['graphs'][k]['graph_sha256'] for k in trial):
                    graphs,metadata=trial,details;atomic_npz(folder/'candidate_bank.npz',**prior_bank);matched=True;break
            if not matched:raise RuntimeError('Cannot reproduce prior refinement graphs exactly')
        atomic_npz(folder/'graphs.npz',**{k:edge_array(v) for k,v in graphs.items()})
        atomic_json(audit_path,{'dataset':dataset,'nodes':nodes,'Z_shape':list(z.shape),'Z_sha256':sha(z_path),'geometry_source':geometry_source,'geometry_metric':'squared Euclidean in unchanged complete Z','rng_exact':True,'dimension_reduction':False,'encoder_retraining':False,'same_Z_for_geometry_and_refinement':True,'shared_across_seeds':True,'graphs':metadata})
        return graphs,metadata
    finally:lock.close()

def fit(data,dataset,seed,backbone,params,edges,c):
    digest=fingerprint(edges)
    candidates=[OUT/'fit_cache'/dataset/f'{seed}_{backbone}'/digest]
    candidates += [Path(root)/'outputs/fit_cache'/dataset/f'{seed}_{backbone}'/digest for root in c['cache_roots']]
    for folder in candidates:
        if (folder/'metrics.json').exists() and (folder/'prediction.npz').exists():
            meta=json.loads((folder/'metrics.json').read_text())
            if meta['graph_sha256']!=digest or meta['split_sha256']!=split_hash(data):raise RuntimeError('Cached graph/split mismatch')
            with np.load(folder/'prediction.npz') as f:prediction=f['prediction']
            return {**meta,'cache_source':str(folder)},prediction
    folder=candidates[0];start=time.monotonic()
    _,meta,prediction=fit_reference(data,backbone,edges,params,seed,220,torch.device('cpu'),build_gnn)
    atomic_npz(folder/'prediction.npz',prediction=prediction)
    atomic_json(folder/'metrics.json',{**meta,'graph_sha256':digest,'split_sha256':split_hash(data),'seconds':time.monotonic()-start,'params':vars(params),'epochs':220})
    return meta,prediction

def evaluate(data,dataset,seed,backbone,params,graphs,metadata,c):
    folder=OUT/'checkpoints'/dataset/f'{seed}_{backbone}'
    if (folder/'selected.csv').exists():return
    all_graphs={'original':edge_set(data.edge_index),**graphs};values={};predictions={}
    for name,edges in all_graphs.items():
        logging.info('fit %s seed=%s backbone=%s candidate=%s',dataset,seed,backbone,name)
        values[name],predictions[name]=fit(data,dataset,seed,backbone,params,edges,c)
    def rank(name):return (-values[name]['topology_val_f1'],0 if name=='original' else 1,metadata.get(name,{}).get('ratio',0),name)
    choices={'with_fallback':min(all_graphs,key=rank),'forced_positive':min([k for k in graphs if metadata[k]['ratio']>0],key=rank)}
    atomic_json(folder/'selection.json',{'choices':choices,'validation':values,'split_sha256':split_hash(data),'test_accessed':False,'candidate_pool':list(all_graphs)})
    tests={k:scores(data.y,predictions[k],data.test_mask) for k in set(choices.values())|{'original'}}
    rows=[]
    for scenario,name in choices.items():
        rows.append({'dataset':dataset,'seed':seed,'backbone':backbone,'family':'rng','scenario':scenario,'selected':name,'selected_ratio':metadata.get(name,{}).get('ratio',0.),'test_f1':tests[name]['f1'],'test_acc':tests[name]['acc'],'original_test_f1':tests['original']['f1'],'gain_vs_original_pp':100*(tests[name]['f1']-tests['original']['f1']),'topology_val_f1':values[name]['topology_val_f1'],'edges':len(all_graphs[name]),'Z_dimension':int(np.load(paths(dataset)/'shared_vgae_embeddings.npy',mmap_mode='r').shape[1]),'split_sha256':split_hash(data),'graph_sha256':fingerprint(all_graphs[name]),'case_origin':'new_or_recomputed'})
    atomic_csv(folder/'selected.csv',pd.DataFrame(rows))

def import_previous(dataset,seed,backbone,data,graphs,c):
    folder=OUT/'checkpoints'/dataset/f'{seed}_{backbone}'
    if (folder/'selected.csv').exists():return True
    origin=c['dataset_sources'].get(dataset)
    if not origin or seed not in range(12345,12350):return False
    previous=Path(origin)/'outputs/rng/checkpoints'/dataset/f'{seed}_{backbone}'
    frame=pd.read_csv(previous/'selected.csv');frame=frame[frame.family=='rng'].copy()
    if len(frame)!=2 or set(frame.scenario)!={'with_fallback','forced_positive'}:raise RuntimeError('Prior case coverage mismatch')
    if any(frame.dataset!=dataset) or any(frame.backbone!=backbone) or any(frame.seed!=seed):raise RuntimeError('Prior case key mismatch')
    selection=json.loads((previous/'selection.json').read_text())
    if selection['split_sha256']!=split_hash(data):raise RuntimeError('Prior split mismatch')
    pools={'original':edge_set(data.edge_index),**graphs}
    for name,edges in pools.items():
        if selection['validation'][name]['graph_sha256']!=fingerprint(edges):raise RuntimeError('Prior candidate graph mismatch')
    # Recompute selection from frozen validation scores, never from test outcomes.
    def rank(name):return (-selection['validation'][name]['topology_val_f1'],0 if name=='original' else 1,float(name.rsplit('_',1)[1]) if name!='original' else 0.,name)
    choices={'with_fallback':min(pools,key=rank),'forced_positive':min([k for k in graphs if not k.endswith('0.00')],key=rank)}
    for _,row in frame.iterrows():
        if choices[row.scenario]!=row.selected:raise RuntimeError('Historical gate choice does not reproduce')
    frame['Z_dimension']=np.load(paths(dataset)/'shared_vgae_embeddings.npy',mmap_mode='r').shape[1]
    frame['split_sha256']=split_hash(data)
    frame['graph_sha256']=[fingerprint(pools[name]) for name in frame.selected]
    frame['case_origin']=str(previous)
    atomic_json(folder/'selection.json',{'choices':choices,'validation':{k:selection['validation'][k] for k in pools},'split_sha256':split_hash(data),'reused_from':str(previous),'reuse_validation':'case keys, all candidate graphs, split, parameters, source hashes and validation gate reproduced'})
    atomic_csv(folder/'selected.csv',frame)
    return True

def aggregate(c):
    files=list((OUT/'checkpoints').glob('*/*/selected.csv'))
    if not files:return 0,0
    frame=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    if frame.duplicated(['dataset','seed','backbone','scenario']).any():raise RuntimeError('Duplicate result rows')
    if not set(map(tuple,frame[['dataset','seed','backbone']].itertuples(index=False,name=None)))<=keys(c):raise RuntimeError('Unexpected case')
    if any(frame.groupby(['dataset','seed','backbone']).size()!=2):raise RuntimeError('Incomplete scenario pair')
    atomic_csv(OUT/'selected_runs.csv',frame)
    summary=frame.groupby(['dataset','backbone','scenario']).agg(mean_test_f1=('test_f1','mean'),std_test_f1=('test_f1','std'),mean_test_acc=('test_acc','mean'),mean_gain_vs_original_pp=('gain_vs_original_pp','mean'),cases=('seed','count')).reset_index()
    atomic_csv(OUT/'summary.csv',summary)
    per_dataset=frame.groupby(['dataset','scenario']).agg(mean_test_f1=('test_f1','mean'),mean_gain_vs_original_pp=('gain_vs_original_pp','mean'),cases=('seed','count')).reset_index()
    atomic_csv(OUT/'dataset_summary.csv',per_dataset)
    reused=frame[frame.case_origin!='new_or_recomputed'][['dataset','seed','backbone']].drop_duplicates()
    return len(files),len(reused)

def worker(index,c):
    setup();current=None;source=None
    jobs=[(d,s) for s in c['seeds'] for d in c['datasets']]
    random.Random(c['schedule_seed']).shuffle(jobs)
    for i,(dataset,seed) in enumerate(jobs):
        if i%c['workers']!=index:continue
        if all((OUT/'checkpoints'/dataset/f'{seed}_{b}'/'selected.csv').exists() for b in c['backbones']):continue
        try:
            if current!=dataset:
                source=GraphLoader(str(SOURCE/'data'),device=torch.device('cpu')).load_from_name(dataset);current=dataset
            data=apply_nested_split(copy.deepcopy(source),seed,torch.device('cpu'))
            atomic_json(OUT/'jobs'/dataset/f'{seed}.json',{'state':'geometry_or_shared_cache','worker':index,'pid':os.getpid(),'updated_at':time.time()})
            graphs,metadata=prepare_dataset(dataset,int(data.num_nodes),c);params=params_for(dataset)
            for backbone in c['backbones']:
                atomic_json(OUT/'jobs'/dataset/f'{seed}.json',{'state':'final_training','backbone':backbone,'worker':index,'pid':os.getpid(),'updated_at':time.time()})
                if not import_previous(dataset,seed,backbone,data,graphs,c):evaluate(data,dataset,seed,backbone,params[backbone],graphs,metadata,c)
            atomic_json(OUT/'jobs'/dataset/f'{seed}.json',{'state':'complete','worker':index,'updated_at':time.time()})
        except Exception:
            logging.exception('Recorded failed dataset/seed')
            atomic_json(OUT/'failures'/dataset/f'{seed}.json',{'error':traceback.format_exc(),'dataset':dataset,'seed':seed})

def preflight(c):
    setup()
    from geometry import construct
    from scipy.spatial.distance import cdist
    x=np.random.default_rng(1337).normal(size=(19,128));x[2]=x[1]
    d=cdist(x,x)
    expected={(u,v) for u in range(len(x)) for v in range(u+1,len(x)) if not any(w!=u and w!=v and d[u,w]<d[u,v] and d[v,w]<d[u,v] for w in range(len(x)))}
    assert construct(x,'rng')==expected
    reused=0
    for dataset in c['datasets']:
        source=GraphLoader(str(SOURCE/'data'),device=torch.device('cpu')).load_from_name(dataset)
        z=np.load(paths(dataset)/'shared_vgae_embeddings.npy',mmap_mode='r')
        if len(z)!=source.num_nodes or not np.isfinite(z).all():raise RuntimeError('Invalid shared representation')
        if not set(c['backbones'])<=set(params_for(dataset)):raise RuntimeError('Missing final model parameters')
        if dataset in c['dataset_sources']:
            graphs,_=prepare_dataset(dataset,int(source.num_nodes),c)
            for seed in range(12345,12350):
                data=apply_nested_split(copy.deepcopy(source),seed,torch.device('cpu'))
                for backbone in c['backbones']:
                    assert import_previous(dataset,seed,backbone,data,graphs,c);reused+=1
        print('PREFLIGHT_DATASET',dataset,list(z.shape),flush=True)
    assert reused==120
    count,reused=aggregate(c)
    assert count==reused==120
    source=GraphLoader(str(SOURCE/'data'),device=torch.device('cpu')).load_from_name('Cora')
    data=apply_nested_split(copy.deepcopy(source),12345,torch.device('cpu'))
    graphs,_=prepare_dataset('Cora',int(data.num_nodes),c)
    model,metrics,prediction=fit_reference(data,'gcn',graphs['rng_r_0.00'],params_for('Cora')['gcn'],12345,8,torch.device('cpu'),build_gnn,return_model=True,measure_topology=False)
    from core import edge_tensor
    with torch.no_grad():logits=model(data.x,edge_tensor(graphs['rng_r_0.00'],torch.device('cpu')))
    if not bool(torch.isfinite(logits).all()):raise RuntimeError('Real new-dataset smoke produced non-finite output')
    print('PREFLIGHT_REAL_CORA_RNG_GCN_OK no test metric evaluated',flush=True)
    print('PREFLIGHT_OK reused_cases=120 expected_final_cases='+str(len(keys(c))),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    c=config();verify(c)
    if a.preflight:preflight(c);return
    if a.worker is not None:worker(a.worker,c);return
    lock=acquire_local_lock(OUT/'supervisor');OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'run_metadata.json',c);start=time.monotonic();procs=[];logs=[]
    for index in range(c['workers']):
        log=(OUT/f'worker_{index}.log').open('a',buffering=1);logs.append(log)
        procs.append(subprocess.Popen([sys.executable,str(HERE/'run.py'),'--worker',str(index)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL))
    def status(state):
        completed,reused=aggregate(c)
        info={'state':state,'completed_cases':completed,'reused_cases':reused,'expected_cases':len(keys(c)),'new_cases_completed':completed-reused,'failed_dataset_seed_jobs':len(list((OUT/'failures').glob('*/*.json'))),'workers':c['workers'],'worker_pids':[p.pid for p in procs],'worker_returncodes':[p.poll() for p in procs],'elapsed_seconds':time.monotonic()-start,'updated_at':time.time()}
        atomic_json(OUT/'status.json',info);return info
    while any(p.poll() is None for p in procs):status('running');time.sleep(30)
    last=status('finished')
    ok=last['completed_cases']==len(keys(c)) and last['failed_dataset_seed_jobs']==0 and all(p.returncode==0 for p in procs)
    atomic_json(OUT/('COMPLETED.json' if ok else 'FINISHED_WITH_FAILURES.json'),last)
    status('complete' if ok else 'finished_with_failures')
    for log in logs:log.close()
    if not ok:raise SystemExit(1)

if __name__=='__main__':main()
