"""Reproducible data and training stages. No legacy result values are imported."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,json,hashlib,time,platform,argparse
from dataclasses import asdict
import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import qmc
from reference import Grid,solve,payoff
from core import converged_surface
from rom import build_l2_pod,train_mlp,predict_mlp,trapezoid_weights_nonuniform

ROOT=Path(__file__).resolve().parents[1]
CONFIG={'version':'european-core-l2-20261109','seed_design':20261109,'T':.25,'dt':.0025,'lcp_tolerance':1e-9,
 'grid':asdict(Grid(nv=32,nx=128)), 'roi_v':np.linspace(.01,.25,25).tolist(),'roi_x':np.linspace(-.35,.35,71).tolist(),
 'core_tolerance':2e-8,'train_times':np.linspace(0,.25,11).tolist(),'test_times':np.r_[np.arange(.0125,.25,.025),.25].tolist(),
 'bounds_2d':[[-.85,-.25],[.30,.50]],'bounds_4d':[[.9,1.4],[.025,.045],[.38,.52],[-.85,-.25]],
 'counts_4d':{'train':48,'val':8,'test':12,'extrap':4},'rank':16,'hidden':[64,64],'adam_epochs':450,'lbfgs_max_iter':180,'seeds':[42,142,242]}


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')


def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(payload,files):
    return hashlib.sha256(json.dumps({'payload':payload,'code':{p.name:file_hash(p) for p in files}},sort_keys=True).encode()).hexdigest()


def designs():
    b=np.array(CONFIG['bounds_2d']);rs=np.linspace(*b[0],5);ss=np.linspace(*b[1],5)
    p2=np.array([[1.15,.0348,s,r] for r in rs for s in ss])
    def lhs(n,bounds,seed):
        bounds=np.array(bounds);return qmc.scale(qmc.LatinHypercube(len(bounds),seed=seed).random(n),bounds[:,0],bounds[:,1])
    val2=lhs(6,b,CONFIG['seed_design']+1)
    val2=np.array([[1.15,.0348,s,r] for r,s in val2])
    test2=np.array([[1.15,.0348,s,r] for r,s in [(-.79,.350),(-.65,.405),(-.51,.320),(-.37,.460)]])
    ext2=np.array([[1.15,.0348,.405,-.15]])
    p4={name:lhs(CONFIG['counts_4d'][name],CONFIG['bounds_4d'],CONFIG['seed_design']+10+i) for i,name in enumerate(['train','val','test'])}
    p4['extrap']=np.array([[1.50,.0348,.44,-.55],[1.15,.050,.44,-.55],[1.15,.0348,.55,-.55],[1.15,.0348,.44,-.15]])
    return {'2d':{'train':p2,'val':val2,'test':test2,'extrap':ext2},'4d':p4}


def provenance():
    dump(ROOT/'config.json',CONFIG)
    dump(ROOT/'data/design.json',{dim:{k:a.tolist() for k,a in dd.items()} for dim,dd in designs().items()})
    dump(ROOT/'results/environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))


def generate():
    g=Grid(**CONFIG['grid']);v=np.array(CONFIG['roi_v']);x=np.array(CONFIG['roi_x']);V,X=np.meshgrid(v,x,indexing='ij');pts=np.c_[V.ravel(),X.ravel()]
    payload=CONFIG.copy();files=[Path(__file__),ROOT/'code/reference.py',ROOT/'code/core.py']
    sig=signature(payload,files)
    for dim,groups in designs().items():
        for split,params in groups.items():
            times=np.array(CONFIG['train_times'] if split=='train' else CONFIG['test_times'])
            fields=[];cores=[];mus=[];ts=[]
            for i,mu in enumerate(params):
                path=ROOT/f'data/{dim}_{split}_{i:03d}.npz';meta=path.with_suffix('.json')
                expected={'signature':sig,'mu':mu.tolist(),'times':times.tolist()}
                if path.exists() and meta.exists() and json.loads(meta.read_text(encoding='utf-8')).get('cache_key')==expected:
                    z=np.load(path,allow_pickle=False);A=z['american'];E=z['european']
                else:
                    t0=time.perf_counter();op,saved,logs=solve(mu,g,T=CONFIG['T'],dt=CONFIG['dt'],outputs=times,tol=CONFIG['lcp_tolerance'])
                    solve_s=time.perf_counter()-t0;A=[];E=[];corelogs=[];core_start=time.perf_counter()
                    for t in times:
                        if t==0:a=np.tile(payoff(x),(len(v),1))
                        else:a=RegularGridInterpolator((op.v,op.x),saved[float(t)],method='linear')(pts).reshape(V.shape)
                        e,cm=converged_surface(v,x,float(t),mu,tol=CONFIG['core_tolerance'])
                        A.append(a);E.append(e);corelogs.append({'tau':float(t),**cm})
                    A=np.array(A);E=np.array(E)
                    np.savez_compressed(path,american=A,european=E,params=mu,times=times,v=v,x=x)
                    dump(meta,{'cache_key':expected,'fd_seconds':solve_s,'core_seconds':time.perf_counter()-core_start,'fd_steps':logs,'core_convergence':corelogs,'minimum_raw_premium':float((A-E).min()),'data_sha256':file_hash(path)})
                    print(f'DATA {dim}/{split} {i+1}/{len(params)} FD={solve_s:.2f}s maxLCP={max(q["lcp_or_linear_residual"] for q in logs):.2e}',flush=True)
                fields.extend(A);cores.extend(E);mus.extend([mu]*len(times));ts.extend(times)
            np.savez_compressed(ROOT/f'data/{dim}_{split}.npz',american=np.array(fields),european=np.array(cores),params=np.array(mus),tau=np.array(ts),v=v,x=x,unique_params=params)


def inputs(z,dim):
    cols=z['params'][:,[3,2]] if dim=='2d' else z['params']
    return np.c_[z['tau']/CONFIG['T'],cols]


def rel_errors(pred,ref,w):return np.sqrt(np.sum((pred-ref)**2*w,axis=-1)/np.maximum(np.sum(ref*ref*w,axis=-1),1e-24))


def save_bundle(path,b):
    arrays={k:np.asarray(b[k]) for k in ['theta','x_min','x_span','y_mean','y_std']}
    arrays['shapes']=np.array([[*ws,*bs] for ws,bs in b['shapes']],dtype=int)
    np.savez_compressed(path,**arrays)


def load_bundle(path):
    z=np.load(path,allow_pickle=False);b={k:z[k] for k in ['theta','x_min','x_span','y_mean','y_std']}
    b['shapes']=[((int(a),int(bb)),(int(c),)) for a,bb,c in z['shapes']]
    return b


def train():
    rows=[]
    for dim in ['2d','4d']:
        data={split:np.load(ROOT/f'data/{dim}_{split}.npz',allow_pickle=False) for split in ['train','val','test','extrap']}
        v=data['train']['v'];x=data['train']['x'];w=trapezoid_weights_nonuniform(v,x);gf=np.tile(payoff(x),(len(v),1)).ravel()
        shape=(len(v),len(x));A={k:z['american'].reshape(len(z['tau']),-1) for k,z in data.items()};E={k:z['european'].reshape(len(z['tau']),-1) for k,z in data.items()}
        X={k:inputs(z,dim) for k,z in data.items()}
        bounds=np.array(CONFIG[f'bounds_{dim}']);lo=np.r_[0,bounds[:,0]];hi=np.r_[1,bounds[:,1]]
        for method in ['direct_l2','payoff_l2','european_l2']:
            anchor=method!='direct_l2'
            C={k:np.zeros_like(A[k]) if method=='direct_l2' else (np.tile(gf,(len(A[k]),1)) if method=='payoff_l2' else E[k]) for k in data}
            Y={k:A[k]-C[k] for k in data}
            pod=build_l2_pod(Y['train'],v,x,energy_tol=0.,rmax=CONFIG['rank'])
            np.savez_compressed(ROOT/f'models/{dim}_{method}_pod.npz',Phi=pod['Phi'],singular_values=pod['s'],weights=w,Dx=pod['Dx1'],Dxx=pod['Dxx1'],Dv=pod['Dv1'],v=v,x=x)
            coeff={k:pod['project_coeffs'](Y[k]) for k in data}
            masks={k:(data[k]['tau']>0) if anchor else np.ones(len(A[k]),bool) for k in data}
            target={k:coeff[k]/np.maximum(X[k][:,:1],1e-30) if anchor else coeff[k] for k in data}
            predictions={split:[] for split in ['test','extrap']};logs=[]
            for seed in CONFIG['seeds']:
                t0=time.perf_counter()
                b=train_mlp(X['train'][masks['train']],target['train'][masks['train']],X['val'][masks['val']],target['val'][masks['val']],seed=seed,hidden=tuple(CONFIG['hidden']),adam_epochs=CONFIG['adam_epochs'],lbfgs_max_iter=CONFIG['lbfgs_max_iter'],input_bounds=(lo,hi),sample_weights=X['train'][masks['train'],0]**2 if anchor else None,val_sample_weights=X['val'][masks['val'],0]**2 if anchor else None)
                wall=time.perf_counter()-t0
                path=ROOT/f'models/{dim}_{method}_seed{seed}.npz';save_bundle(path,b)
                vals={}
                for split in ['test','extrap']:
                    ac=predict_mlp(b,X[split]);ac=ac*X[split][:,:1] if anchor else ac
                    pred=C[split]+ac@pod['Phi'].T;predictions[split].append(pred)
                    vals[split+'_raw']=float(rel_errors(pred,A[split],w).mean())
                    proj=np.minimum(1.,np.maximum(np.maximum(pred,E[split]),gf))
                    vals[split+'_projected']=float(rel_errors(proj,A[split],w).mean())
                log={k:b[k] for k in ['history','best_validation_loss','best_stage','best_iteration','optimizer_success','optimizer_message','optimizer_iterations','seed']}
                log.update(training_seconds=wall,metrics=vals,model_sha256=file_hash(path));logs.append(log)
                print(f'TRAIN {dim}/{method} seed={seed} wall={wall:.2f}s test={vals["test_raw"]:.3e}',flush=True)
            for split in predictions:
                pred=np.stack(predictions[split]);proj=np.minimum(1.,np.maximum(np.maximum(pred,E[split]),gf))
                np.savez_compressed(ROOT/f'results/{dim}_{method}_{split}_predictions.npz',raw=pred,projected=proj,reference=A[split],european=E[split],params=data[split]['params'],tau=data[split]['tau'],v=v,x=x,seeds=np.array(CONFIG['seeds']))
            dump(ROOT/f'logs/{dim}_{method}_training.json',logs)
            entry={'dimension':dim,'method':method,'rank':pod['r'],'seeds':CONFIG['seeds'],'training_seconds':sum(l['training_seconds'] for l in logs)}
            for split in ['test','extrap']:
                for variant in ['raw','projected']:
                    z=np.load(ROOT/f'results/{dim}_{method}_{split}_predictions.npz');errs=rel_errors(z[variant],A[split],w);sm=errs.mean(axis=1)
                    entry[f'{split}_{variant}']={'mean':float(sm.mean()),'seed_std':float(sm.std(ddof=1)),'worst_sample':float(errs.max()),'seed_means':sm.tolist()}
            rows.append(entry);dump(ROOT/'results/model_metrics.json',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['provenance','data','train','all']);args=parser.parse_args()
    if args.stage in ['provenance','all']:provenance()
    if args.stage in ['data','all']:generate()
    if args.stage in ['train','all']:train()
