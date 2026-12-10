"""Portable current nested-LOSO model and full-pipeline outcome permutations.

Run --help for private-input and synthetic examples. No participant data are
bundled. Generated outputs are data-dependent and must stay out of GitHub.
"""
from pathlib import Path
import os,sys,argparse,json,csv,time,hashlib

def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8');tmp.replace(path)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--synthetic',action='store_true',help='Generate new simulated features; never read patient data.')
    group.add_argument('--input',type=Path,help='.npz/.mat containing XR,XC,y; optional IDs.')
    group.add_argument('--roi',type=Path,help='ROI feature cube MAT; also supply --channels.')
    ap.add_argument('--channels',type=Path)
    ap.add_argument('--output',type=Path,default=Path('outputs/model_run'))
    ap.add_argument('--permutations',type=int,default=5000)
    ap.add_argument('--seed',type=int,default=20261121)
    ap.add_argument('--simulation-seed',type=int,default=731021)
    ap.add_argument('--threads',type=int,default=min(8,os.cpu_count() or 1))
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--no-classification',action='store_true',help='Continuous OOF r only; omit same-inner Youden statistics.')
    ap.add_argument('--include-ids',action='store_true',help='Write supplied input IDs into local OOF output; keep private.')
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    if a.permutations<0 or a.batch<1 or a.threads<1:ap.error('Require permutations>=0, batch>=1 and threads>=1.')
    if bool(a.roi)!=bool(a.channels):ap.error('--roi and --channels must be supplied together.')
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    os.environ.setdefault('NUMBA_CACHE_DIR',str(a.output/'runtime/numba_cache'))
    sys.path.insert(0,str(Path(__file__).resolve().parent/'python'))
    import numpy as np
    from numba import set_num_threads,config as numba_config
    import numba,scipy,h5py,platform
    from model_io import synthetic,load_arrays,load_cubes
    from pipeline import build_cache,fit,fingerprint
    from hierarchical_engine import permute_two_level,permute_continuous,LAM
    set_num_threads(min(a.threads,numba_config.NUMBA_NUM_THREADS))
    if a.synthetic:xr,xc,y,ids=synthetic(a.simulation_seed)
    elif a.input:xr,xc,y,ids=load_arrays(a.input)
    else:xr,xc,y,ids=load_cubes(a.roi,a.channels)
    # The distributed MAT example and --synthetic use the same generated cohort.
    # Compare the arrays and IDs so that arbitrary user files keep their provenance.
    simulation_seed = a.simulation_seed if a.synthetic else None
    if not a.synthetic and np.array_equal(ids, [f'SIM_{i:03d}' for i in range(1, 36)]):
        if all(np.array_equal(actual, expected)
               for actual, expected in zip((xr, xc, y, ids), synthetic())):
            simulation_seed = 731021
    classify=not a.no_classification;started=time.monotonic()
    cache=build_cache(xr,xc);observed=fit(y,xr,xc,cache,classify)
    if not np.isfinite(observed['metrics']['Pearson_r']):raise RuntimeError('Nonfinite observed Pearson r.')
    engine=Path(__file__).resolve().parent/'python/hierarchical_engine.py'
    package_root=engine.parent.parent
    sources=[package_root/'run_model.py']+sorted(engine.parent.glob('*.py'))
    plan=dict(N=35,ROIs=17,Channels=121,Bands=5,CV_levels=2,Outer_train_N=34,Inner_train_N=33,
        Permutations=a.permutations,Seed=a.seed,RNG='NumPy default_rng / PCG64',Classification=classify,
        Synthetic=simulation_seed is not None,Simulation_seed=simulation_seed,
        Input_fingerprint=fingerprint(xr,xc,y),Engine_SHA256=hashlib.sha256(engine.read_bytes()).hexdigest(),
        Source_SHA256={str(p.relative_to(package_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        Versions=dict(Python=platform.python_version(),NumPy=np.__version__,SciPy=scipy.__version__,Numba=numba.__version__,h5py=h5py.__version__),
        Permutation='Shuffle continuous pctHAMD; repeat all outcome-dependent selections, fits, inner scores and optional thresholds',
        P_r='Two-sided absolute Pearson r, plus-one',P_BA='One-sided greater balanced accuracy, plus-one' if classify else None)
    planpath=a.output/'analysis_plan.json'
    if a.resume:
        if not planpath.exists():raise RuntimeError('No existing run plan to resume.')
        if json.loads(planpath.read_text())!=plan:raise RuntimeError('Resume inputs/configuration/source differ.')
    elif (a.output/'checkpoint.npz').exists():
        raise RuntimeError('Existing checkpoint: use --resume or a different output directory.')
    atomic_json(planpath,plan)
    with (a.output/'outer_fold_predictions.csv').open('w',newline='',encoding='utf8') as f:
        fields=['Row','Outcome_pctHAMD','OOF_score','Band_index','ROI_index','Lambda','Valid_inner_N','Final_nonzero_channels']
        if a.include_ids:fields.insert(1,'ID')
        if classify:fields+=['Youden_threshold','Bio_positive']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i in range(35):
            c=observed['configuration'][i]
            row=dict(Row=i+1,Outcome_pctHAMD=y[i],OOF_score=observed['scores'][i],Band_index=int(c[0])+1,
                ROI_index=int(c[1])+1,Lambda=LAM[int(c[2])],Valid_inner_N=int(c[4]),Final_nonzero_channels=int(c[5]))
            if a.include_ids:row['ID']=ids[i]
            if classify:row.update(Youden_threshold=observed['thresholds'][i],Bio_positive=int(observed['bio_positive'][i]))
            w.writerow(row)
    np.savez_compressed(a.output/'observed_model_outputs.npz',OOF=observed['scores'],
        inner_scores=observed['inner_scores'],configuration=observed['configuration'],inner_nonzero=observed['inner_nonzero'])
    result=dict(Continuous_metrics=observed['metrics'],Valid_permutations=0,Failed_permutations=0,
        Synthetic=simulation_seed is not None,N=35,CV_levels=2)
    if classify:result['Classification_metrics']=observed['classification']
    print(json.dumps({'Observed':result}),flush=True)
    B=a.permutations
    if B:
        rng=np.random.default_rng(a.seed)
        indices=np.array([rng.permutation(35) for _ in range(B)],dtype=np.int64)
        null_r=np.full(B,np.nan);null_ba=np.full(B,np.nan);done=0
        if a.resume and (a.output/'checkpoint.npz').exists():
            with np.load(a.output/'checkpoint.npz',allow_pickle=False) as cp:
                done=int(cp['completed']);null_r[:done]=cp['null_r'][:done]
                if classify:null_ba[:done]=cp['null_ba'][:done]
            if not 0<=done<=B or not np.isfinite(null_r[:done]).all():raise RuntimeError('Invalid checkpoint.')
        for begin in range(done,B,a.batch):
            end=min(begin+a.batch,B);ys=y[indices[begin:end]]
            try:
                if classify:
                    z=permute_two_level(ys,xr,xc,*cache);scores=z[0];null_ba[begin:end]=z[5]
                else:scores,_=permute_continuous(ys,xr,xc,*cache)
                for k in range(end-begin):
                    null_r[begin+k]=np.corrcoef(ys[k],scores[k])[0,1]
                if not np.isfinite(null_r[begin:end]).all():raise RuntimeError('Nonfinite null correlation.')
                if classify and not np.isfinite(null_ba[begin:end]).all():raise RuntimeError('Nonfinite null balanced accuracy.')
            except Exception as exc:
                atomic_json(a.output/'failure.json',dict(Batch_start=begin+1,Batch_end=end,
                    Error_type=type(exc).__name__,Reason=str(exc),
                    Message='Pipeline failure; no permutations were silently dropped. Fix and rerun/resume.'))
                raise
            tmp=a.output/'checkpoint.tmp.npz'
            np.savez_compressed(tmp,completed=end,null_r=null_r,null_ba=null_ba)
            tmp.replace(a.output/'checkpoint.npz')
            atomic_json(a.output/'progress.json',dict(Completed=end,Requested=B,Elapsed_seconds=time.monotonic()-started))
            print(json.dumps({'Completed':end,'Requested':B}),flush=True)
        exceed_r=int(np.sum(abs(null_r)>=abs(observed['metrics']['Pearson_r'])))
        result.update(Valid_permutations=B,Pearson_r_exceedances=exceed_r,P_r_two_sided=(1+exceed_r)/(B+1))
        if classify:
            exceed_ba=int(np.sum(null_ba>=observed['classification']['Balanced_accuracy']-1e-12))
            result.update(Balanced_accuracy_exceedances=exceed_ba,P_balanced_accuracy_one_sided=(1+exceed_ba)/(B+1))
        with (a.output/'permutation_null.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow(['Permutation','Pearson_r']+(['Balanced_accuracy'] if classify else []))
            for k in range(B):w.writerow([k+1,null_r[k]]+([null_ba[k]] if classify else []))
    result['Elapsed_seconds']=time.monotonic()-started
    atomic_json(a.output/'model_results.json',result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
