"""X-only caches, current two-level fit, and continuous prediction metrics."""
import itertools,hashlib
import numpy as np
from scipy.stats import rankdata
from hierarchical_engine import fit_two_level,classify,LAM

def build_cache(xr,xc):
    # The cache excludes outcomes. Inner pairs exclude the outer test case and
    # the current validation case; all33/34-person statistics are training-only.
    pairs=np.array(list(itertools.combinations(range(35),2)),np.int64)
    groups=[(i,) for i in range(35)]+list(map(tuple,pairs))
    ns=len(groups);ex=np.full((ns,3),-1,np.int64);nex=np.zeros(ns,np.int64)
    pairmap=np.full((35,35),-1,np.int64)
    G=np.empty((5,ns,121,121));zr=np.empty((5,ns,121,17));xt=np.zeros((5,ns,3,121))
    rm=np.empty((5,ns,17));rss=np.empty((5,ns,17));xm=np.empty((5,ns,121));sd=np.empty((5,ns,121))
    for s,group in enumerate(groups):
        ex[s,:len(group)]=group;nex[s]=len(group)
        if len(group)==2:pairmap[group[0],group[1]]=pairmap[group[1],group[0]]=s
        tr=np.array([j for j in range(35) if j not in group]);te=np.array(group);n=len(tr)
        for b in range(5):
            xx=xc[tr,:,b];mu=xx.mean(0);ss=xx.std(0,ddof=1);ss[ss==0]=1;zz=(xx-mu)/ss
            rr=xr[tr,:,b];rmu=rr.mean(0);rc=rr-rmu
            G[b,s]=zz.T@zz/n;zr[b,s]=zz.T@rc/n;xt[b,s,:len(group)]=(xc[te,:,b]-mu)/ss
            rm[b,s]=rmu;rss[b,s]=(rc*rc).sum(0);xm[b,s]=mu;sd[b,s]=ss
    return [G,zr,xt,ex,nex,pairmap,pairs,rm,rss,xm,sd]

def metrics(y,scores):
    y=np.asarray(y);scores=np.asarray(scores);e=scores-y
    baseline=(y.sum()-y)/(len(y)-1);r=float(np.corrcoef(y,scores)[0,1])
    response=y>=50;np_=int(response.sum());nn=int((~response).sum())
    auc=None
    if np_ and nn:
        auc=float((rankdata(scores)[response].sum()-np_*(np_+1)/2)/(np_*nn))
    return dict(Pearson_r=r,Prediction_R2=float(1-e@e/np.sum((y-y.mean())**2)),
        MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(np.mean(e**2))),
        NRMSE=float(np.sqrt(np.mean(e**2)/np.mean((y-baseline)**2))),Responder_AUC=auc)

def fit(y,xr,xc,cache,classification=True,prune=True):
    outer,inner,config,nonzero=fit_two_level(y,xr,xc,*cache,prune)
    if not np.isfinite(outer).all():raise RuntimeError('Missing outer OOF score.')
    result=dict(scores=outer,inner_scores=inner,configuration=config,inner_nonzero=nonzero,
        metrics=metrics(y,outer))
    if classification:
        response=y>=50
        if min(response.sum(),(~response).sum())<2:
            raise ValueError('Same-inner Youden requires at least two participants in each response class.')
        ba,thresholds,j,bio,conf=classify(y,outer,inner)
        tp,tn,fp,fn=map(int,conf)
        result['classification']=dict(Balanced_accuracy=float(ba),Accuracy=(tp+tn)/35,
            Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp),PPV=tp/(tp+fp) if tp+fp else None,NPV=tn/(tn+fn) if tn+fn else None,
            TP=tp,TN=tn,FP=fp,FN=fn)
        result.update(thresholds=thresholds,training_J=j,bio_positive=bio)
    return result

def fingerprint(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        a=np.ascontiguousarray(a);h.update(str((a.shape,str(a.dtype))).encode());h.update(a.tobytes())
    return h.hexdigest()
