"""Public input interface and independent simulation; no participant data."""
from pathlib import Path
import re
import numpy as np
from mat_inputs import load_features

BANDS=('Rel_Delta','Rel_Theta','Rel_Alpha','Rel_Beta','Rel_Gamma')

def _key(value):
    return re.sub(r'[^\w]','',str(value).strip().lower().replace('_','').replace('-',''))

def _strings(values):
    return np.asarray(values).reshape(-1).astype(str)

def load_cubes(roi_file,channel_file):
    r=load_features(roi_file,['roi_data'])['roi_data']
    c=load_features(channel_file,['channel_data'])['channel_data']
    rid=_strings(r['subjIDs']);cid=_strings(c['subjIDs'])
    rk=[_key(x) for x in rid];ck=[_key(x) for x in cid]
    if len(set(rk))!=len(rk) or len(set(ck))!=len(ck):raise ValueError('Duplicate participant keys.')
    common=[i for i,k in enumerate(rk) if k in ck]
    if not common:raise ValueError('No common participant IDs.')
    ic=[ck.index(rk[i]) for i in common]
    rf=[_key(x) for x in _strings(r['featNames'])]
    cf=[_key(x) for x in _strings(c['featNames'])]
    try:rb=[rf.index(_key(x)) for x in BANDS];cb=[cf.index(_key(x)) for x in BANDS]
    except ValueError as exc:raise ValueError('Both cubes require all five Rel_* features.') from exc
    xr=np.asarray(r['X_roi'],float)[common][:,:,rb]
    xc=np.asarray(c['X_chan'],float)[ic][:,:,cb]
    y=np.asarray(r['pctHAMD'],float).reshape(-1)[common]
    yc=np.asarray(c['pctHAMD'],float).reshape(-1)[ic]
    if not np.allclose(y,yc,atol=1e-8,rtol=0):raise ValueError('Cube outcomes differ.')
    return validate(xr,xc,y,rid[common])

def load_arrays(path):
    path=Path(path)
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as z:
            d={k:z[k] for k in z.files}
    elif path.suffix.lower()=='.mat':d=load_features(path,['XR','XC','y','ids','subjectIDs'])
    else:raise ValueError('Use .npz/.mat with XR,XC,y, or --roi/--channels cube paths.')
    ids=d.get('ids',d.get('subjectIDs',None))
    return validate(d['XR'],d['XC'],d['y'],ids)

def validate(xr,xc,y,ids=None):
    xr=np.ascontiguousarray(xr,dtype=np.float64)
    xc=np.ascontiguousarray(xc,dtype=np.float64)
    y=np.ascontiguousarray(np.asarray(y,dtype=np.float64).reshape(-1))
    if xr.shape!=(35,17,5) or xc.shape!=(35,121,5) or y.shape!=(35,):
        raise ValueError('Optimized backend requires XR(35,17,5), XC(35,121,5), y(35,). Use MATLAB for other dimensions.')
    if not all(np.isfinite(a).all() for a in [xr,xc,y]):
        raise ValueError('Optimized backend requires finite features and outcomes; no global imputation is performed.')
    if np.std(y)==0:raise ValueError('The outcome must vary.')
    if np.any(np.sum((xr-xr.mean(0))**2,axis=0)<=1e-12):
        raise ValueError('ROI features must vary across participants.')
    if ids is None:ids=np.array([f'ROW_{i+1:03d}' for i in range(35)])
    ids=_strings(ids)
    if len(ids)!=35 or len({_key(x) for x in ids})!=35:raise ValueError('Provide35 unique IDs, or omit IDs.')
    return xr,xc,y,ids

def synthetic(seed=731021):
    """Generate35 fully simulated participants from independent normal draws."""
    rng=np.random.default_rng(seed);z=rng.normal(size=35)
    xr=-.7+.12*rng.normal(size=(35,17,5));xc=-.7+.18*rng.normal(size=(35,121,5))
    xr[:,0,0]+=.18*z;xc[:,0,0]+=.10*z
    order=np.argsort(z+.25*rng.normal(size=35));y=np.empty(35);y[order]=np.linspace(10,90,35)
    return validate(xr,xc,y,np.array([f'SIM_{i+1:03d}' for i in range(35)]))
