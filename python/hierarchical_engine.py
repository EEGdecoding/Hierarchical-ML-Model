"""Current study-dimension optimized two-level LOSO engine.

Expects35 participants,17 ROIs,121 channels and5 relative-power bands. All
label-dependent selection is repeated per permutation. Caches contain X only.
LARS solves the same LASSO objective as the native MATLAB reference.
"""
import numpy as np
from numba import njit, prange
LAM = np.logspace(-4, 1.5, 25)[::-1]

@njit(cache=True)
def lars_predictions(G, xy, xt, lam, n):
    """Original LARS algebra, returning predictions/counts rather than full betas."""
    p = len(xy)
    beta = np.zeros(p); cov = xy.copy()
    # A centered n-row design has rank <=n-1. Leave one spare Cholesky row.
    L = np.zeros((min(p, n + 1), min(p, n + 1)))
    active = np.zeros(p, np.int64); sign = np.zeros(p)
    used = np.zeros(p, np.bool_); blocked = np.zeros(p, np.bool_)
    out = np.zeros((len(lam), 3)); nz = np.zeros(len(lam), np.int64)
    m = 0; nextlam = 0; C = np.max(np.abs(cov)); skip = False
    for step in range(1000):
        while nextlam < len(lam) and lam[nextlam] >= C - 1e-12:
            for v in range(m):
                j = active[v]
                if abs(beta[j]) > 1e-9: nz[nextlam] += 1
                for k in range(3): out[nextlam, k] += xt[k, j] * beta[j]
            nextlam += 1
        if nextlam == len(lam) or C < 1e-12: break
        if not skip:
            j = -1; best = -1.
            for v in range(p):
                if not used[v] and not blocked[v] and abs(cov[v]) > best:
                    j = v; best = abs(cov[v])
            if j < 0: break
            z = np.zeros(m)
            for v in range(m):
                val = G[active[v], j]
                for w in range(v): val -= L[v, w] * z[w]
                z[v] = val / L[v, v]
            diagonal = G[j, j] - np.dot(z, z)
            if diagonal < 1e-12:
                blocked[j] = True; continue
            if m >= L.shape[0]: raise ValueError("Unexpected design rank")
            for v in range(m): L[m, v] = z[v]
            L[m, m] = np.sqrt(diagonal); active[m] = j
            sign[m] = 1 if cov[j] > 0 else -1
            used[j] = True; m += 1
        skip = False
        v = np.zeros(m); w = np.zeros(m)
        for j in range(m):
            val = sign[j]
            for k in range(j): val -= L[j, k] * v[k]
            v[j] = val / L[j, j]
        for j in range(m - 1, -1, -1):
            val = v[j]
            for k in range(j + 1, m): val -= L[k, j] * w[k]
            w[j] = val / L[j, j]
        A = 1 / np.sqrt(np.dot(sign[:m], w)); w *= A
        avec = np.zeros(p)
        for j in range(p):
            for k in range(m): avec[j] += G[j, active[k]] * w[k]
        gamma = C / A
        for j in range(p):
            if used[j] or blocked[j]: continue
            den = A - avec[j]
            if den > 1e-12:
                val = (C - cov[j]) / den
                if val > 1e-12 and val < gamma: gamma = val
            den = A + avec[j]
            if den > 1e-12:
                val = (C + cov[j]) / den
                if val > 1e-12 and val < gamma: gamma = val
        drop = -1
        for j in range(m):
            if abs(w[j]) > 1e-14:
                val = -beta[active[j]] / w[j]
                if val > 1e-12 and val < gamma: gamma = val; drop = j
        newC = max(0., C - gamma * A)
        while nextlam < len(lam) and lam[nextlam] >= newC - 1e-11:
            t = max(0., (C - lam[nextlam]) / A)
            for j in range(m):
                value = beta[active[j]] + t * w[j]
                if abs(value) > 1e-9: nz[nextlam] += 1
                for k in range(3): out[nextlam, k] += xt[k, active[j]] * value
            nextlam += 1
        for j in range(m): beta[active[j]] += gamma * w[j]
        cov -= gamma * avec; C = newC
        if drop >= 0:
            used[active[drop]] = False; beta[active[drop]] = 0.
            R = L[:m, :m].T.copy()
            for j in range(drop, m - 1): R[:, j] = R[:, j + 1]
            for j in range(drop, m - 1):
                a = R[j, j]; b = R[j + 1, j]; radius = np.sqrt(a * a + b * b)
                if radius > 0:
                    co = a / radius; si = b / radius
                    for k in range(j, m - 1):
                        a = R[j, k]; b = R[j + 1, k]
                        R[j, k] = co * a + si * b; R[j + 1, k] = -si * a + co * b
            for j in range(m - 1):
                for k in range(j + 1): L[j, k] = R[k, j]
            for j in range(drop, m - 1): active[j] = active[j + 1]; sign[j] = sign[j + 1]
            m -= 1; skip = True
    while nextlam < len(lam):
        for j in range(m):
            value = beta[active[j]]
            if abs(value) > 1e-9: nz[nextlam] += 1
            for k in range(3): out[nextlam, k] += xt[k, active[j]] * value
        nextlam += 1
    return out, nz

@njit(cache=True)
def target_stats(y, xr, xc, excluded, nex, rmean, rss, xmean, xsd):
    ns = len(nex); ym = np.zeros(ns)
    sl = np.zeros((5, ns, 17)); xy = np.zeros((5, ns, 121))
    sy = np.sum(y); fullr = np.zeros((5, 17)); fullx = np.zeros((5, 121))
    for b in range(5):
        for i in range(35):
            for r in range(17): fullr[b, r] += xr[i, r, b] * y[i]
            for j in range(121): fullx[b, j] += xc[i, j, b] * y[i]
    for s in range(ns):
        n = 35 - nex[s]; value = sy
        for k in range(nex[s]): value -= y[excluded[s, k]]
        ym[s] = value / n
        for b in range(5):
            for r in range(17):
                value = fullr[b, r]
                for k in range(nex[s]):
                    i = excluded[s, k]; value -= xr[i, r, b] * y[i]
                sl[b, s, r] = (value - n * rmean[b, s, r] * ym[s]) / rss[b, s, r]
            for j in range(121):
                value = fullx[b, j]
                for k in range(nex[s]):
                    i = excluded[s, k]; value -= xc[i, j, b] * y[i]
                xy[b, s, j] = (value / n - xmean[b, s, j] * ym[s]) / xsd[b, s, j]
    return ym, sl, xy

@njit(cache=True)
def needed_lambdas(errors, counts, done, incumbent, parent, b, nvalidation):
    """Discard only candidates that provably cannot be selected.

    Remaining squared errors cannot be negative. Their largest possible valid
    denominator is current valid count plus the remaining validation cases.
    Use a strict bound beyond the original tie tolerance.
    """
    remaining = nvalidation - done[parent]
    minimum = int(np.ceil(.6 * nvalidation)); needed = 0
    for l in range(25):
        if counts[parent, b, l] < 0: continue
        upper_count = counts[parent, b, l] + remaining
        if upper_count < minimum or errors[parent, b, l] / max(upper_count, 1) > incumbent[parent] + 1e-10:
            counts[parent, b, l] = -1000000
        else:
            needed = l + 1
    return needed

@njit(cache=True)
def cutoff(y, scores):
    # Descending observed-score thresholds, first strict maximum of floating J.
    order = np.argsort(scores)[::-1]
    npos = np.sum(y); nneg = len(y) - npos
    tp = 0.; fp = 0.; bestj = -1e100; chosen = 0.
    for k in range(len(order)):
        j = order[k]
        if y[j]: tp += 1
        else: fp += 1
        if k + 1 < len(order) and scores[order[k + 1]] == scores[j]: continue
        jj = tp / npos - fp / nneg
        if jj > bestj:
            bestj = jj; chosen = scores[j]
    return chosen, bestj

@njit(cache=True)
def classify(y, outer, inner):
    positive = np.zeros(35, np.bool_); thresholds = np.zeros(35); maxj = np.zeros(35)
    yy = y >= 50
    for i in range(35):
        tr = np.empty(34, np.int64); q = 0
        for j in range(35):
            if j != i: tr[q] = j; q += 1
        c, jj = cutoff(yy[tr], inner[i, tr])
        thresholds[i] = c; maxj[i] = jj; positive[i] = outer[i] >= c
    tp = np.sum(positive & yy); tn = np.sum(~positive & ~yy)
    fp = np.sum(positive & ~yy); fn = np.sum(~positive & yy)
    ba = .5 * (tp / (tp + fn) + tn / (tn + fp))
    return ba, thresholds, maxj, positive, np.array([tp, tn, fp, fn])

@njit(cache=True)
def fit_two_level(y, xr, xc, G, zr, xtest, excluded, nex, pairmap, pairsets,
                  rmean, rss, xmean, xsd, prune=True):
    ym,sl,xy=target_stats(y,xr,xc,excluded,nex,rmean,rss,xmean,xsd)
    rois = np.zeros((5,35),np.int64)
    for b in range(5):
        for i in range(35):
            mse = np.zeros(17)
            for j in range(35):
                if i == j: continue
                child = pairmap[i,j]
                for r in range(17):
                    pred = ym[child]+sl[b,child,r]*(xr[j,r,b]-rmean[b,child,r])
                    mse[r] += (pred-y[j])**2/34
            rois[b,i] = np.argmin(mse)
    errors = np.zeros((35,5,25)); counts = np.zeros((35,5,25),np.int64)
    predictions = np.full((35,5,25,35),np.nan)
    nonzeros = np.full((35,5,25,35),-1,np.int64)
    incumbent = np.full(35,1e100)
    for b in range(5):
        done = np.zeros(35,np.int64)
        for t in range(len(pairsets)):
            i,j = pairsets[t,0],pairsets[t,1];child=35+t
            r0,r1 = rois[b,i],rois[b,j]
            for which in range(2):
                if which == 1 and r0 == r1: continue
                roi = r0 if which == 0 else r1
                need=25
                if prune:
                    need=0
                    if roi == r0: need=max(need,needed_lambdas(errors,counts,done,incumbent,i,b,34))
                    if roi == r1: need=max(need,needed_lambdas(errors,counts,done,incumbent,j,b,34))
                if need == 0: continue
                q=xy[b,child]-sl[b,child,roi]*zr[b,child,:,roi]
                lp,nz=lars_predictions(G[b,child],q,xtest[b,child],LAM[:need],33)
                for side in range(2):
                    parent = i if side == 0 else j
                    if rois[b,parent] != roi: continue
                    test = j if side == 0 else i;slot=1 if side == 0 else 0
                    rp=ym[child]+sl[b,child,roi]*(xr[test,roi,b]-rmean[b,child,roi])
                    for l in range(need):
                        pred=rp+lp[l,slot]
                        predictions[parent,b,l,test]=pred;nonzeros[parent,b,l,test]=nz[l]
                        if counts[parent,b,l]>=0 and nz[l]<=10:
                            errors[parent,b,l]+=(pred-y[test])**2;counts[parent,b,l]+=1
            done[i]+=1;done[j]+=1
        for i in range(35):
            assert done[i]==34
            for l in range(25):
                if counts[i,b,l]>=21:incumbent[i]=min(incumbent[i],errors[i,b,l]/counts[i,b,l])
    outer=np.zeros(35);inner=np.full((35,35),np.nan);inner_nnz=np.full((35,35),-1,np.int64)
    cfg=np.zeros((35,6))
    for i in range(35):
        best=1e100;key0=10000;bb=0;ll=0
        for b in range(5):
            for l in range(25):
                if counts[i,b,l]<21:continue
                mse=errors[i,b,l]/counts[i,b,l];key=(24-l)*5+b
                if mse<best-1e-10 or (abs(mse-best)<1e-10 and key<key0):
                    best=mse;key0=key;bb=b;ll=l
        if key0==10000:raise ValueError('No eligible model')
        rr=rois[bb,i]
        q=xy[bb,i]-sl[bb,i,rr]*zr[bb,i,:,rr]
        pp,nn=lars_predictions(G[bb,i],q,xtest[bb,i],LAM,34)
        outer[i]=ym[i]+sl[bb,i,rr]*(xr[i,rr,bb]-rmean[bb,i,rr])+pp[ll,0]
        cfg[i]=np.array([bb,rr,ll,best,counts[i,bb,ll],nn[ll]],np.float64)
        for j in range(35):
            if i==j:continue
            inner[i,j]=predictions[i,bb,ll,j];inner_nnz[i,j]=nonzeros[i,bb,ll,j]
            if not np.isfinite(inner[i,j]):raise ValueError('Selected validation prediction missing')
    return outer,inner,cfg,inner_nnz

@njit(parallel=True,cache=True)
def permute_two_level(ys,xr,xc,G,zr,xtest,excluded,nex,pairmap,pairsets,rmean,rss,xmean,xsd):
    nb=len(ys);outer=np.zeros((nb,35));inner=np.zeros((nb,35,35));cfg=np.zeros((nb,35,6))
    threshold=np.zeros((nb,35));js=np.zeros((nb,35));ba=np.zeros(nb)
    bio=np.zeros((nb,35),np.bool_);confusion=np.zeros((nb,4),np.int64)
    for p in prange(nb):
        oo,ii,cc,nn=fit_two_level(ys[p],xr,xc,G,zr,xtest,excluded,nex,pairmap,pairsets,rmean,rss,xmean,xsd)
        a,t,j,b,c=classify(ys[p],oo,ii)
        outer[p]=oo;inner[p]=ii;cfg[p]=cc;threshold[p]=t;js[p]=j;ba[p]=a;bio[p]=b;confusion[p]=c
    return outer,inner,cfg,threshold,js,ba,bio,confusion

@njit(parallel=True,cache=True)
def permute_continuous(ys,xr,xc,G,zr,xtest,excluded,nex,pairmap,pairsets,rmean,rss,xmean,xsd):
    nb=len(ys);outer=np.zeros((nb,35));config=np.zeros((nb,35,6))
    for p in prange(nb):
        oo,ii,cc,nn=fit_two_level(ys[p],xr,xc,G,zr,xtest,excluded,nex,pairmap,pairsets,rmean,rss,xmean,xsd)
        outer[p]=oo;config[p]=cc
    return outer,config
