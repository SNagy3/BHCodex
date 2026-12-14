"""Per-spin forecast using only valid atlas rows; no extrapolation.
Thresholds are idealized signal-to-noise, not instrument likelihoods.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

def thresholds(atlas, floors=(.05,.01,.001), significance=1.):
    if significance<=0: raise ValueError("significance must be positive")
    out=[]
    for a,group in atlas.groupby("a"):
        anchor=group[group.domain_flag=="anchor"]
        if len(anchor)!=1: raise ValueError(f"spin {a}: require one anchor")
        k0=float(anchor.K_norm.iloc[0])
        if not np.isfinite(k0) or k0<=0: raise ValueError("invalid anchor")
        good=group[group.domain_flag.isin(["ok","anchor"])].sort_values("u")
        # Never bridge explicitly invalid rows or extend beyond first failure.
        invalid=group[~group.domain_flag.isin(["ok","anchor"])]
        if len(invalid): good=good[good.u<invalid.u.min()]
        x=good.u.to_numpy(float); y=good.K_norm.to_numpy(float)
        if len(x)<2 or x[0]!=0 or np.any(np.diff(x)<=0) or not np.all(np.isfinite(y)):
            raise ValueError(f"invalid scan at spin {a}")
        f=PchipInterpolator(x,y,extrapolate=False)
        for floor in floors:
            if floor<=0: raise ValueError("precision floor must be positive")
            target=significance*floor*k0
            # PCHIP is monotonic within each knot interval; solve both signs.
            roots=[]
            for sign in (-1,1):
                z=sign*(y-k0)-target
                for i in range(len(x)-1):
                    if z[i]<0<=z[i+1]:
                        roots.append(brentq(lambda q:sign*(float(f(q))-k0)-target,x[i],x[i+1]))
            out.append(dict(a=a,sigma=floor,N=significance,u_min=min(roots,default=np.nan),
                            scan_max=x[-1],detectable=bool(roots)))
    return pd.DataFrame(out)
