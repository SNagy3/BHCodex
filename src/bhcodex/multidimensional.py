"""Eight-dimensional atlas with geometric evaluation conventions."""
import numpy as np
import pandas as pd
from .geometry import MODELS,fingerprint
from .observables import surface_gravity,radial_epicyclic,curvature
from .response import NAMES
from scipy.optimize import brentq

def vector(model,p):
    f=fingerprint(model,p);m=MODELS[model]
    R8=brentq(lambda x:m.values(x,p)[1]-8.,f["r_horizon"],16.)
    return np.array([f["K_norm"],f["C_norm"],f["shadow_norm"],
        f["efficiency"]/(1-np.sqrt(8/9)),f["horizon_area_norm"],
        4*surface_gravity(model,p),
        radial_epicyclic(model,p)/radial_epicyclic("schwarzschild",0.),
        curvature(model,R8,p)/(48/8**6)])

def adaptive_model(model,tol=1e-4,max_depth=14):
    """Refine based on midpoint interpolation and logarithmic edge coverage.
    Reports unresolved intervals rather than certifying continuum convergence.
    """
    m=MODELS[model]; cache={}; errors=[]; unresolved=[]
    def evaluate(f):
        if f not in cache:
            try: cache[f]=vector(model,float(f*m.u_ext))
            except Exception as e: cache[f]=None;errors.append(dict(model=model,fraction=f,error=str(e)))
        return cache[f]
    def refine(a,b,depth):
        mid=(a+b)/2; l,c,h=map(evaluate,(a,mid,b))
        if any(v is None for v in (l,c,h)):
            unresolved.append((a,b,"failed sample"));return
        err=np.max(np.abs(c-(l+h)/2))
        if err>tol:
            if depth>=max_depth:unresolved.append((a,b,"depth limit"));return
            refine(a,mid,depth+1);refine(mid,b,depth+1)
    knots=np.unique(np.r_[np.linspace(0,.9,10),1-10.**(-np.arange(1,5))])
    if model=="schwarzschild":knots=np.array([0.])
    for k in knots:evaluate(float(k))
    for a,b in zip(knots[:-1],knots[1:]):refine(float(a),float(b),0)
    rows=[dict(model=model,fraction=f,u=f*m.u_ext,**dict(zip(NAMES,v))) for f,v in sorted(cache.items()) if v is not None]
    return pd.DataFrame(rows),errors,unresolved
