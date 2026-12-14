"""Synthetic classification only: no telescope-specific likelihoods."""
import numpy as np
import pandas as pd
from .inference import grid_posterior
from .response import NAMES

def experiment(atlas,indices=(0,1),sigma=.01,draws=100,seed=2026):
    """Sample equally weighted candidate rows, use same discrete prior.
    Returns model recovery and deformation credible interval coverage.
    This is an in-library, on-grid experiment, not out-of-family validation.
    """
    if sigma<=0 or draws<1:raise ValueError("invalid experiment settings")
    columns=[NAMES[i] for i in indices]
    X=atlas[columns].to_numpy(float); labels=atlas.model.to_numpy()
    if not np.isfinite(X).all():raise ValueError("nonfinite atlas")
    u=atlas.u.to_numpy(float)
    models=np.unique(labels); rng=np.random.default_rng(seed)
    # Equal prior model mass, uniform over its listed knots (not continuous u).
    prior=np.array([-np.log(len(models)*np.sum(labels==label)) for label in labels])
    rows=[]
    for _ in range(draws):
        model=rng.choice(models);idx=rng.choice(np.flatnonzero(labels==model))
        obs=X[idx]+rng.normal(0,sigma,len(indices))
        w=grid_posterior(X,obs,np.eye(len(indices))*sigma*sigma,prior)
        pm=np.array([w[labels==m].sum() for m in models])
        recovered=models[np.argmax(pm)]
        mask=labels==model;order=np.argsort(u[mask]);uu=u[mask][order];ww=w[mask][order]
        cw=np.cumsum(ww/ww.sum()) if ww.sum()>0 else np.full(len(ww),np.nan)
        lo,hi=np.interp([.025,.975],cw,uu) if np.isfinite(cw).all() else (np.nan,np.nan)
        rows.append(dict(truth=model,truth_u=u[idx],predicted=recovered,correct=recovered==model,
            true_model_probability=pm[models==model][0],conditional_u95_lo=lo,conditional_u95_hi=hi,
            covered=lo<=u[idx]<=hi,seed=seed,observables=",".join(columns)))
    return pd.DataFrame(rows)
