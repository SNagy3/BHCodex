"""Prototype Gaussian grid likelihood and local identifiability diagnostics.
Not observational inference until a calibrated observation model is supplied.
"""
import numpy as np
from scipy.special import logsumexp

def grid_posterior(predictions, observed, covariance, log_prior_mass):
    """Discrete posterior weights. Prior must include quadrature cell masses."""
    p=np.asarray(predictions,float); obs=np.asarray(observed,float)
    L=np.linalg.cholesky(covariance)
    residual=np.linalg.solve(L,(p-obs).T).T
    logw=-.5*np.sum(residual**2,axis=1)+np.asarray(log_prior_mass,float)
    z=logsumexp(logw)
    if not np.isfinite(z): raise ValueError("no finite posterior support")
    return np.exp(logw-z)

def identifiability(jacobian,covariance,rtol=1e-8):
    """Whitened Jacobian SVD; parameter scales must be specified by caller."""
    W=np.linalg.solve(np.linalg.cholesky(covariance),np.asarray(jacobian,float))
    _,s,vh=np.linalg.svd(W,full_matrices=True)
    rank=int(np.sum(s>rtol*s[0])) if len(s) and s[0]>0 else 0
    return {"singular_values":s,"rank":rank,"null_directions":vh[rank:]}
