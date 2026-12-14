"""Exact Gaussian marginalization of log M and log distance; grid integration in q,R.
Toy exterior log-signatures only, not an astronomical likelihood.
"""
import math
import numpy as np
from scipy.special import logsumexp
from .observable_inference import log_signature
H=np.array([[-1.,0.],[-1.,0.],[1.,-1.],[0.,0.]])
def marginal(model,y,C,n=31,rn=15,prior_mean=None,prior_sd=(.2,.15),R_bounds=(7.,11.)):
    from bhruler3.geometry import CAPS
    y=np.asarray(y);C=np.asarray(C)
    mu=np.array([math.log(10),math.log(1000)]) if prior_mean is None else np.asarray(prior_mean)
    P=np.diag(np.asarray(prior_sd)**2)
    S=C+H@P@H.T;L=np.linalg.cholesky(S)
    gain=np.linalg.solve(S,H@P).T;postcov=P-gain@H@P
    cap=CAPS[model]**2*.999
    qs=(np.arange(n)+.5)/n*cap if cap else np.array([0.])
    rs=R_bounds[0]+(np.arange(rn)+.5)/rn*(R_bounds[1]-R_bounds[0])
    theta=np.array([(q,r) for q in qs for r in rs])
    base=np.array([log_signature(model,[mu[0],q],r,math.exp(mu[1])) for q,r in theta])
    diff=y-base;z=np.linalg.solve(L,diff.T).T
    lp=-.5*(np.sum(z*z,axis=1)+2*np.log(np.diag(L)).sum()+len(y)*math.log(2*math.pi))
    weights=np.exp(lp-logsumexp(lp));conditional=mu+diff@gain.T
    pred=base+(conditional-mu)@H.T
    mean=weights@pred
    var=weights@((pred-mean)**2)+np.diag(C+H@postcov@H.T)
    return dict(theta=theta,weights=weights,log_evidence=float(logsumexp(lp)-math.log(len(lp))),
        conditional_mean=conditional,conditional_cov=postcov,predictive_mean=mean,predictive_sd=np.sqrt(var))
def weighted_quantile(x,w,p):
    i=np.argsort(x);return np.interp(p,np.cumsum(w[i]),x[i])
def nuisance_information(model,theta,C,prior_sd=(.2,.15,.1,1.)):
    """Local q marginal variance including R, log M and log D."""
    lm,ld,q,R=theta
    from bhruler3.geometry import CAPS
    h=min(1e-5,(CAPS[model]**2-q)/2,q/2)
    if h<=0:raise ValueError("interior q required")
    dq=(log_signature(model,[lm,q+h],R,math.exp(ld))-log_signature(model,[lm,q-h],R,math.exp(ld)))/(2*h)
    dr=(log_signature(model,[lm,q],R+1e-4,math.exp(ld))-log_signature(model,[lm,q],R-1e-4,math.exp(ld)))/2e-4
    J=np.column_stack([H,dq,dr]);F=J.T@np.linalg.solve(C,J)
    post=np.linalg.inv(F+np.diag(1/np.asarray(prior_sd)**2))
    return dict(q_sd=float(np.sqrt(post[2,2])),singular_values=np.linalg.svd(np.linalg.solve(np.linalg.cholesky(C),J),compute_uv=False))
