"""Separate synthetic exterior signatures from unobservable interior descriptors.
Known static model, areal emission radius R/M and distance are assumptions.
The shadow is the geometric critical diameter, not a measured emission ring.
"""
import math,itertools
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import least_squares
NAMES=("orbital_frequency_Hz","radial_frequency_Hz","critical_diameter_rad","static_redshift_factor")
@lru_cache(maxsize=4096)
def _critical(model,u):
    from bhruler3.optics import critical_impact
    return critical_impact(model,u)
@lru_cache(maxsize=65536)
def shape(model,q,R=8.):
    from bhruler3.geometry import CAPS,landmarks,orbit,jets
    from bhruler3.optics import critical_impact
    if q<0 or q>=CAPS[model]**2 and q!=0:raise ValueError("deformation")
    u=math.sqrt(q);f=orbit(model,R,u)
    if f["radial2"]<=0:raise ValueError("unstable orbit")
    return np.array([math.sqrt(f["omega2"])/(2*math.pi),math.sqrt(f["radial2"])/(2*math.pi),2*_critical(model,u),math.sqrt(jets(model,R,u)[0])])
def signature(model,logm,q,R=8.,distance_pc=1000.):
    from bhruler3.geometry import scales
    if distance_pc<=0:raise ValueError("distance")
    rg,tg=scales(math.exp(logm));d=distance_pc*3.085677581491367e16
    return shape(model,float(q),R)*np.array([1/tg,1/tg,rg/d,1.])
def record(model,logm,q,**kw):
    f=signature(model,logm,q,**kw)
    return dict(zip(NAMES,map(float,f)))|dict(origin="synthetic_metric_prediction",model=model,mass_msun=math.exp(logm),q=q,observed=False,interior_descriptor_status="not an astronomical observable")
def log_signature(model,theta,R=8.,distance_pc=1000.):
    return np.log(signature(model,*theta,R,distance_pc))
def jacobian(model,theta):
    from bhruler3.geometry import CAPS
    t=np.asarray(theta,float);J=np.empty((4,2));J[:,0]=[-1,-1,1,0]
    h=min(1e-5,(CAPS[model]**2-t[1])/2)
    if h<=0:raise ValueError("interior parameter")
    left=max(0.,t[1]-h);right=t[1]+h
    J[:,1]=(log_signature(model,[t[0],right])-log_signature(model,[t[0],left]))/(right-left)
    return J
def fisher(model,theta,cov,indices=None):
    idx=np.arange(4) if indices is None else np.asarray(indices)
    J=jacobian(model,theta)[idx];C=np.asarray(cov)[np.ix_(idx,idx)]
    return J.T@np.linalg.solve(C,J)
def selection(model,theta,cov,prior=(.2,.1),count=2):
    P=np.diag(prior);rows=[]
    for ids in itertools.combinations(range(4),count):
        F=fisher(model,theta,cov,ids)
        rows.append(dict(indices=ids,observables=";".join(NAMES[i] for i in ids),rank=int(np.linalg.matrix_rank(F)),information_nats=.5*np.linalg.slogdet(np.eye(2)+P@F@P)[1]))
    return sorted(rows,key=lambda x:-x["information_nats"])
def fit(model,obs,cov):
    from bhruler3.geometry import CAPS
    if CAPS[model]<=0:raise ValueError("parameterized models only")
    L=np.linalg.cholesky(cov);cap=.999*CAPS[model]**2
    def residual(t):return np.linalg.solve(L,log_signature(model,t)-obs)
    f=least_squares(residual,[math.log(10),cap/2],bounds=([math.log(3),0],[math.log(30),cap]),xtol=1e-10,ftol=1e-10,gtol=1e-10)
    return dict(mass=float(math.exp(f.x[0])),q=float(f.x[1]),chi2=float(f.fun@f.fun),success=bool(f.success))
def posterior(model,obs,cov,n=41):
    from bhruler3.geometry import CAPS
    cap=.999*CAPS[model]**2
    # Uniform prior in log mass and q, midpoint grid, not invariant prior.
    ms=np.linspace(math.log(3),math.log(30),n+1);qs=np.linspace(0,cap,n+1)
    th=np.array([(m,q) for m in (ms[1:]+ms[:-1])/2 for q in (qs[1:]+qs[:-1])/2])
    pred=np.array([log_signature(model,t) for t in th])
    z=np.linalg.solve(np.linalg.cholesky(cov),(pred-obs).T).T
    lp=-.5*np.sum(z*z,axis=1);weights=np.exp(lp-logsumexp(lp))
    return th,weights,float(logsumexp(lp)-math.log(len(lp)))

def profile_information(model,theta,cov):
    """Whitened local q sensitivity after profiling out log mass.
    A value times the q-range much below one is weak resolution at the assumed noise scale.
    This diagnostic is local, not a theorem of global identifiability."""
    J=np.linalg.solve(np.linalg.cholesky(cov),jacobian(model,theta))
    m,q=J.T
    projected=q-m*np.dot(m,q)/np.dot(m,m)
    from bhruler3.geometry import CAPS
    sensitivity=float(np.linalg.norm(projected))
    return dict(profile_sensitivity=sensitivity,range_snr=sensitivity*CAPS[model]**2,
                numerical_recovery_gate=bool(sensitivity>1e-2))
def profile_curve(model,obs,cov,n=101):
    """Exact conditional optimum in log mass for each q, with mass bounds.
    Log-signatures are affine in log M. Returns a diagnostic profile, not posterior."""
    from bhruler3.geometry import CAPS
    L=np.linalg.cholesky(cov);direction=np.linalg.solve(L,np.array([-1.,-1.,1.,0.]))
    rows=[]
    for q in np.linspace(0,.999*CAPS[model]**2,n):
        d=np.linalg.solve(L,log_signature(model,[0.,q])-obs)
        lm=float(np.clip(-np.dot(d,direction)/np.dot(direction,direction),math.log(3),math.log(30)))
        r=d+lm*direction
        rows.append(dict(q=float(q),mass=math.exp(lm),chi2=float(r@r)))
    return rows
