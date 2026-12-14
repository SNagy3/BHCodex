"""Stationary, axisymmetric r(theta) trial family inside Kerr-like metric.
Not a full maximal hypersurface solution or proof. Sampled constraints require
mesh refinement and independent checking before publication.
"""
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize
from .rotating import candidate_volume,extremal_u
from .geometry import C0

def trial_volume(a,u,coefficients,mesh=801):
    theta=np.linspace(0,np.pi,mesh)
    x=np.cos(theta)
    # Symmetric even Legendre trial modes; smooth at the poles.
    c=np.asarray(coefficients)
    poly=np.zeros(2*len(c)-1); poly[::2]=c
    r=np.polynomial.legendre.legval(x,poly)
    dr=-np.sin(theta)*np.polynomial.legendre.legval(x,np.polynomial.legendre.legder(poly))
    m=r**3/(r**3+2*u*u)
    delta=r*r-2*m*r+a*a
    margin=-delta-dr*dr
    if np.min(r)<=0 or np.min(margin)<=0: raise ValueError("trial not sampled-spacelike")
    rate=2*np.pi*trapezoid(np.sqrt((r*r+a*a*x*x)*margin)*np.sin(theta),theta)
    return rate,float(np.min(margin))

def optimize_trial(a,u,modes=2,mesh=801):
    if not 1<=modes<=5: raise ValueError("choose 1–5 modes")
    if not 0<=u<extremal_u(a): raise ValueError("outside domain")
    base=candidate_volume(a,u)
    start=np.zeros(modes);start[0]=base["r_candidate"]
    def cost(c):
        try:return -trial_volume(a,u,c,mesh)[0]
        except (ValueError,FloatingPointError):return 1e6+np.linalg.norm(c)
    res=minimize(cost,start,method="Powell",options={"xtol":1e-9,"ftol":1e-10,"maxiter":300})
    # Check on a finer grid and keep the best verified candidate.
    best=start
    if res.success and cost(res.x)<cost(start): best=res.x
    rate,margin=trial_volume(a,u,best,2*mesh-1)
    return dict(a=a,u=u,coefficients=best.tolist(),C_norm=rate/C0,
                constant_r_C_norm=base["C_norm"],sampled_margin=margin,
                optimizer_success=bool(res.success),status="restricted trial family")
