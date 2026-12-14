"""Static core horizons and an exact triple-root modification.
Kinematic geometry only: not a nonlinear or semiclassical stability model.
"""
import numpy as np
from scipy.optimize import brentq
from .nonuniqueness import core
from .admissibility import stress_from_jets

def horizons_core(b):
    if not 0<b<1.5:raise ValueError("core domain")
    x=brentq(lambda r:core(r,b)["A"],0,b,xtol=1e-14)
    k=abs(core(x,b)["Ap"])/2
    return dict(b=b,r_inner=x,r_outer=2.,kappa_inner=k,kappa_outer=.25,
                inner_crossing="simple",log_blueshift_per_v=k)

def triple_core(r,b,inner=None):
    """Replace A with A³/L² near its inner zero, blending with a C³ cutoff.
    L bounds |A| throughout support because 0<=m<=1 and support stays r>0.
    Thus A_new retains sign and is no more negative than A, preserving
    the restricted volume maximum. Energy conditions must be rechecked.
    """
    f=core(r,b);x=horizons_core(b)["r_inner"] if inner is None else inner
    w=.4*min(x,b-x);s=abs((r-x)/w)
    if s>=1:return f
    L=1+2/(x-w)
    if s<=.5:
        z=1.;zp=zpp=0.
    else:
        t=2*(1-s);tp=-2*np.sign(r-x)/w
        z=t**4*(35-84*t+70*t*t-20*t**3)
        zp=140*t**3*(1-t)**3*tp
        zpp=420*t*t*(1-t)**2*(1-2*t)*tp**2
    A,Ap,App=(f[k] for k in ("A","Ap","App"))
    d=A**3/L**2-A
    dp=(3*A*A/L**2-1)*Ap
    dpp=(3*A*A/L**2-1)*App+6*A*Ap*Ap/L**2
    A,Ap,App=A+z*d,Ap+zp*d+z*dp,App+zpp*d+2*zp*dp+z*dpp
    # Evaluate the plateau directly to avoid catastrophic cancellation.
    if s<=.5:
        v,vp,vpp=(f[k] for k in ("A","Ap","App"))
        A=v**3/L**2;Ap=3*v*v*vp/L**2;App=(6*v*vp*vp+3*v*v*vpp)/L**2
    st=stress_from_jets(A,Ap,App,r,1.,0.)
    return dict(A=A,Ap=Ap,App=App,mass=r*(1-A)/2,
                kretschmann=App**2+4*(Ap/r)**2+4*((1-A)/r**2)**2,**st)

def triple_horizon(b):
    h=horizons_core(b);x=h["r_inner"];w=.4*min(x,b-x);L=1+2/(x-w)
    return dict(**{k:v for k,v in h.items() if k not in ("kappa_inner","inner_crossing","log_blueshift_per_v")},
        kappa_inner=0.,inner_crossing="triple",A_third_derivative=6*core(x,b)["Ap"]**3/L**2,
        log_blueshift_per_v=0.,status="zero linear surface gravity; stability unproved")
