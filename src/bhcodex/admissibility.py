"""Effective Einstein stress tensor (G=8πT), signature -+++.
Static exterior of the B=1/A family; does not specify a matter Lagrangian.
At a trapped point the timelike/radial eigenvalues exchange roles.
"""
import numpy as np
from .observables import derivatives
from .geometry import MODELS

def margins(rho,pr,pt):
    nec=min(rho+pr,rho+pt)
    return dict(NEC=nec,WEC=min(rho,nec),SEC=min(nec,rho+pr+2*pt),
                DEC=min(rho-abs(pr),rho-abs(pt)))

def stress_from_jets(A,Ap,App,R,Rp,Rpp):
    if R<=0 or not np.isfinite([A,Ap,App,R,Rp,Rpp]).all():
        raise ValueError("invalid metric jets")
    # Mixed tensor components in the static coordinate basis.
    rho=(1-A*Rp*Rp-2*A*R*Rpp-Ap*R*Rp)/(8*np.pi*R*R)
    pr=(A*Rp*Rp-1+Ap*R*Rp)/(8*np.pi*R*R)
    pt=(App/2+(A*Rpp+Ap*Rp)/R)/(8*np.pi)
    if A<0:rho,pr=-pr,-rho
    # At A=0 these are limiting eigenvalues, not a static frame.
    return dict(rho=rho,pr=pr,pt=pt,**margins(rho,pr,pt))

def stress(model,x,p):
    if not 0<=p<MODELS[model].u_ext or x<=0:raise ValueError("outside supported domain")
    return stress_from_jets(*derivatives(model,x,p))

def areal_stress(A,Ap,App,F,Fp,r):
    """Independent areal-coordinate exterior with g_rr=1/F, F>0."""
    if min(A,F,r)<=0:raise ValueError("static exterior only")
    rho=(1-F-r*Fp)/(8*np.pi*r*r)
    pr=(F-1+r*F*Ap/A)/(8*np.pi*r*r)
    pt=(F*App/(2*A)-F*Ap*Ap/(4*A*A)+Fp*Ap/(4*A)+(Fp+F*Ap/A)/(2*r))/(8*np.pi)
    return dict(rho=rho,pr=pr,pt=pt,**margins(rho,pr,pt))
