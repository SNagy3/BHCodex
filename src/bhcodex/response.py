"""Gauge-aware linear response about Schwarzschild, fixed mass and time units.

A=A0+e*h, R=r+e*q, B=(1+2e*p)/A. In areal gauge the physical
perturbations are H=h-A0'*q, P=p-q'. Require smooth horizon-regular p.
The constant-radius volume family, not global maximality, is assumed.
"""
import sympy as sp
import numpy as np
from .geometry import r
from functools import lru_cache

NAMES=("K_norm","C_norm","shadow_norm","eta_norm","area_norm",
       "kappa_norm","radial_epicyclic_norm_R8","kretschmann_norm_R8")
A0=1-2/r

@lru_cache(None)
def _local_formulas():
    # Independent areal-coordinate jets, avoiding differentiation of unknown functions.
    A,dA,ddA,P,dP=sp.symbols("A dA ddA P dP",real=True)
    invB=A*sp.exp(-2*P)
    B=1/invB
    dB=B*(2*dP-dA/A)
    F=(ddA-2*dA**2/A+3*dA/r)/(2*B)
    k1=ddA/(2*A*B)-dA**2/(4*A*A*B)-dA*dB/(4*A*B*B)
    k2=dA/(2*A*B*r)
    k3=dB/(2*B*B*r)
    k4=(1-1/B)/r**2
    Q=4*(k1*k1+2*k2*k2+2*k3*k3+k4*k4)
    base={A:A0,dA:sp.diff(A0,r),ddA:sp.diff(A0,r,2),P:0,dP:0,r:8}
    base={k:sp.sympify(v).subs(r,8) for k,v in base.items()}
    def gradient(expr,root):
        denom=expr.subs(base)
        return tuple(sp.simplify(sp.diff(expr,k).subs(base)/denom/(2 if root else 1)) for k in (A,dA,ddA,P,dP))
    return gradient(F,True),gradient(Q,False)

def response(h,p=0,q=0):
    """Eight normalized derivatives. q is coordinate-radius perturbation.
    p parameterizes sqrt(A B) in the original coordinate. A pure radial
    reparameterization has h=A0'*q and p=q', giving zero response.
    """
    h,p,q=map(sp.sympify,(h,p,q))
    H=sp.simplify(h-sp.diff(A0,r)*q); P=sp.simplify(p-sp.diff(q,r))
    v=lambda expr,x:expr.subs(r,x)
    K=sp.Rational(3,2)*v(2*r*r*sp.diff(H,r,2)+3*r*sp.diff(H,r)+H,6)
    C=-sp.Rational(3,2)*v(H,sp.Rational(3,2))
    shadow=-sp.Rational(3,2)*v(H,3)
    eta=-sp.sqrt(2)*v(H/3+2*sp.diff(H,r),6)/(1-sp.sqrt(sp.Rational(8,9)))
    area=-2*v(H,2)
    kappa=v(2*sp.diff(H,r)+2*H-P,2)
    jets=[v(z,8) for z in (H,sp.diff(H,r),sp.diff(H,r,2),P,sp.diff(P,r))]
    f,g=_local_formulas()
    return dict(zip(NAMES,map(sp.simplify,[K,C,shadow,eta,area,kappa,
        sum(a*b for a,b in zip(f,jets)),sum(a*b for a,b in zip(g,jets))])))

def response_matrix(basis):
    """Columns are declared (h,p,q) basis functions; no implicit scaling."""
    columns=[response(*b) for b in basis]
    return sp.Matrix([[c[key] for c in columns] for key in NAMES])

def kernel_report(basis,indices=None,covariance=None):
    from .inference import identifiability
    J=np.array(response_matrix(basis),float)
    if indices is not None:J=J[list(indices)]
    cov=np.eye(J.shape[0]) if covariance is None else covariance
    return identifiability(J,cov)
