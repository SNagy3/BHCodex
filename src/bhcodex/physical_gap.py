"""Static spherical vacuum-matched gap: radial and tangential NEC audit."""
import numpy as np
import sympy as sp
from functools import lru_cache
from .tensor_audit import reciprocal
@lru_cache(None)
def profile_jets():
    r,e=sp.symbols("r e",real=True)
    t=(r-sp.Rational(22,10))/sp.Rational(6,10)
    m=1+e*256*t**4*(1-t)**4
    A=1-2*m/r
    return sp.lambdify((r,e),(m,sp.diff(m,r),sp.diff(m,r,2),A,sp.diff(A,r),sp.diff(A,r,2)),"numpy")
def audit():
    rows=[]
    for e in [-.01,.01]:
        for r in np.linspace(2.21,2.79,81):
            m,mp,mpp,A,Ap,App=map(float,profile_jets()(r,e))
            t=reciprocal(A,Ap,App,r,1.,0.)
            tangent=2*mp/r**2-mpp/r
            rows.append(dict(e=e,r=r,m=m,A=A,radial_NEC_8pi=8*np.pi*(t["rho"]+t["pr"]),tangential_NEC_8pi=tangent,
                             tensor_difference=abs(tangent-8*np.pi*(t["rho"]+t["pt"]))))
    return rows
