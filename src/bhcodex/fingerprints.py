"""Local perturbation theorem and multidimensional classification tools."""
import numpy as np
import sympy as sp
from .geometry import r

def linear_response(h):
    """A=1-2/r+epsilon*h(r), R=r, B=1/A; smooth persistent extrema.
    Returns dK/dε and dC/dε. Ratio undefined for zero exterior response.
    """
    dK=sp.Rational(3,2)*(2*r*r*sp.diff(h,r,2)+3*r*sp.diff(h,r)+h).subs(r,6)
    dC=-sp.Rational(3,2)*h.subs(r,sp.Rational(3,2))
    dK,dC=sp.simplify(dK),sp.simplify(dC)
    return dK,dC,None if dK==0 else sp.simplify(dC/dK)

def local_polynomial(K,C,degree=3):
    """Fit C-1 vs K-1, anchored at (1,1). Numerical descriptors, not proof."""
    x=np.asarray(K)-1; y=np.asarray(C)-1
    scale=np.max(np.abs(x))
    if scale<1e-10: raise ValueError("vertical/degenerate fingerprint")
    X=np.column_stack([(x/scale)**i for i in range(1,degree+1)])
    coeff,_,rank,s=np.linalg.lstsq(X,y,rcond=None)
    if rank<degree: raise ValueError("insufficient independent samples")
    return {"coefficients":coeff/scale**np.arange(1,degree+1),
            "condition":s[0]/s[-1],"rms":np.sqrt(np.mean((X@coeff-y)**2))}

def separation(F1,F2,cov):
    """Mahalanobis distance under supplied positive-definite covariance."""
    d=np.asarray(F1)-np.asarray(F2)
    L=np.linalg.cholesky(cov)
    return np.linalg.norm(np.linalg.solve(L,d))
