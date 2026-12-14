"""Local response plus nonlocal offset derivative in the logarithmic class."""
import sympy as sp
import numpy as np
import mpmath as mp
from .geometry import r
from .response import A0,response_matrix
from functools import lru_cache

def local(h,p=0,q=0):
    h,p,q=map(sp.sympify,(h,p,q))
    H=h-sp.diff(A0,r)*q;P=p-sp.diff(q,r)
    s=sp.Rational(3,2)
    dw=-r**4*H
    dr=sp.diff(dw,r).subs(r,s)/9
    dk=12*dr-sp.diff(dw,r,2).subs(r,s)/2
    L=P.subs(r,s)+4*dr/s+sp.Rational(3,2)*H.subs(r,s)-dk/9
    return sp.simplify(dr/s),sp.simplify(L)

def offset_response(h,p=0,q=0,digits=55):
    """Derivative with moving star and horizon via affine pullback to [0,1].
    The unperturbed gap factors exactly; the differentiated gap has a
    double zero at the star. Numerical integration, not interval certificate.
    """
    h,p,q=map(sp.sympify,(h,p,q))
    H=h-sp.diff(A0,r)*q;P=p-sp.diff(q,r)
    s=sp.Rational(3,2);w=2*r**3-r**4;dw=-r**4*H
    dr=sp.diff(dw,r).subs(r,s)/9;dh=-2*H.subs(r,2)
    x=sp.symbols("x",real=True);R=s+x/2;Rdot=dr+(dh-dr)*x
    c=sp.sqrt(sp.Rational(27,16));cdot=dw.subs(r,s)/(2*c)
    gap=x/2*sp.sqrt(R**2+R+sp.Rational(3,4))
    numerator=sp.factor(dw.subs(r,s)-dw.subs(r,R)-sp.diff(w,r).subs(r,R)*Rdot)
    # Cancel the exact double zero before evaluation at the lower endpoint.
    gapdot=sp.cancel(numerator/x)/sp.sqrt(R**2+R+sp.Rational(3,4))
    base=R**4/(gap+c)/2
    deriv=base*(P.subs(r,R)+4*Rdot/R+2*(dh-dr)-(gapdot+cdot)/(gap+c))
    f=sp.lambdify(x,base,"mpmath");g=sp.lambdify(x,deriv,"mpmath")
    with mp.workdps(digits):
        return mp.quad(g,[0,1])/mp.quad(f,[0,1])

@lru_cache(None)
def matrix_audit():
    basis=[(r**(-n),0,0) for n in range(2,10)]+[(0,r**(-n),0) for n in range(2,6)]
    old=response_matrix(basis)
    extra=sp.Matrix(2,len(basis),lambda i,j:local(*basis[j])[i])
    local_matrix=old.col_join(extra)
    # Numerical offset projection onto the exact local nullspace.
    with mp.workdps(55):
        offsets=[offset_response(*b) for b in basis]
        ns=local_matrix.nullspace()
        projections=[mp.fsum(offsets[i]*mp.mpf(str(sp.N(z[i],55))) for i in range(len(basis))) for z in ns]
        numerical=np.vstack((np.array(local_matrix,float),np.array(offsets,float)))
        scaled=numerical/np.maximum(np.linalg.norm(numerical,axis=1,keepdims=True),1e-300)
        singular=np.linalg.svd(scaled,compute_uv=False)
    return dict(old_rank=old.rank(),local_rank=local_matrix.rank(),basis_dimension=len(basis),
                local_nullity=len(ns),offset_projections=[float(v) for v in projections],
                singular_values=singular.tolist(),matrix=numerical.tolist(),
                offset_rank_status="numerical polynomial-basis projection; exact additional rank with compact bump witness")
