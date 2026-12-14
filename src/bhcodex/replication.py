"""Independent mpmath metric definitions, derivative-based orbit solver.
Uses shared branch seeds only to select the same physical extrema; does
not import the symbolic metric expressions or double-precision root equations.
"""
import mpmath as mp
import numpy as np
from .geometry import fingerprint

def metric_functions(name,p):
    R=lambda x:x
    if name=="schwarzschild" or p==0:A=lambda x:1-2/x
    elif name=="hayward":A=lambda x:1-2*x*x/(x**3+2*p*p)
    elif name=="bardeen":A=lambda x:1-2*x*x/(x*x+p*p)**mp.mpf("1.5")
    elif name=="dymnikova":A=lambda x:1+2*mp.expm1(-x**3/(2*p*p))/x
    elif name=="simpson_visser":
        R=lambda x:mp.sqrt(x*x+p*p)
        A=lambda x:1-2/R(x)
    elif name=="reissner_nordstrom":A=lambda x:1-2/x+p*p/x**2
    else:raise ValueError("unknown model")
    return A,R

def replicate(name,u,digits=80):
    base=fingerprint(name,float(u))
    with mp.workdps(digits):
        p=mp.mpf(str(u));A,R=metric_functions(name,p)
        H=lambda x:R(x)**2
        E2=lambda x:A(x)**2*mp.diff(H,x)/(A(x)*mp.diff(H,x)-H(x)*mp.diff(A,x))
        x0=mp.mpf(str(base["r_isco"]))
        x=mp.findroot(lambda z:mp.diff(E2,z),(x0*mp.mpf(".999"),x0*mp.mpf("1.001")))
        k=6**mp.mpf("1.5")*mp.sqrt(mp.diff(A,x)/mp.diff(H,x))
        W=lambda z:-R(z)**4*A(z)
        if name=="simpson_visser" and p>=mp.mpf("1.5"):z=mp.mpf(0)
        else:
            z0=mp.mpf(str(base["r_volume"]))
            z=mp.findroot(lambda t:mp.diff(W,t),(z0*mp.mpf(".999"),z0*mp.mpf("1.001")))
        c=mp.sqrt(W(z)*16/27)
        return dict(model=name,u=str(u),digits=digits,K_norm=mp.nstr(k,40),
            C_norm=mp.nstr(c,40),r_isco=mp.nstr(x,40),r_volume=mp.nstr(z,40),
            delta_K=abs(float(k)-base["K_norm"]),delta_C=abs(float(c)-base["C_norm"]))

def convergence(name,u):
    a=replicate(name,u,70);b=replicate(name,u,100)
    with mp.workdps(70):
        return dict(**b,precision_agreement=max(float(abs(mp.mpf(a[k])-mp.mpf(b[k]))) for k in ("K_norm","C_norm")))
