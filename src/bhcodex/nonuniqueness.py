"""Exact eight-observable non-uniqueness in a declared metric class.
Regular center matched below the Schwarzschild volume extremum.
No global maximal-slice, dynamical stability or matter-model claim.
"""
import numpy as np
from .admissibility import margins,areal_stress
from .geometry import C0

def core(r,b):
    """Density proportional to (1-(r/b)^2)^3 inside r=b.
    Mass m(∞)=1, metric at least C^3 at the match. 0<b<1.5.
    Returns lapse, its jets, mass, effective rho and pressures, curvature.
    """
    if not 0<b<1.5 or r<0:raise ValueError("require 0<b<1.5 and r>=0")
    c=315/(16*b**3)
    if r==0:
        rho=c/(4*np.pi)
        return dict(A=1.,Ap=0.,App=-4*c/3,mass=0.,rho=rho,pr=-rho,pt=-rho,
            kretschmann=96*(c/3)**2,**margins(rho,-rho,-rho))
    if r>=b:
        m=1.;mp=mpp=0.
        A=1-2/r;Ap=2/r**2;App=-4/r**3
    else:
        x=r/b
        m=315/16*(x**3/3-3*x**5/5+3*x**7/7-x**9/9)
        mp=315/(16*b)*x*x*(1-x*x)**3
        mpp=315/(16*b*b)*(2*x*(1-x*x)**3-6*x**3*(1-x*x)**2)
        # Direct polynomial jets avoid cancellation near the regular center.
        A=1-2*c*(r*r/3-3*r**4/(5*b*b)+3*r**6/(7*b**4)-r**8/(9*b**6))
        Ap=-2*c*(2*r/3-12*r**3/(5*b*b)+18*r**5/(7*b**4)-8*r**7/(9*b**6))
        App=-2*c*(2/3-36*r*r/(5*b*b)+90*r**4/(7*b**4)-56*r**6/(9*b**6))
    if r<b:
        x=r/b;rho=c*(1-x*x)**3/(4*np.pi)
        pt=-rho+3*c*x*x*(1-x*x)**2/(4*np.pi)
        angular=2*c*(1/3-3*x*x/5+3*x**4/7-x**6/9)
    else:
        rho=pt=0.;angular=2/r**3
    pr=-rho
    Q=App**2+4*(Ap/r)**2+4*angular**2
    return dict(A=A,Ap=Ap,App=App,mass=m,rho=rho,pr=pr,pt=pt,kretschmann=Q,
                **margins(rho,pr,pt))

def exact_fingerprint(b):
    """Analytic result, not a numerical inference: all eight equal 1."""
    if not 0<b<1.5:raise ValueError("outside proof domain")
    from .response import NAMES
    return dict(zip(NAMES,np.ones(len(NAMES))))

def volume_integrand_squared(r,b):
    return max(0.,-core(r,b)["A"]*r**4)

def exterior_bump(r,epsilon=.1):
    """A=Schwarzschild, F=A exp(-2p), p smooth compact support (9,10).
    Exact fingerprint equality; nonzero bump necessarily violates radial NEC
    somewhere, since p' must change sign.
    """
    if r<=2:raise ValueError("exterior only")
    x=2*(r-9.5)
    if abs(x)<1:
        b=np.exp(1-1/(1-x*x));p=epsilon*b
        dp=-4*x*p/(1-x*x)**2
    else:p=dp=0.
    A=1-2/r;Ap=2/r**2;App=-4/r**3
    F=A*np.exp(-2*p);Fp=np.exp(-2*p)*(Ap-2*A*dp)
    return dict(r=r,F=F,mass=r*(1-F)/2,**areal_stress(A,Ap,App,F,Fp,r))
