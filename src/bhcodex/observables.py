"""Additional geometric observables for B=1/A metrics, G=c=M=1."""
from functools import lru_cache
import numpy as np
import sympy as sp
from scipy.optimize import brentq
from .geometry import r,u,MODELS,horizons

@lru_cache(None)
def derivative_functions(model):
    m=MODELS[model]; A,R=m.A,m.R
    return sp.lambdify((r,u),(A,sp.diff(A,r),sp.diff(A,r,2),
        R,sp.diff(R,r),sp.diff(R,r,2)), "numpy")

def derivatives(model,x,p):
    return derivative_functions("schwarzschild" if p==0 else model)(x,p)

def curvature(model,x,p):
    """Kretschmann scalar R_abcd R^abcd for the specified spherical metric."""
    A,Ap,App,R,Rp,Rpp=derivatives(model,x,p)
    return App**2+8*((Ap*Rp/(2*R))**2+((A*Rpp+Ap*Rp/2)/R)**2)+4*((1-A*Rp**2)/R**2)**2

def surface_gravity(model,p):
    rh=horizons(MODELS[model],p)[-1]
    return abs(derivatives(model,rh,p)[1])/2

def radial_epicyclic(model,p,areal_radius=8.):
    """Coordinate-time radial frequency for a stable circular orbit at fixed R.
    The radius is a geometric convention, not an observed orbit.
    """
    m=MODELS[model]; rh=horizons(m,p)[-1]
    if areal_radius<=m.values(rh,p)[1]: raise ValueError("orbit not exterior")
    x=brentq(lambda x:m.values(x,p)[1]-areal_radius,rh,2*areal_radius)
    A,Ap,App,R,Rp,Rpp=derivatives(model,x,p)
    H=R**2; Hp=2*R*Rp; Hpp=2*(Rp**2+R*Rpp)
    D=A*Hp-H*Ap
    if min(A,Hp,D,Ap)<=0: raise ValueError("no physical circular orbit")
    L2=H**2*Ap/D; E2=A*(1+L2/H)
    Vpp=App*(1+L2/H)-2*Ap*L2*Hp/H**2+A*L2*(2*Hp**2/H**3-Hpp/H**2)
    k2=A*A*Vpp/(2*E2)
    if k2<=0: raise ValueError("unstable circular orbit")
    return np.sqrt(k2)

def sv_exact(p):
    """Analytic Schwarzschild-degenerate subset; restricted volume prescription."""
    if not 0<=p<2: raise ValueError("subextremal black-bounce only")
    C=1. if p<=1.5 else 4*p*p/(3*np.sqrt(3))*np.sqrt(2/p-1)
    return dict(K_norm=1.,C_norm=C,shadow_norm=1.,horizon_area_norm=1.,
                efficiency=1-np.sqrt(8/9),surface_gravity_norm=np.sqrt(1-p*p/4),
                radial_epicyclic_norm_R8=np.sqrt(1-p*p/64))
