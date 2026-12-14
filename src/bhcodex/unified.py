"""Pinned, separately implemented exterior/interior consistency checks."""
import math
import numpy as np
import sympy as sp
from functools import lru_cache
from .geometry import MODELS,fingerprint,K0,C0
from .observables import radial_epicyclic,curvature,surface_gravity
from .integration import physical_scales,bhruler_export,vig_export
from .kerr import solve as kerr_solve
from .rotating import candidate_volume,extremal_u
from .euler_lagrange import solve_stationary
BHR_COMMIT="7476ba13847b4835f6a93440d9d94c9fa4e79f41"
VIG_COMMIT="83722eab6aec853b4a60f9f10478dd3b2d24c9ca"
@lru_cache(None)
def bhr_extras(model):
    from bhruler3.geometry import expressions,r,u
    A,B=expressions(model);ap=sp.diff(A,r);app=sp.diff(A,r,2);bp=sp.diff(B,r)
    # Areal orthonormal Riemann components, independent metric expressions.
    q1=app/(2*A*B)-ap**2/(4*A*A*B)-ap*bp/(4*A*B*B)
    q2=ap/(2*A*B*r);q3=bp/(2*B*B*r);q4=(1-1/B)/r**2
    return sp.lambdify((r,u),ap,"numpy"),sp.lambdify((r,u),4*(q1**2+2*q2**2+2*q3**2+q4**2),"numpy")
def comparison(model,p):
    from bhruler3.geometry import landmarks,orbit,jets
    from vig.geometry import critical,jets as vig_jets
    h=fingerprint(model,p);b=landmarks(model,p);v=critical(model,p)
    native=math.sqrt(64-p*p) if model=="simpson_visser" else 8.
    A,B,*_=jets(model,8.,p);av,_,rv,rp,d=vig_jets(model,native,p)
    bv=d*d/(av*rp*rp)
    ap,curv=bhr_extras("schwarzschild" if p==0 else model)
    kap=abs(ap(b["R_horizon"],p))/2
    if model=="simpson_visser":kap*=math.sqrt(1-p*p/b["R_horizon"]**2)
    return dict(model=model,u=p,
        K_norm=b["K_norm"],C_norm=v["C_norm"],R_horizon=b["R_horizon"],R_isco=b["R_isco"],
        delta_K=abs(b["K_norm"]-h["K_norm"]),delta_C=abs(v["C_norm"]-h["C_norm"]),
        delta_R_isco=abs(b["R_isco"]-h["R_isco"]),
        delta_R_horizon=max(abs(b["R_horizon"]-h["R_horizon"]),abs(b["R_horizon"]-float(vig_jets(model,v["r_outer"],p)[2]))),
        delta_shadow=abs(b["shadow_norm"]-h["shadow_norm"]),delta_eta=abs(b["efficiency"]-h["efficiency"]),
        delta_A=abs(A-av),delta_B=abs(B-bv),delta_kappa=abs(kap-surface_gravity(model,p)),
        delta_radial=abs(math.sqrt(orbit(model,8.,p)["radial2"])-radial_epicyclic(model,p)),
        delta_curvature=abs(curv(8.,p)-curvature(model,native,p)))
def unit_comparison(m):
    from bhruler3.geometry import scales
    from vig.interop import record
    rg,tg=physical_scales(m);br,bt=scales(m)
    h=vig_export(m,1.);v=record("schwarzschild",0.,m,VIG_COMMIT)
    a=bhruler_export(m,1.)
    def rel(x,y):return abs(x/y-1)
    return dict(mass_msun=m,rg_m=rg,tg_s=tg,K=a["Invariant_fISCO_tg"],C_rate_m3_s=h["volume_rate_m3_per_s"],
        error=max(rel(rg,br),rel(tg,bt),rel(h["Ccrit_geometric_m2"],v["Ccrit_geometric_m2"]),rel(h["volume_rate_m3_per_s"],v["volume_rate_m3_per_s"])))
def rotation_comparison(a,p):
    from bhruler3.geometry import kerr_isco,kerr_orbit
    from vig.rotating import stationary
    from vig.stationary_bvp import solve
    h=solve_stationary(a,p,edge=1e-4)
    v=solve(a,p,"kerr_hayward",edge=1e-4)
    t=stationary(a,p,"kerr_hayward")
    row=dict(a=a,u=p,delta_constant=abs(t["constant_C_norm"]-h["constant_rate"]/C0),
             delta_stationary=abs(v["C_norm"]-h["rate"]/C0),delta_trial=abs(t["C_norm"]-h["rate"]/C0))
    if p==0:
        b=kerr_isco(a);k=kerr_solve(a,0.)
        row["delta_K"]=abs(kerr_orbit(b,a)["omega"]/(2*np.pi*K0)-k["K_norm"])
        row["delta_ISCO"]=abs(b-k["r_isco"])
    return row
def exterior_curve(model,p,R):
    from bhruler3.geometry import orbit
    return np.array([[x["omega2"],x["radial2"]] for x in (orbit(model,r,p) for r in R)])
def gap_profile(r,e=.02):
    """Explicit exterior gap witness: P supported in (2.2,2.8), A unchanged.
    Returns D=e^P, radial-null NEC contraction (8pi units), Misner-Sharp mass."""
    r=np.asarray(r,float);t=np.clip((r-2.2)/.6,0,1)
    P=e*256*t**4*(1-t)**4
    dP=e*1024*t**3*(1-t)**3*(1-2*t)/.6
    D=np.exp(P);A=1-2/r
    return D,2*dP/r,r*(1-A/D**2)/2
def whitened_scores(pred,y,cov):
    L=np.linalg.cholesky(cov)
    x=np.linalg.solve(L,(pred-y).T)
    return np.sum(x*x,axis=0)
