"""Reproducible validation report and independent static solver."""
import argparse,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from .geometry import MODELS,fingerprint,exterior,interior,horizons,K0,C0
from .atlas import build
from .observables import sv_exact,curvature,surface_gravity,radial_epicyclic
from .precision import dymnikova_shift

def alternate(model,p):
    """Direct bounded optimization, independent of marginal-root solver.
    Assumes single exterior minimum on positive angular-momentum branch.
    """
    m=MODELS[model]; rh=horizons(m,p)[-1]
    grid=np.geomspace(rh*(1+1e-6),30,2000)
    A,R,Ap,Hp,N,S,D=m.values(grid,p)
    good=(A>0)&(D>0)&(N>0)&(Hp>0)
    if not good.any(): raise ValueError("no physical orbit bracket")
    def L2(x):
        A,R,Ap,Hp,N,S,D=m.values(x,p)
        return N/D if min(A,D,N,Hp)>0 else np.inf
    fit=minimize_scalar(L2,bounds=(grid[good][0],30),method="bounded",options={"xatol":1e-11})
    x=fit.x; A,R,Ap,Hp,*_=m.values(x,p)
    k=np.sqrt(Ap/Hp)/(2*np.pi*K0)
    def w(x):
        if x==0 and model!="simpson_visser": return 0.
        if x==0 and p==0:return 0.
        A,R,*_=m.values(x,p)
        return R**4*max(0.,-A)
    bounds=[0.,*horizons(m,p)]; maxima=[]
    for l,h in zip(bounds[:-1],bounds[1:]):
        if m.lapse((l+h)/2,p)<0:
            res=minimize_scalar(lambda x:-w(x),bounds=(l,h),method="bounded")
            maxima.extend([-res.fun,w(l),w(h)])
    return k,4*np.pi*np.sqrt(max(maxima))/C0

def validate(n=25):
    rows=[]
    for name,m in MODELS.items():
        for frac in ([0.] if name=="schwarzschild" else np.linspace(0,.99,n)):
            p=float(frac*m.u_ext)
            try:
                f=fingerprint(name,p); k,c=alternate(name,p)
                rows.append(dict(model=name,u=p,fraction=frac,K_norm=f["K_norm"],C_norm=f["C_norm"],
                    delta_K=abs(k-f["K_norm"]),delta_C=abs(c-f["C_norm"]),status="ok"))
            except Exception as e: rows.append(dict(model=name,u=p,fraction=frac,status="failed",error=str(e)))
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--n",type=int,default=25);parser.add_argument("--output",required=True)
    args=parser.parse_args(); from pathlib import Path
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    checks=validate(args.n); checks.to_csv(out/"cross_solver.csv",index=False)
    pd.DataFrame([dymnikova_shift(p) for p in ["0.5","0.7","0.9","1.1"]]).to_csv(out/"dymnikova_precision.csv",index=False)
    report={"rows":len(checks),"failed":int((checks.status!="ok").sum()),
            "max_delta_K":float(checks.delta_K.max()),"max_delta_C":float(checks.delta_C.max())}
    (out/"validation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    if report["failed"] or not np.isfinite(report["max_delta_K"]) or not np.isfinite(report["max_delta_C"]) or report["max_delta_K"]>1e-5 or report["max_delta_C"]>1e-5:
        raise SystemExit("cross-solver validation failed")
if __name__=="__main__":main()
