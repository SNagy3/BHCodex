"""Run independent review preparation and adversarial numerical checks."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .horizon_audit import horizons_core,triple_core,triple_horizon
from .nonuniqueness import core
from .proof_audit import certificate
from .spectral import convergence
from .rotating import extremal_u
from .geometry import MODELS
from .tensor_audit import reciprocal,pullback_schwarzschild
from .observables import derivatives,curvature
from .admissibility import stress
from .artifact_audit import inspect
from .standard import record

HISTORY=[
("alpha2","400092e7ff4ddb1aebc3a96d03d2a3a2db6179a7"),
("alpha3","eb54af95ea9d9ce0056c34e4cf7650576b462ff2"),
("alpha4","eb54af95ea9d9ce0056c34e4cf7650576b462ff2")]

def run(out,history=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/"proof_certificate.json").write_text(json.dumps(certificate(),indent=2))
    hs=[];profiles=[]
    for b in np.linspace(.3,1.49,25):
        b=float(b);h=horizons_core(b);x=h["r_inner"]
        for kind in ["original","triple"]:
            fn=(lambda r:core(r,b)) if kind=="original" else (lambda r:triple_core(r,b,x))
            hr=h if kind=="original" else triple_horizon(b)
            grid=np.unique(np.r_[np.linspace(0,3,601),np.linspace(.6*x,1.4*x,601),x,1.5])
            rows=[dict(b=b,kind=kind,r=r,**fn(r)) for r in grid]
            profiles.extend(rows);g=pd.DataFrame(rows)
            hs.append(dict(**hr,kind=kind,min_NEC=float(g.NEC.min()),min_WEC=float(g.WEC.min()),
                min_DEC=float(g.DEC.min()),max_W=float((-g.r**4*g.A).max())))
    hs=pd.DataFrame(hs);hs.to_csv(out/"horizons.csv",index=False)
    prof=pd.DataFrame(profiles);prof.to_csv(out/"core_profiles.csv",index=False)
    tensor=[]
    for name,m in MODELS.items():
        for frac in ([0.] if name=="schwarzschild" else [.2,.5,.9,.99]):
            p=frac*m.u_ext
            for x in [.3,.8,1.2,1.7,2.2,4.,8.,20.]:
                A,*_=derivatives(name,x,p)
                if abs(A)<1e-4:continue
                t=reciprocal(*derivatives(name,x,p));s=stress(name,x,p);Q=curvature(name,x,p)
                tensor.append(dict(model=name,u=p,r=x,stress_error=max(abs(t[k]-s[k])/(1+abs(s[k])) for k in ("rho","pr","pt")),
                    curvature_error=abs(t["kretschmann"]-Q)/(1+abs(Q))))
    tensor=pd.DataFrame(tensor);tensor.to_csv(out/"tensor_audit.csv",index=False)
    gauge=[]
    for x in [.3,1.,1.7,2.2,3.,8.,20.]:
        for e in [-.2,.1,.5]:
            t=pullback_schwarzschild(x,e)
            gauge.append(dict(x=x,epsilon=e,R=t["R"],ricci_error=abs(t["ricci_scalar"]),
                curvature_error=abs(t["kretschmann"]-48/t["R"]**6)/(1+48/t["R"]**6)))
    gauge=pd.DataFrame(gauge);gauge.to_csv(out/"gauge_audit.csv",index=False)
    rows=[]
    for a in [0.,.3,.5,.7,.9,.95,.99]:
        for frac in [0.,.25,.5,.75,.9]:
            u=frac*extremal_u(a)
            try:rows.append(dict(**convergence(a,u),fraction=frac,status="ok"))
            except Exception as e:rows.append(dict(a=a,u=u,fraction=frac,status="failed",error=str(e)))
    spec=pd.DataFrame(rows);spec.to_csv(out/"spectral_convergence.csv",index=False)
    good=spec[spec.status=="ok"]
    fig,ax=plt.subplots(figsize=(8,5))
    for kind,g in hs.groupby("kind"):
        ax.plot(g.b,g.kappa_inner,label=kind)
    ax.set(xlabel="Core matching radius b/M",ylabel="Inner surface gravity × M",title="Simple and triple inner horizons");ax.legend();fig.tight_layout();fig.savefig(out/"inner_horizons.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for f,g in good.groupby("fraction"):ax.plot(g.a,g.lambda32,label=f"u/u_ext={f:g}")
    ax.axhline(0,color="gray",linestyle=":");ax.set(xlabel="Spin",ylabel="Largest Ritz Hessian eigenvalue",title="Stationary axisymmetric second variation");ax.legend();fig.tight_layout();fig.savefig(out/"spectral_stability.png",dpi=220);plt.close(fig)
    audits={}
    if history:
        for name,commit in HISTORY:audits[name]=inspect(Path(history)/name,commit)
        (out/"historical_artifact_audit.json").write_text(json.dumps(audits,indent=2))
    commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
    (out/"example_standard_record.json").write_text(json.dumps(record("schwarzschild",10.,0.,True,0.,1.,1.,commit),indent=2))
    report=dict(commit=commit,core_horizon_cases=len(hs),triple_min_NEC=float(hs[hs.kind=="triple"].min_NEC.min()),
        triple_min_WEC=float(hs[hs.kind=="triple"].min_WEC.min()),max_volume_error=float(np.max(np.abs(hs.max_W-27/16))),
        tensor_cases=len(tensor),max_tensor_error=float(tensor[["stress_error","curvature_error"]].max().max()),
        gauge_cases=len(gauge),max_gauge_error=float(gauge[["ricci_error","curvature_error"]].max().max()),
        spectral_cases=len(spec),spectral_failures=int((spec.status!="ok").sum()),
        positive_Ritz_cases=int((good.positive_count>0).sum()),max_Ritz_eigenvalue=float(good.lambda32.max()),
        max_spectral_change=float(good.change.max()),historical_artifacts_verified=len(audits),
        claim_status="review candidate; no independent review or dynamical stability claim")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["spectral_failures"] or report["positive_Ritz_cases"] or report["max_volume_error"]>1e-10 or report["max_tensor_error"]>1e-7 or report["max_gauge_error"]>1e-7:
        raise SystemExit("adversarial numerical gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--history");a=p.parse_args();run(a.output,a.history)
