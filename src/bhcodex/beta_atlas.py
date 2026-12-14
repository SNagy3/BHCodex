import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .observable_inference import *
def run(out):
    from bhruler3.geometry import CAPS
    from bhruler3.optics import ray,critical_impact
    from vig.physical_inverse import local_audit,curve,W,RS
    from .unified import comparison
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    models=[m for m in CAPS if CAPS[m]>0]
    C=.01**2*.35**abs(np.arange(4)[:,None]-np.arange(4))
    rng=np.random.default_rng(901);L=np.linalg.cholesky(C)
    rows=[];opts=[];posterior_rows=[];cross=[];profiles=[]
    for m in models:
        q=(.6*CAPS[m])**2;theta=[math.log(10),q];y=log_signature(m,theta)
        f=fit(m,y,C);info=profile_information(m,theta,C)
        rows.append(dict(model=m,kind="noiseless",trial=0,**f,**info,mass_error=abs(f["mass"]-10),q_error=abs(f["q"]-q)))
        profiles.extend(dict(model=m,**row) for row in profile_curve(m,y,C))
        for k in range(12):
            z=y+L@rng.normal(size=4);a=fit(m,z,C)
            rows.append(dict(model=m,kind="synthetic",trial=k,**a,mass_error=abs(a["mass"]-10),q_error=abs(a["q"]-q)))
        opts.extend(dict(model=m,**a) for a in selection(m,theta,C))
        th,wt,ev=posterior(m,y,C,41)
        posterior_rows.extend(dict(model=m,logm=t[0],q=t[1],weight=w) for t,w in zip(th,wt))
        h=comparison(m,math.sqrt(q))
        for ratio in [.98,1.02]:
            b=critical_impact(m,math.sqrt(q));r=ray(m,math.sqrt(q),b*ratio)
            cross.append(dict(model=m,q=q,ratio=ratio,ray_status=r["status"],expected="captured" if ratio<1 else "escaped",max_old_discrepancy=max(v for k,v in h.items() if k.startswith("delta_"))))
    a=pd.DataFrame(rows);a.to_csv(out/"continuous_fit.csv",index=False)
    pd.DataFrame(profiles).to_csv(out/"profile_likelihood.csv",index=False)
    noiseless=a[a.kind=="noiseless"]
    resolved=noiseless[noiseless.numerical_recovery_gate==True]
    weak=noiseless[noiseless.numerical_recovery_gate==False]
    print("Noiseless fit and sensitivity diagnostics:",noiseless[["model","q_error","chi2","profile_sensitivity","range_snr","numerical_recovery_gate"]].to_json(orient="records"))
    s=pd.DataFrame(opts);s.to_csv(out/"observable_selection.csv",index=False)
    pd.DataFrame(posterior_rows).to_csv(out/"posterior.csv",index=False)
    b=pd.DataFrame(cross);b.to_csv(out/"cross_repo_optics.csv",index=False)
    # Calibrated grid-rejection experiment: synthetic, not observational.
    # Model-specific midpoint grids share identical nuisance conventions.
    P=[];labels=[]
    for m in models:
        for q in np.linspace(0,.95*CAPS[m]**2,31):
            for lm in np.linspace(math.log(6),math.log(14),21):
                P.append(log_signature(m,[lm,q]));labels.append(m)
    P=np.array(P);labels=np.array(labels);white=np.linalg.solve(L,P.T).T
    def score(y,keep):
        z=np.linalg.solve(L,y);return np.min(np.sum((white[keep]-z)**2,axis=1))
    # use independent draws for calibration and evaluation
    reject=[]
    for held in models:
        keep=labels!=held;ids=np.flatnonzero(keep)
        cal=[score(P[i]+L@rng.normal(size=4),keep) for i in rng.choice(ids,120)]
        threshold=float(np.quantile(cal,.95))
        for kind,idx in [("retained",ids),("omitted",np.flatnonzero(~keep))]:
            for j,i in enumerate(rng.choice(idx,120)):
                reject.append(dict(held=held,kind=kind,trial=j,rejected=score(P[i]+L@rng.normal(size=4),keep)>threshold))
    pd.DataFrame(reject).to_csv(out/"family_holdout.csv",index=False)
    e=pd.DataFrame([local_audit(-1e-6),local_audit(1e-6)])
    e.to_csv(out/"local_nec.csv",index=False)
    err=max(float(np.max(abs(curve(f*W(RS),1e-6)-curve(f*W(RS),0))/(1+abs(curve(f*W(RS),0))))) for f in [.2,.6,.9])
    fig,ax=plt.subplots(figsize=(8,5))
    for m,g in s.groupby("model"):ax.scatter(g.observables,g.information_nats,label=m)
    ax.tick_params(axis="x",rotation=60);ax.set_ylabel("Linearized expected information (nats)");ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/"selection.png",dpi=180);plt.close(fig)
    report=dict(fits=len(a),max_noiseless_q_error=float(noiseless.q_error.max()),max_resolved_q_error=float(resolved.q_error.max()),max_weak_signature_chi2=float(weak.chi2.max()) if len(weak) else 0.,weak_numerical_models=weak.model.tolist(),resolved_models=resolved.model.tolist(),max_noiseless_mass_error=float(a[a.kind=="noiseless"].mass_error.max()),posterior_rows=len(posterior_rows),selection_rows=len(s),holdout_rows=len(reject),optical_cases=len(b),ray_failures=int((b.ray_status!=b.expected).sum()),max_cross_error=float(b.max_old_discrepancy.max()),local_equivalence_error=err,scope="synthetic exterior signatures; no actual measurements or global admissibility")
    (out/"report.json").write_text(json.dumps(report,indent=2));(out/"SHA256SUMS").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file())+"\n")
    print(json.dumps(report))
    if report["ray_failures"] or report["max_cross_error"]>1e-6 or err>1e-7 or report["max_resolved_q_error"]>1e-6 or report["max_weak_signature_chi2"]>1e-6 or len(resolved)==0:raise SystemExit("gate")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
