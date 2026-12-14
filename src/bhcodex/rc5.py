"""Three-repository consistency and synthetic joint inference experiments."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .unified import *
from .asymptotic import extended
from .response import NAMES
from .inverse_geometry import curve
def run(out,bhr_root):
    from bhruler3.geometry import CAPS
    from bhruler3.catalog import audit
    from vig.geometry import critical
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[comparison(m,float(p)) for m,cap in CAPS.items() for p in ([0.] if cap==0 else np.linspace(0,.99*cap,51))]
    df=pd.DataFrame(rows);df.to_csv(out/"three_repo_static.csv",index=False)
    units=pd.DataFrame([unit_comparison(m) for m in [5.1,21.2,4.3e6,6.5e9,1e11]])
    units.to_csv(out/"three_repo_units.csv",index=False)
    rot=pd.DataFrame([rotation_comparison(a,p) for a in [0.,.3,.7,.9,.99] for p in [0.,.5*extremal_u(a)]])
    rot.to_csv(out/"rotating_consistency.csv",index=False)
    # Catalog entries are historical inputs, not new observations.
    cat=audit(Path(bhr_root)/"data/50_BH_Survey_V2_verified.csv")
    cat["assumed_metric"]="Kerr scenario";cat["observed_interior"]=False
    cat["VIG_C_norm"]=None # do not assign spherical rates to unknown/rotating astrophysical objects
    cat["bhr_commit"]=BHR_COMMIT;cat["vig_commit"]=VIG_COMMIT
    cat.to_csv(out/"unified_catalog.csv",index=False)
    # Exact gap witness; all exterior frequency profiles r>=6 and all interior
    # outer paths r<=2 unchanged. D modifies radial metric on (2.2,2.8).
    r=np.linspace(2.01,5.,501);D,nec,mass=gap_profile(r)
    pd.DataFrame(dict(r=r,D=D,radial_NEC_8pi=nec,misner_sharp_mass=mass)).to_csv(out/"gap_witness.csv",index=False)
    # Common physical dimensionless grids, not per-model rescaling.
    known=[("schwarzschild",0.)]+[(m,f*cap) for m,cap in CAPS.items() if cap>0 for f in [.25,.75]]
    known.append(("compact_core",1.))
    held=[(m,.5*cap) for m,cap in CAPS.items() if cap>0]
    R=np.linspace(8,18,16);z=np.linspace(0,.8*min(critical(m,p)["W"] for m,p in known+held),17)[1:]
    ext0=exterior_curve("schwarzschild",0.,R);y0=curve("schwarzschild",0.,z)["y"]
    def features(m,p):
        s=extended(m,p);ext=exterior_curve("schwarzschild" if m=="compact_core" else m,0. if m=="compact_core" else p,R)/ext0
        v=curve(m,p,z)["y"]/y0
        return np.r_[[s[k] for k in NAMES],ext[:,0],ext[:,1],v]
    F=np.array([features(*x) for x in known]);H=np.array([features(*x) for x in held])
    features_df=pd.DataFrame(F);features_df.insert(0,"u",[p for m,p in known]);features_df.insert(0,"model",[m for m,p in known])
    features_df.to_csv(out/"joint_features.csv",index=False)
    rng=np.random.default_rng(541);evals=[];calibration=[]
    # Correlated synthetic errors within each profile (not astronomy).
    for sigma in [.01,.05]:
        blocks=[8,16,16,16];cov=np.zeros((56,56));i=0
        for n in blocks:
            j=i+n;cov[i:j,i:j]=sigma*sigma*.65**abs(np.arange(n)[:,None]-np.arange(n));i=j
        L=np.linalg.cholesky(cov)
        subsets={"eight":np.arange(8),"exterior":np.arange(8,40),"interior":np.arange(40,56),"joint":np.arange(56)}
        for mode,idx in subsets.items():
            C=cov[np.ix_(idx,idx)];P=F[:,idx]
            chol=np.linalg.cholesky(C)
            white=np.linalg.solve(chol,P.T).T
            def scores(obs):
                v=np.linalg.solve(chol,obs[idx]);return np.sum((white-v)**2,axis=1)
            calibr=[float(scores(f+L@rng.normal(size=56)).min()) for f in F for _ in range(30)]
            threshold=float(np.quantile(calibr,.95))
            calibration.append(dict(noise=sigma,mode=mode,threshold=threshold,calibration_n=len(calibr)))
            for kind,lib,keys in [("known",F,known),("held",H,held)]:
                for i,(f,key) in enumerate(zip(lib,keys)):
                    for trial in range(30):
                        q=scores(f+L@rng.normal(size=56));inds=np.flatnonzero(np.isclose(q,q.min(),rtol=1e-10,atol=1e-12))
                        evals.append(dict(noise=sigma,mode=mode,kind=kind,model=key[0],u=key[1],trial=trial,
                             rejected=bool(q.min()>threshold),true_in_set=bool(i in inds) if kind=="known" else None,best_size=len(inds)))
    ev=pd.DataFrame(evals);ev.to_csv(out/"joint_trials.csv",index=False)
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    summary=ev.groupby(["noise","mode","kind"])[["rejected","best_size"]].mean().reset_index()
    summary.to_csv(out/"joint_summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    cols=[c for c in df if c.startswith("delta_")]
    ax.barh(cols,[max(float(df[c].max()),1e-18) for c in cols]);ax.set_xscale("log");ax.set_xlabel("Maximum absolute discrepancy (declared dimensionless units)")
    fig.tight_layout();fig.savefig(out/"consistency.png",dpi=180);plt.close(fig)
    report=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),bhr_commit=BHR_COMMIT,vig_commit=VIG_COMMIT,
        static_rows=len(df),static_maxima={c:float(df[c].max()) for c in cols},units_cases=len(units),max_unit_error=float(units.error.max()),
        rotating_cases=len(rot),max_rotating_trial_error=float(rot.delta_trial.max()),max_rotating_stationary_error=float(rot.delta_stationary.max()),max_kerr_K_error=float(rot.delta_K.max()),
        catalog_rows=len(cat),placeholder_spins=int(cat.spin_a.isna().sum()),gap_mass_difference=float(abs(mass-1).max()),gap_min_NEC=float(nec.min()),synthetic_rows=len(ev),
        scope="pinned implementation checks, synthetic correlated Gaussian errors; no observed interior or novelty claim")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if max(report["static_maxima"].values())>1e-6 or report["max_unit_error"]>1e-12 or report["max_rotating_trial_error"]>1e-6 or report["max_rotating_stationary_error"]>1e-6 or report["max_kerr_K_error"]>1e-6:raise SystemExit("cross-repo gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--bhr-root",required=True);a=p.parse_args();run(a.output,a.bhr_root)
