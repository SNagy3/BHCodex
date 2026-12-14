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
from .paired_inference import experiments
from .physical_gap import audit as physical_audit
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
    from bhruler3.evidence import scenarios
    sourced=scenarios(Path(bhr_root)/"data/sourced_mass_estimates_v1.csv")
    sourced["bhr_commit"]=BHR_COMMIT; sourced.to_csv(out/"sourced_mass_estimates.csv",index=False)
    phys=pd.DataFrame(physical_audit());phys.to_csv(out/"reciprocal_gap_stress.csv",index=False)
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
    evals,calibration,family=experiments(F,H,known,held)
    fam=pd.DataFrame(family);fam.to_csv(out/"family_holdout.csv",index=False)
    fam.groupby(["noise","mode","kind"]).rejected.agg(["mean","size"]).reset_index().to_csv(out/"family_holdout_summary.csv",index=False)
    ev=pd.DataFrame(evals);ev.to_csv(out/"joint_trials.csv",index=False)
    pd.DataFrame(calibration).to_csv(out/"calibration.csv",index=False)
    summary=ev.groupby(["noise","mode","kind"])[["rejected","best_size","true_in_set","accepted_true","unique_correct"]].mean(numeric_only=False).reset_index()
    summary.to_csv(out/"joint_summary.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    cols=[c for c in df if c.startswith("delta_")]
    ax.barh(cols,[max(float(df[c].max()),1e-18) for c in cols]);ax.set_xscale("log");ax.set_xlabel("Maximum absolute discrepancy (declared dimensionless units)")
    fig.tight_layout();fig.savefig(out/"consistency.png",dpi=180);plt.close(fig)
    report=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),bhr_commit=BHR_COMMIT,vig_commit=VIG_COMMIT,
        static_rows=len(df),static_maxima={c:float(df[c].max()) for c in cols},units_cases=len(units),max_unit_error=float(units.error.max()),
        rotating_cases=len(rot),max_rotating_trial_error=float(rot.delta_trial.max()),max_rotating_stationary_error=float(rot.delta_stationary.max()),max_kerr_K_error=float(rot.delta_K.max()),
        catalog_rows=len(cat),sourced_mass_rows=len(sourced),family_holdout_rows=len(fam),physical_gap_cases=len(phys),max_tensor_error=float(phys.tensor_difference.max()),min_reciprocal_tangent=float(phys.tangential_NEC_8pi.min()),placeholder_spins=int(cat.spin_a.isna().sum()),gap_mass_difference=float(abs(mass-1).max()),gap_min_NEC=float(nec.min()),synthetic_rows=len(ev),
        scope="pinned implementation checks, synthetic correlated Gaussian errors; no observed interior or novelty claim")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["max_tensor_error"]>1e-9 or max(report["static_maxima"].values())>1e-6 or report["max_unit_error"]>1e-12 or report["max_rotating_trial_error"]>1e-6 or report["max_rotating_stationary_error"]>1e-6 or report["max_kerr_K_error"]>1e-6:raise SystemExit("cross-repo gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--bhr-root",required=True);a=p.parse_args();run(a.output,a.bhr_root)
