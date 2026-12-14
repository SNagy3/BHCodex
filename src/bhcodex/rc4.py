"""Cross-project inverse experiments and mathematical evidence."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .inverse_geometry import curve,linear_kernel,modes,constrained_radius,VIG_INVERSE_COMMIT
from .asymptotic import extended
from .response import NAMES

def run(out):
    from vig.geometry import critical
    from vig.inverse import matrix,density
    from vig.equivalence import compare,audit
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cases=[("schwarzschild",0.),("compact_core",.8),("hayward",.3),("hayward",.5),("bardeen",.3),("bardeen",.5),("reissner_nordstrom",.4),("dymnikova",.9),("simpson_visser",1.)]
    z=np.linspace(0,.9*min(critical(m,u)["W"] for m,u in cases),65)[1:]
    rows=[];F=[];Y=[]
    for m,u in cases:
        e=extended(m,u);d=curve(m,u,z)
        F.append([e[k] for k in NAMES])
        Y.append(d["y"])
        rows.extend(dict(model=m,u=u,z=w,y=y,v=v) for w,y,v in zip(z,d["y"],d["v"]))
    pd.DataFrame(rows).to_csv(out/"function_fingerprints.csv",index=False)
    F=np.asarray(F,float);Y=np.asarray(Y,float)
    # Common physical C grid, not a different normalized grid for each model.
    Y=Y/np.sqrt(np.mean(Y*Y))
    # All noise levels hypothetical; ties treated as equivalence sets, not arbitrary winner.
    rng=np.random.default_rng(901);results=[]
    for noise in [.001,.01,.05]:
        for i,(m,u) in enumerate(cases):
            for draw in range(30):
                f=F[i]+noise*rng.normal(size=F.shape[1]);y=Y[i]+noise*rng.normal(size=Y.shape[1])
                de=np.sum((F-f)**2,axis=1);dv=np.sum((Y-y)**2,axis=1)
                for name,cost in [("pair",np.sum((F[:,:2]-f[:2])**2,axis=1)),("eight",de),("curve",dv),("joint",de+dv)]:
                    inds=np.flatnonzero(np.isclose(cost,cost.min(),atol=1e-12,rtol=1e-10))
                    results.append(dict(model=m,u=u,noise=noise,draw=draw,method=name,
                        true_in_best_set=bool(i in inds),unique_correct=bool(len(inds)==1 and inds[0]==i),best_set_size=len(inds)))
    df=pd.DataFrame(results);df.to_csv(out/"synthetic_library.csv",index=False)
    summary=df.groupby(["noise","method"])[["true_in_best_set","unique_correct","best_set_size"]].mean().reset_index()
    summary.to_csv(out/"library_summary.csv",index=False)
    spec=[]
    for n in [32,64,128,256]:
        U,s,Vh=modes(n)
        for k,v in enumerate(s):spec.append(dict(n=n,index=k+1,singular_value=v,relative_singular_value=v/s[0]))
    sp=pd.DataFrame(spec);sp.to_csv(out/"singular_spectrum.csv",index=False)
    # Same curve, varying assumed outer radius: known exterior horizon fixes integration constant.
    z1=np.linspace(0,.95*critical("schwarzschild",0.)["W"],129)[1:]
    d=curve("schwarzschild",0.,z1);true=np.array([density("schwarzschild",0.,w)[1] for w in z1])
    rad=[]
    for h in [1.98,2.,2.02]:
        r,A=constrained_radius(z1,d["y"],h)
        rad.extend(dict(assumed_horizon=h,z=w,r=rr,A=aa,r_true=t) for w,rr,aa,t in zip(z1,r,A,true))
    rad=pd.DataFrame(rad);rad.to_csv(out/"horizon_constraint.csv",index=False)
    eq=pd.DataFrame([dict(**compare(e,d),**{k:v for k,v in audit(e).items() if k!="e"}) for e in [-.01,.01] for d in [.01,1e-5,1e-8]])
    eq.to_csv(out/"accessible_equivalence.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for name,g in summary.groupby("method"):
        ax.plot(g.noise,g.true_in_best_set,marker="o",label=name)
    ax.set(xscale="log",xlabel="Hypothetical normalized noise",ylabel="True member in best-fit set",ylim=(0,1.02),title="Synthetic library recovery");ax.legend();fig.tight_layout();fig.savefig(out/"library.png",dpi=180);plt.close(fig)
    report=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),vig_commit=VIG_INVERSE_COMMIT,
        curve_rows=len(rows),library_cases=len(cases),synthetic_evaluations=len(df),symbolic_kernel=str(linear_kernel()),
        max_equivalence_error=float(eq[["delta_v","delta_V"]].max().max()),min_equivalence_nec=float(eq.min_radial_nec.min()),
        known_horizon_radius_error=float(abs(rad[rad.assumed_horizon==2.].r-rad[rad.assumed_horizon==2.].r_true).max()),
        core_curve_difference=float(abs(Y[0]-Y[1]).max()),
        finite_matrix_conditions={str(n):float(g.singular_value.max()/g.singular_value.min()) for n,g in sp.groupby("n")},
        scope="fixed-C synthetic candidate library, no observational model or unique general metric")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["symbolic_kernel"]!="0" or report["max_equivalence_error"]>1e-5 or report["core_curve_difference"]>1e-9 or report["known_horizon_radius_error"]>.003:raise SystemExit("RC4 gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
