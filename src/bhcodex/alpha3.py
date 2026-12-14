"""Generate experimental alpha.3 research artifacts with explicit provenance."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .geometry import MODELS,r
from .response import NAMES,response_matrix,kernel_report
from .multidimensional import adaptive_model
from .observatory import experiment
from .euler_lagrange import solve_stationary
from .variational import optimize_trial
from .rotating import extremal_u

def run(output,tol=1e-4,draws=200):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    # Physical perturbation basis in areal gauge (no coordinate-only modes).
    basis=[(r**(-n),0,0) for n in range(2,10)]+[(0,r**(-n),0) for n in range(2,6)]
    J=response_matrix(basis)
    cols=[f"H_r^-{n}" for n in range(2,10)]+[f"P_r^-{n}" for n in range(2,6)]
    pd.DataFrame(np.array(J,float),index=NAMES,columns=cols).to_csv(out/"response_matrix.csv")
    null=J.nullspace()
    (out/"exact_kernel.json").write_text(json.dumps(dict(basis=cols,rank=J.rank(),
        nullity=len(null),vectors=[[str(sp.simplify(x)) for x in v] for v in null]),indent=2))
    tables=[];issues=[]
    for name in MODELS:
        df,errors,unresolved=adaptive_model(name,tol=tol)
        tables.append(df);issues.extend(errors)
        issues.extend(dict(model=name,left=a,right=b,error=reason) for a,b,reason in unresolved)
    atlas=pd.concat(tables,ignore_index=True);atlas.to_csv(out/"atlas_8d.csv",index=False)
    pd.DataFrame(issues,columns=["model","fraction","left","right","error"]).to_csv(out/"unresolved_intervals.csv",index=False)
    # Use uniform per-model sample positions (not adaptive knot density) for toy experiment.
    from .multidimensional import vector
    uniform=pd.DataFrame([dict(model=name,u=p,**dict(zip(NAMES,vector(name,p))))
        for name,m in MODELS.items() for p in ([0.] if name=="schwarzschild" else np.linspace(0,.9*m.u_ext,51))])
    results=pd.concat([experiment(uniform,indices,draws=draws) for indices in [(0,1),(0,2,3,4,6,7),(0,1,2,3,4,5,6,7)]],ignore_index=True)
    results.to_csv(out/"synthetic_observatory.csv",index=False)
    results.groupby("observables")[["correct","covered","true_model_probability"]].mean().to_csv(out/"synthetic_summary.csv")
    rotations=[]
    for a in [0.,.3,.5,.7,.9,.95,.99]:
        for frac in [0.,.5]:
            u=frac*extremal_u(a)
            try:
                coarse=solve_stationary(a,u,edge=1e-4);fine=solve_stationary(a,u,edge=1e-5)
                trial=optimize_trial(a,u,modes=3)
                rotations.append(dict(**fine,fraction=frac,edge_change=abs(fine["rate"]-coarse["rate"]),
                    trial_rate=trial["C_norm"]*3*np.sqrt(3)*np.pi))
            except Exception as e:rotations.append(dict(a=a,u=u,fraction=frac,status="failed",error=str(e)))
    pd.DataFrame(rotations).to_csv(out/"stationary_bvp.csv",index=False)
    # SVD on declared basis; singular values depend on basis and units.
    fig,ax=plt.subplots()
    for label,idx in [("K,C",[0,1]),("exterior",[0,2,3,4,6,7]),("all",list(range(8)))]:
        s=kernel_report(basis,idx)["singular_values"]
        ax.semilogy(range(1,len(s)+1),s,"o-",label=label)
    ax.set(xlabel="Singular-value index",ylabel="Singular value",title="Response spectrum (declared basis)");ax.legend();fig.tight_layout();fig.savefig(out/"response_spectrum.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots()
    for name,g in atlas.groupby("model"):
        ax.plot(g.K_norm,g.kappa_norm,label=name)
    ax.set(xlabel="Normalized ISCO frequency",ylabel="Normalized surface gravity");ax.legend();fig.tight_layout();fig.savefig(out/"discriminator.png",dpi=180);plt.close(fig)
    report=dict(commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
        atlas_rows=len(atlas),unresolved_intervals=len(issues),basis_rank=int(J.rank()),basis_nullity=len(null),
        rotating_failures=sum(x["status"]=="failed" for x in rotations),synthetic_draws=len(results),
        tolerance=tol,claim_status="experimental; not independently reviewed")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["unresolved_intervals"] or report["rotating_failures"]:raise SystemExit("unresolved scientific gates")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--tol",type=float,default=1e-4);p.add_argument("--draws",type=int,default=200);a=p.parse_args();run(a.output,a.tol,a.draws)
