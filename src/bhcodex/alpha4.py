"""Scientific consolidation driver; preserves artifacts even on failed gates."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .geometry import MODELS,r
from .response import NAMES,response_matrix
from .nonuniqueness import core,volume_integrand_squared,exterior_bump
from .admissibility import stress
from .replication import convergence
from .information import subsets
from .multidimensional import vector
from .ood import held_out
from .rotating_surface import build_surface
from .upstream import compare

def run(out,spins=21,nu=21):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cores=pd.DataFrame([dict(b=b,r=x,**core(x,b),W=volume_integrand_squared(x,b))
        for b in [.5,1.,1.4] for x in np.linspace(0,3,601)])
    cores.to_csv(out/"regular_core.csv",index=False)
    bump=pd.DataFrame([exterior_bump(x) for x in np.linspace(8,11,301)])
    bump.to_csv(out/"exterior_bump.csv",index=False)
    st=[]
    for name,m in MODELS.items():
        for fraction in ([0.] if name=="schwarzschild" else [.25,.5,.9]):
            p=fraction*m.u_ext
            for x in np.geomspace(.001,20,301):
                st.append(dict(model=name,u=p,r=x,**stress(name,x,p)))
    pd.DataFrame(st).to_csv(out/"effective_stress.csv",index=False)
    replication=pd.DataFrame([convergence(name,str(float(p))) for name,m in MODELS.items()
        for p in ([0.] if name=="schwarzschild" else np.array([.1,.5,.9,.99])*m.u_ext)])
    replication.to_csv(out/"high_precision_replication.csv",index=False)
    J=np.array(response_matrix([(r**(-n),0,0) for n in range(2,10)]+[(0,r**(-n),0) for n in range(2,6)]),float)
    # Normalize column norms for the declared synthetic parameter prior.
    J=J/np.maximum(np.linalg.norm(J,axis=0),1e-30)
    info=pd.concat([subsets(J,np.eye(8)*.01**2,NAMES,n,np.eye(12)).assign(budget=n) for n in range(1,9)])
    info.to_csv(out/"observable_subsets.csv",index=False)
    atlas=pd.DataFrame([dict(model=name,u=p,**dict(zip(NAMES,vector(name,p))))
        for name,m in MODELS.items() for p in ([0.] if name=="schwarzschild" else np.linspace(0,.9*m.u_ext,61))])
    ood=pd.concat([held_out(atlas,idx,held,draws=200) for held in MODELS
        for idx in [(0,1),(0,2,3,4,6,7),tuple(range(8))]],ignore_index=True)
    ood.to_csv(out/"held_out.csv",index=False)
    ood.groupby(["held_out","kind","observables"])[["rejected","max_model_probability"]].mean().to_csv(out/"held_out_summary.csv")
    rotation=build_surface(spins,nu);rotation.to_csv(out/"rotating_surface.csv",index=False)
    upstream=compare("benchmarks/upstream");upstream.to_csv(out/"upstream_comparison.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for b,g in cores.groupby("b"):
        ax.plot(g.r,g.W,label=f"core b={b:g}M")
    ax.axvline(1.5,color="gray",linestyle=":");ax.set(xlabel="Areal radius / M",ylabel="Restricted volume objective",title="Different cores, identical volume maximum");ax.legend();fig.tight_layout();fig.savefig(out/"core_degeneracy.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for b,g in cores.groupby("b"):
        ax.plot(g.r,g.kretschmann,label=f"b={b:g}M")
    ax.set_yscale("log");ax.set(xlabel="Areal radius / M",ylabel="Kretschmann scalar × M⁴",title="Different curvature profiles");ax.legend();fig.tight_layout();fig.savefig(out/"core_curvature.png",dpi=220);plt.close(fig)
    good=rotation[rotation.status=="ok"]
    fig,ax=plt.subplots(figsize=(8,5))
    sc=ax.scatter(good.K_norm,good.C_norm,c=good.a,s=12,cmap="viridis");fig.colorbar(sc,ax=ax,label="Spin")
    ax.set(xlabel="K normalized to Schwarzschild",ylabel="Stationary C normalized to Schwarzschild",title="Restricted rotating fingerprints");fig.tight_layout();fig.savefig(out/"rotating_fingerprints.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));best=info.groupby("budget").information_gain_nats.max()
    ax.plot(best.index,best.values,"o-");ax.set(xlabel="Number of observables",ylabel="Synthetic information gain (nats)",title="Prior-dependent observable selection");fig.tight_layout();fig.savefig(out/"information_gain.png",dpi=220);plt.close(fig)
    rep_error=float(replication[["delta_K","delta_C"]].max().max())
    report=dict(commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
        core_rows=len(cores),core_min_NEC=float(cores.NEC.min()),core_min_WEC=float(cores.WEC.min()),
        replication_rows=len(replication),max_replication_error=rep_error,rotating_rows=len(rotation),
        rotating_failures=int((rotation.status!="ok").sum()),
        positive_hessian_rows=int((good.max_hessian_eigenvalue>1e-4).sum()),
        upstream_rows=len(upstream),upstream_failed=int((upstream.status=="failed").sum()),
        upstream_excluded=int((upstream.status=="outside_domain").sum()),
        max_upstream_K=float(upstream.delta_K.max()),max_upstream_C=float(upstream.delta_C.max()),
        held_out_draws=len(ood),claim_status="experimental; independent scientific review pending")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["rotating_failures"] or report["positive_hessian_rows"] or report["upstream_failed"] or rep_error>1e-6 or report["max_upstream_C"]>1e-6:
        raise SystemExit("scientific gates remain unresolved")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--spins",type=int,default=21);p.add_argument("--nu",type=int,default=21);a=p.parse_args();run(a.output,a.spins,a.nu)
