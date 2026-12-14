"""Produce versioned research datasets, figures and provenance, not v1 replacements."""
import argparse,json,hashlib,platform,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy,sympy,mpmath
from .atlas import build
from .kerr import build_kerr
from .forecast import thresholds
from .validation import validate
from .precision import dymnikova_shift
from .observables import sv_exact
from .higher_order import second_order
from .geometry import r
from .variational import optimize_trial
from .inference import grid_posterior,identifiability

def run(out,n=2001,n_spin=101,n_u=101):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=build(n); fine=build(2*n-1)
    base.to_csv(out/"static_atlas.csv",index=False);fine.to_csv(out/"static_atlas_fine.csv",index=False)
    checks=validate(101);checks.to_csv(out/"cross_solver.csv",index=False)
    # Compare matched coarse/fine knots, and report interpolation error at new knots.
    conv=[]
    for model,g in base.groupby("model"):
        h=fine[fine.model==model].sort_values("u")
        g=g.sort_values("u")
        if (g.status!="ok").any() or (h.status!="ok").any():continue
        for key in ["K_norm","C_norm"]:
            error=np.abs(np.interp(h.u,g.u,g[key])-h[key])
            conv.append(dict(model=model,observable=key,max_interpolation_error=float(error.max())))
    pd.DataFrame(conv).to_csv(out/"convergence.csv",index=False)
    kerr=build_kerr(n_spin,n_u);kerr.to_csv(out/"kerr_atlas.csv",index=False)
    forecasts=thresholds(kerr);forecasts.to_csv(out/"precision_forecast.csv",index=False)
    old=Path("Catalog/bhcodex_v1_atlas.csv")
    if old.exists():
        v1=pd.read_csv(old);comparison=[]
        for name,g in base.groupby("model"):
            h=v1[v1.model==("simpvis" if name=="simpson_visser" else name)].sort_values("u")
            if h.empty:continue
            g=g[(g.status=="ok")&(g.u>=h.u.min())&(g.u<=h.u.max())]
            for key in ["K_norm","C_norm"]:
                err=np.abs(g[key]-np.interp(g.u,h.u,h[key]))
                comparison.append(dict(model=name,observable=key,max_difference=float(err.max()),
                    convention="same numerical parameter; not equal physical deformation"))
        pd.DataFrame(comparison).to_csv(out/"v1_comparison.csv",index=False)
    pd.DataFrame([dymnikova_shift(p) for p in ["0.5","0.7","0.9","1.1"]]).to_csv(out/"dymnikova_precision.csv",index=False)
    sv=pd.DataFrame([dict(u=p,**sv_exact(p)) for p in np.linspace(0,1.999,301)])
    sv.to_csv(out/"sv_exact.csv",index=False)
    coefficients=[]
    for name,h,j in [("hayward",4/r**4,-8/r**7),("bardeen",3/r**3,-sympy.Rational(15,4)/r**5),("reissner_nordstrom",1/r**2,0*r)]:
        alpha,beta=second_order(h,j)
        coefficients.append(dict(model=name,alpha=str(alpha),beta=str(beta),alpha_decimal=float(alpha),beta_decimal=float(beta)))
    pd.DataFrame(coefficients).to_csv(out/"higher_order.csv",index=False)
    rotating=[optimize_trial(a,p) for a,p in [(0,0),(.5,0),(.9,0),(.9,.03)]]
    (out/"rotating_trials.json").write_text(json.dumps(rotating,indent=2))
    # Synthetic SV posterior: K and C cannot resolve u in the flat interval.
    p=np.linspace(0,1.5,151);pred=np.array([[sv_exact(x)[k] for k in ["K_norm","C_norm","surface_gravity_norm"]] for x in p])
    obs=np.array([1,1,sv_exact(1.)["surface_gravity_norm"]]);prior=np.full(len(p),-np.log(len(p)))
    flat=grid_posterior(pred[:,:2],obs[:2],np.eye(2)*.01**2,prior)
    broken=grid_posterior(pred,obs,np.eye(3)*.01**2,prior)
    pd.DataFrame(dict(u=p,KC_posterior=flat,KC_surface_gravity_posterior=broken)).to_csv(out/"synthetic_inverse.csv",index=False)
    fig,ax=plt.subplots()
    for name,g in base[base.status=="ok"].groupby("model"):
        ax.plot(g.K_norm,g.C_norm,label=name)
    ax.set(xlabel="K norm",ylabel="C norm",title="Static fingerprint atlas (restricted volume)");ax.legend();fig.tight_layout();fig.savefig(out/"fingerprint.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots()
    for key in ["K_norm","C_norm","surface_gravity_norm","radial_epicyclic_norm_R8"]:
        ax.plot(sv.u,sv[key],label=key)
    ax.set(xlabel="u/M",ylabel="Normalized observable",title="Simpson–Visser degeneracy and discriminators");ax.legend();fig.tight_layout();fig.savefig(out/"sv_degeneracy.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots()
    for sigma,g in forecasts.groupby("sigma"):
        ax.plot(g.a,g.u_min,label=f"{sigma:.1%} illustrative precision")
    ax.set(xlabel="Spin",ylabel="Minimum sampled deformation",title="Independent Kerr–Hayward precision forecast");ax.legend();fig.tight_layout();fig.savefig(out/"precision.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots();ax.plot(p,flat,label="K,C");ax.plot(p,broken,label="K,C,surface gravity")
    ax.set(xlabel="u/M",ylabel="Discrete posterior mass",title="Synthetic identifiability experiment");ax.legend();fig.tight_layout();fig.savefig(out/"synthetic_inverse.png",dpi=180);plt.close(fig)
    failures=int((base.status!="ok").sum()+(fine.status!="ok").sum()+(checks.status!="ok").sum()+(kerr.domain_flag=="failed").sum())
    report=dict(static_rows=len(base),fine_rows=len(fine),kerr_rows=len(kerr),failed_rows=failures,
        max_cross_solver_K=float(checks.delta_K.max()),max_cross_solver_C=float(checks.delta_C.max()),
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sympy=sympy.__version__,
        mpmath=mpmath.__version__,commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
        claim_status="experimental; not independently reviewed")
    report["validation_gate_passed"]=failures==0 and max(report["max_cross_solver_K"],report["max_cross_solver_C"])<1e-5
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(x.read_bytes()).hexdigest()}  {x.name}" for x in sorted(out.iterdir()) if x.is_file() and x.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if not report["validation_gate_passed"]:raise SystemExit("research validation gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--n",type=int,default=2001);p.add_argument("--spins",type=int,default=101);p.add_argument("--nu",type=int,default=101);a=p.parse_args()
    run(a.output,a.n,a.spins,a.nu)
