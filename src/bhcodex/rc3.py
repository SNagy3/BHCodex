"""Build combined atlas, response and exact counterexample comparisons."""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .asymptotic import extended,EXTENDED_NAMES,VIG_COMMIT,sv_inverse,distance
from .response import NAMES
from .asymptotic_response import matrix_audit

def run(out,n=201):
    from vig.geometry import MODELS
    from vig.slices import branch
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,m in MODELS.items():
        us=[0.] if name=="schwarzschild" else list(np.linspace(0,.999*m.u_ext,n))
        if name=="simpson_visser":us=sorted(set(us+[1.49,1.499,1.5,1.501,1.51]))
        for u in us:rows.append(extended(name,float(u)))
    atlas=pd.DataFrame(rows);atlas.to_csv(out/"combined_atlas.csv",index=False)
    base=extended("schwarzschild",0.)
    inv=[]
    for u in [0.,.1,.5,1.,1.4,1.49,1.499]:
        f=extended("simpson_visser",u)
        inv.append(dict(u=u,estimated_u=sv_inverse(f["log_coefficient_norm"]),
                        original_pair_distance=distance(base,f,NAMES[:2]),
                        old_eight_distance=distance(base,f,NAMES),
                        log_coefficient_norm=f["log_coefficient_norm"]))
    pd.DataFrame(inv).to_csv(out/"sv_inverse.csv",index=False)
    core=[]
    for b in [.3,.5,.8,1.,1.4]:
        f=extended("compact_core",b)
        for d in [1e-2,1e-5,1e-9]:
            a=branch("compact_core",b,d,512);s=branch("schwarzschild",0.,d,512)
            core.append(dict(b=b,delta=d,old_distance=distance(base,f,NAMES),
                new_log_class_distance=distance(base,f,NAMES+("R_star_norm","log_coefficient_norm","finite_offset_norm")),
                delta_v=abs(a["v"]-s["v"]),delta_V=abs(a["V"]-s["V"])))
    core=pd.DataFrame(core);core.to_csv(out/"core_blindness.csv",index=False)
    audit=matrix_audit();(out/"response.json").write_text(json.dumps(audit,indent=2))
    fig,ax=plt.subplots(figsize=(8,5))
    for name,g in atlas.groupby("model"):
        ax.plot(g.C_norm,g.log_coefficient_norm,label=name)
    ax.set(xlabel="Normalized critical growth",ylabel="Normalized log coefficient",yscale="log",title="Interior asymptotic discrimination");ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"asymptotic_fingerprints.png",dpi=200);plt.close(fig)
    report=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),vig_commit=VIG_COMMIT,
        combined_rows=len(atlas),descriptor_fields=len(EXTENDED_NAMES),power_law_rows=int((atlas.asymptotic_class=="power_law").sum()),
        old_rank=audit["old_rank"],local_rank=audit["local_rank"],local_nullity=audit["local_nullity"],
        offset_projections=audit["offset_projections"],core_cases=len(core),max_core_difference=float(core[["new_log_class_distance","delta_v","delta_V"]].max().max()),
        max_inverse_error=max(abs(row["u"]-row["estimated_u"]) for row in inv),
        scope="computed geometry and restricted turning family; no observations")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir()) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["old_rank"]!=8 or report["local_rank"]!=10 or report["max_core_difference"]>1e-7 or report["max_inverse_error"]>1e-7:raise SystemExit("RC3 integration gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--n",type=int,default=201);a=p.parse_args();run(a.output,a.n)
