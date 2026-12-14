import argparse,json
from pathlib import Path
import math
import numpy as np
import pandas as pd
from .nuisance import marginal,weighted_quantile,nuisance_information
from .observable_inference import log_signature
from .precision_exterior import dymnikova
def run(out):
    from bhruler3.geometry import CAPS
    from bhruler3.transfer import transfer
    from vig.global_nec import baseline_bounds,curve,W,RS
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    models=list(CAPS);C=.01**2*.35**abs(np.arange(4)[:,None]-np.arange(4));L=np.linalg.cholesky(C)
    rng=np.random.default_rng(117);rows=[];infos=[];conv=[]
    for m in models:
        q=(.6*CAPS[m])**2;y=log_signature(m,[math.log(10),q],8,1000)
        if q:infos.append(dict(model=m,**{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in nuisance_information(m,[math.log(10),math.log(1000),q,8],C).items()}))
        for n in [21,41,81]:
            p=marginal(m,y,C,n=n,rn=n)
            conv.append(dict(model=m,n=n,log_evidence=p["log_evidence"],q_mean=float(p["weights"]@p["theta"][:,0])))
        for trial in range(3):
            obs=y+L@rng.normal(size=4)
            for candidate in models:
                p=marginal(candidate,obs,C,n=25,rn=19);w=p["weights"];t=p["theta"]
                rows.append(dict(truth=m,candidate=candidate,trial=trial,log_evidence=p["log_evidence"],
                    q16=weighted_quantile(t[:,0],w,.16),q50=weighted_quantile(t[:,0],w,.5),q84=weighted_quantile(t[:,0],w,.84),
                    predictive_max_standardized_residual=float(np.max(abs(obs-p["predictive_mean"])/p["predictive_sd"]))))
    pd.DataFrame(rows).to_csv(out/"model_evidence.csv",index=False)
    pd.DataFrame(infos).to_csv(out/"nuisance_information.csv",index=False)
    pd.DataFrame(conv).to_csv(out/"grid_convergence.csv",index=False)
    hp=[dymnikova(R=str(r)) for r in [3,6,8,10]]
    pd.DataFrame(hp).to_csv(out/"dymnikova_precision.csv",index=False)
    toy=[]
    for m in models:
        for b in [4.,6.,8.]:
            a=transfer(m,.5*CAPS[m],b);toy.append(dict(model=m,b=b,intensity=a["intensity"],origin="toy_static_shell"))
    pd.DataFrame(toy).to_csv(out/"emission_signatures.csv",index=False)
    err=max(float(np.max(abs(curve(f*W(RS),1e-7)-curve(f*W(RS)))/(1+abs(curve(f*W(RS)))))) for f in [.2,.6,.9])
    report=dict(model_evaluations=len(rows),grid_cases=len(conv),emission_cases=len(toy),global_nec_baseline=baseline_bounds(),equivalence_error=err,scope="synthetic log-signatures; Gaussian log M and distance priors, uniform q and R; toy emission excluded from likelihood")
    (out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if err>1e-7 or min(baseline_bounds().values())<=0:raise SystemExit("gate")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
