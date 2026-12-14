import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from .robust_information import design,calibration
def run(out):
    from vig.nec_certificate import certify
    from bhruler3.infall import transfer_infall,thin_reference
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    C=.01**2*.35**abs(np.arange(4)[:,None]-np.arange(4))
    models=["hayward","bardeen","dymnikova","simpson_visser","reissner_nordstrom"]
    rows=[r for m in models for r in design(m,C)]
    a=pd.DataFrame(rows);a.to_csv(out/"design.csv",index=False)
    summary=a.groupby(["model","subset"]).information_nats.agg(["min","median","max"]).reset_index()
    summary.to_csv(out/"design_summary.csv",index=False)
    c=pd.DataFrame([r for i,m in enumerate(models) for r in calibration(m,C,seed=719+i)])
    c.to_csv(out/"calibration.csv",index=False)
    cal=c.groupby("model").central90.mean().to_dict()
    x=transfer_infall("schwarzschild",0,6,opacity=0)["intensity"];y=thin_reference("schwarzschild",0,6)
    report=dict(design_rows=len(a),calibration_draws=len(c),central90_fraction=cal,transfer_relative_error=abs(x/y-1),certificate=certify(),scope="local Gaussian design and same-prior discrete calibration, no real-data likelihood")
    (out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["transfer_relative_error"]>.002:raise SystemExit("gate")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);run(p.parse_args().output)
