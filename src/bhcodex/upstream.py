"""Read pinned upstream fixtures, check comparable rows without extrapolation."""
from pathlib import Path
import pandas as pd
import numpy as np
from .geometry import fingerprint,MODELS
from .integration import bhruler_export

def compare(root):
    root=Path(root);rows=[]
    for _,row in pd.read_csv(root/"bhruler.csv").iterrows():
        mass=float(row["Mass [M_sun]"]);f=bhruler_export(mass,1.)
        k=float(row["f_ISCO * t_g (dimensionless)"]);tg=float(row["t_g [s]"])
        rows.append(dict(source="BHRuler",name=row["Object"],mass=mass,
            delta_K=abs(f["Invariant_fISCO_tg"]-k),relative_tg=abs(f["Grav_Time_tg_s"]/tg-1),status="compared"))
    for name in ["hayward","bardeen"]:
        for i,row in pd.read_csv(root/(name+".csv")).iterrows():
            p=float(row["u"])
            if not 0<=p<MODELS[name].u_ext:
                rows.append(dict(source="VIG",name=name,u=p,source_row=i,status="outside_domain"));continue
            try:
                c=fingerprint(name,p)["C_norm"]
                ref=float(row["Ccrit_over_CR"])
                rows.append(dict(source="VIG",name=name,u=p,source_row=i,source_C=ref,C_norm=c,
                    delta_C=abs(c-ref),status="compared"))
            except Exception as e:
                rows.append(dict(source="VIG",name=name,u=p,source_row=i,status="failed",error=str(e)))
    return pd.DataFrame(rows)
