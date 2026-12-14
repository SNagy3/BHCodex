"""Rebuild a static atlas with explicit failed rows, not silent omissions."""
import argparse
import numpy as np
import pandas as pd
from .geometry import MODELS,fingerprint
from .forecast import thresholds

def build(n=100,fraction=.9):
    if n<2 or not 0<fraction<1: raise ValueError("invalid scan")
    rows=[]
    for key,m in MODELS.items():
        grid=[0.] if key=="schwarzschild" else np.linspace(0,fraction*m.u_ext,n)
        for p in grid:
            try:
                row=fingerprint(key,float(p))
                if p==0 and max(abs(row["K_norm"]-1),abs(row["C_norm"]-1))>1e-6:
                    raise RuntimeError("anchor gate failed")
                rows.append({**row,"status":"ok"})
            except Exception as exc:
                if p==0: raise
                rows.append({"model":key,"u":p,"status":"failed","error":str(exc)})
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("static"); s.add_argument("--n",type=int,default=100); s.add_argument("--output",required=True)
    f=sub.add_parser("forecast"); f.add_argument("--input",required=True); f.add_argument("--output",required=True); f.add_argument("--significance",type=float,default=1)
    args=parser.parse_args()
    df=build(args.n) if args.cmd=="static" else thresholds(pd.read_csv(args.input),significance=args.significance)
    df.to_csv(args.output,index=False)
if __name__=="__main__": main()
