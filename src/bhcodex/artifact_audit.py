"""Verify historical artifact manifests and inspect numerical summary tables."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.image import imread

def inspect(root,expected_commit):
    root=Path(root);manifest=root/"sha256.txt";verified=[]
    for line in manifest.read_text().splitlines():
        digest,name=line.split("  ",1)
        if Path(name).name!=name:raise ValueError("unsafe manifest path")
        p=root/name
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError(f"hash mismatch: {name}")
        verified.append(name)
    actual={p.name for p in root.iterdir() if p.is_file() and p.name!="sha256.txt"}
    if len(verified)!=len(set(verified)) or set(verified)!=actual:raise ValueError("manifest coverage mismatch")
    report=json.loads((root/"report.json").read_text())
    if report["commit"]!=expected_commit:raise ValueError("wrong historical commit")
    tables={};figures={}
    for p in root.glob("*.csv"):
        try:d=pd.read_csv(p)
        except pd.errors.EmptyDataError:tables[p.name]={"rows":0,"empty":True};continue
        tables[p.name]={"rows":len(d),"columns":list(d.columns),
            "nonfinite_numeric_cells":int((~np.isfinite(d.select_dtypes(include=[np.number]).to_numpy())).sum())}
    for p in root.glob("*.png"):
        im=imread(p)
        if im.shape[0]<100 or im.shape[1]<100 or not np.isfinite(im).all() or np.std(im)==0:raise ValueError(f"invalid image: {p.name}")
        figures[p.name]={"width":im.shape[1],"height":im.shape[0]}
    return dict(commit=expected_commit,hash_verified=len(verified),tables=tables,figures=figures,source_report=report)
