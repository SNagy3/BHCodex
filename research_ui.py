"""Accessible experimental explorer; tables and CSV exports alongside charts."""
import streamlit as st
import pandas as pd
import numpy as np
from bhcodex.geometry import MODELS
from bhcodex.response import NAMES
from bhcodex.multidimensional import vector
from bhcodex.nonuniqueness import core,exact_fingerprint
from bhcodex.euler_lagrange import solve_stationary
from bhcodex.rotating import extremal_u
from bhcodex.kerr import solve

st.title("BHCodex | Research explorer")
st.caption("Experimental geometry in G=c=M=1. Restricted interior volume, not observational inference.")
t1,t2,t3=st.tabs(["Static geometry","Exact degeneracy","Rotating geometry"])
with t1:
    name=st.selectbox("Metric",list(MODELS))
    f=st.slider("Fraction of extremal parameter",0.,.99,.3) if name!="schwarzschild" else 0.
    try:
        v=vector(name,f*MODELS[name].u_ext)
        df=pd.DataFrame({"Observable":NAMES,"Normalized value":v})
        st.dataframe(df,hide_index=True);st.bar_chart(df.set_index("Observable"))
        st.download_button("Download fingerprint CSV",df.to_csv(index=False),"fingerprint.csv")
    except ValueError as e:st.error(str(e))
with t2:
    b=st.slider("Core matching radius (M)",.2,1.49,1.)
    df=pd.DataFrame([dict(r=x,**core(x,b)) for x in np.linspace(0,3,301)])
    st.write("All eight selected fingerprints are identical to Schwarzschild under the specified prescription.")
    st.dataframe(pd.DataFrame({"Observable":NAMES,"Normalized value":list(exact_fingerprint(b).values())}),hide_index=True)
    st.line_chart(df.set_index("r")[["mass"]]);st.line_chart(df.set_index("r")[["rho","pr","pt"]])
    st.download_button("Download core profile CSV",df.to_csv(index=False),"core.csv")
with t3:
    a=st.slider("Spin a*",0.,.99,.5)
    f=st.slider("Fraction of rotating extremal deformation",0.,.9,.3,key="rot")
    try:
        p=f*extremal_u(a);v=solve_stationary(a,p);e=solve(a,p)
        st.json(dict(**v,K_norm=e["K_norm"]))
    except ValueError as e:st.error(str(e))
