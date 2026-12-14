import math
import numpy as np
import pandas as pd
import streamlit as st
from bhruler3.geometry import CAPS,landmarks,kerr_isco,kerr_orbit
from bhruler3.optics import ray,critical_impact,kerr_shadow,shadow_mask
from vig.asymptotic import descriptor
from vig.physical_inverse import radius_bounds,local_audit
from bhcodex.observable_inference import record,selection,posterior,log_signature
from bhcodex.unified import comparison
st.set_page_config(page_title="USRF Beta.1 staging",layout="wide")
st.title("Unified Spacetime Observatory")
st.caption("Development preview: geometric calculations and synthetic inference, not observed interior measurements.")
panel=st.sidebar.radio("Laboratory",["Exterior","Optics","Interior","Inverse","Identifiability","Evidence","Review"])
model=st.sidebar.selectbox("Metric",list(CAPS));u=0. if CAPS[model]==0 else st.sidebar.slider("Deformation fraction",0.,.95,.5)*CAPS[model]
if panel=="Exterior":
    st.json(landmarks(model,u))
    a=st.slider("Kerr spin",-.99,.99,0.)
    st.json(kerr_orbit(kerr_isco(a),a))
elif panel=="Optics":
    b=critical_impact(model,u);st.metric("Critical impact / M",b)
    if st.button("Trace rays"):
        rows=[]
        for x in [.98,1.02]:
            r=ray(model,u,x*b);rows.append(dict(ratio=x,status=r["status"],residual=r["residual"]))
        st.dataframe(rows)
    _,mask=shadow_mask(model,u);st.image(mask,caption="Geometric capture mask (not emission)")
elif panel=="Interior":st.json(descriptor(model,u))
elif panel=="Inverse":
    st.json(local_audit(1e-6))
    st.caption("Local sampled strict NEC only; no global physical completion.")
    I=st.slider("Cumulative weighted measure",0.,1.,.5)
    lo,hi=radius_bounds(I,2.,.8)
    st.json({"lower":float(lo),"upper":float(hi)})
elif panel=="Identifiability":
    st.json(record(model,math.log(10),u*u))
    if model!="schwarzschild" and st.button("Compute information"):
        st.dataframe(selection(model,[math.log(10),u*u],np.eye(4)*.01**2))
elif panel=="Evidence":
    st.json(comparison(model,u))
    st.markdown("[BHRuler sourced estimates](https://github.com/SNagy3/BHRuler/tree/research/usrf-beta1/data)")
elif panel=="Review":
    st.markdown("Conditional results: fixed radius, distance, normalization, slice prescription and metric class. No measured interior, emission model, global maximality or peer review.")
