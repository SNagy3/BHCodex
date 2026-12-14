"""Optional Streamlit prototype; one-point calculations, not real observations."""
import streamlit as st
from bhcodex.geometry import MODELS,fingerprint
from bhcodex.rotating import candidate_volume,extremal_u
st.title("BHCodex | Research explorer")
st.caption("Experimental calculations in G=c=M=1; not peer reviewed.")
tab1,tab2=st.tabs(["Static fingerprints","Rotating interior ansatz"])
with tab1:
    model=st.selectbox("Metric",list(MODELS))
    frac=st.slider("Fraction of extremal parameter",0.,.95,.3) if model!="schwarzschild" else 0.
    try: st.json(fingerprint(model,frac*MODELS[model].u_ext))
    except ValueError as e: st.error(str(e))
with tab2:
    a=st.slider("Spin",0.,.99,.5)
    q=st.slider("Fraction of extremal deformation",0.,.95,.3,key="rot")
    st.json(candidate_volume(a,q*extremal_u(a)))
