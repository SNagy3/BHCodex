"""BHCodex Observatory: research interface, not a calibrated telescope."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from bhcodex.geometry import MODELS,fingerprint,r
from bhcodex.multidimensional import vector
from bhcodex.response import NAMES,response
from bhcodex.nonuniqueness import core
from bhcodex.horizon_audit import horizons_core,triple_core,triple_horizon
from bhcodex.euler_lagrange import solve_stationary
from bhcodex.rotating import extremal_u
from bhcodex.spectral import spectrum
from bhcodex.kerr import solve
from bhcodex.inference import grid_posterior
from bhcodex.observables import sv_exact

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="BHCodex Observatory",layout="wide")
st.title("BHCodex Observatory")
st.caption("RC5 development | Geometrized units G=c=M=1 | Research review candidate. Not observational evidence.")
panel=st.sidebar.radio("Research workspace",["Geometry explorer","Fingerprint atlas","Interior laboratory","Physical admissibility","Inverse observatory","Mathematical laboratory","Research catalog","Reconstruction Observatory","Unified consistency","Scientific documentation"])

def table(df,name):
    st.dataframe(df,hide_index=True)
    st.download_button("Download "+name+" CSV",df.to_csv(index=False),name+".csv","text/csv")

try:
    if panel=="Geometry explorer":
        model=st.selectbox("Metric",list(MODELS))
        f=st.slider("Fraction of extremal deformation",0.,.99,.3) if model!="schwarzschild" else 0.
        p=f*MODELS[model].u_ext
        result=fingerprint(model,p)
        st.subheader("Horizon and orbit")
        table(pd.DataFrame({"Quantity":list(result),"Value":[str(v) for v in result.values()]}),"geometry")
        st.subheader("Normalized geometric fingerprint")
        table(pd.DataFrame({"Observable":NAMES,"Normalized value":vector(model,p)}),"fingerprint")
        st.subheader("VIG asymptotic descriptors")
        try:
            from bhcodex.asymptotic import extended,EXTRA
            x=extended(model,p)
            table(pd.DataFrame({"Descriptor":EXTRA,"Value":[str(x[k]) for k in EXTRA]}),"asymptotic")
            st.caption("Restricted outer turning branch; None denotes inapplicable. Install pinned VIG source for this optional panel.")
        except ImportError:
            st.info("Install pinned VIG Alpha.2 to enable asymptotic descriptors.")
    elif panel=="Fingerprint atlas":
        models=st.multiselect("Models",list(MODELS),default=["hayward","bardeen","simpson_visser"])
        n=st.slider("Samples per family",11,101,21,step=10)
        if st.button("Compute selected atlas") and models:
            df=pd.DataFrame([dict(model=name,u=p,**dict(zip(NAMES,vector(name,p)))) for name in models for p in ([0.] if name=="schwarzschild" else np.linspace(0,.95*MODELS[name].u_ext,n))])
            table(df,"atlas");st.scatter_chart(df,x="K_norm",y="C_norm",color="model")
    elif panel=="Interior laboratory":
        a=st.slider("Dimensionless spin",0.,.99,.5)
        f=st.slider("Fraction of extremal deformation",0.,.9,.3)
        if st.button("Solve stationary interior"):
            u=f*extremal_u(a);v=solve_stationary(a,u,profile=True);e=solve(a,u)
            p=v.pop("profile");sp=spectrum(a,u,profile=p)
            st.json(dict(**v,K_norm=e["K_norm"],largest_Ritz_eigenvalue=sp["largest_eigenvalue"]))
            df=pd.DataFrame({"x=cos(theta)":p[0],"r/M":p[1],"dr/dx":p[2]})
            st.line_chart(df.set_index("x=cos(theta)")[["r/M"]]);table(df,"stationary_profile")
            st.caption("Stationary axisymmetric solution and finite Galerkin spectrum, not global maximality.")
    elif panel=="Physical admissibility":
        b=st.slider("Core matching radius b/M",.3,1.49,1.)
        kind=st.radio("Inner horizon construction",["Simple","Triple"])
        h=horizons_core(b);x=h["r_inner"]
        if kind=="Triple":h=triple_horizon(b)
        grid=np.unique(np.r_[np.linspace(0,3,301),np.linspace(.6*x,1.4*x,301)])
        df=pd.DataFrame([dict(r=y,**(core(y,b) if kind=="Simple" else triple_core(y,b,x))) for y in grid])
        st.json(h)
        st.line_chart(df.set_index("r")[["NEC","WEC","DEC","SEC"]]);table(df,"stress_profile")
        st.caption("Effective stress tensor only; zero surface gravity does not imply stability.")
    elif panel=="Inverse observatory":
        p=st.slider("Synthetic Simpson–Visser deformation",0.,1.5,1.)
        sigma=st.slider("Additive normalized uncertainty",.001,.05,.01)
        grid=np.linspace(0,1.5,151)
        pred=np.array([[sv_exact(x)[k] for k in ("K_norm","C_norm","surface_gravity_norm")] for x in grid])
        obs=np.array([1.,1.,sv_exact(p)["surface_gravity_norm"]])
        prior=np.full(len(grid),-np.log(len(grid)))
        df=pd.DataFrame({"u/M":grid,"K,C only":grid_posterior(pred[:,:2],obs[:2],np.eye(2)*sigma**2,prior),"K,C,surface gravity":grid_posterior(pred,obs,np.eye(3)*sigma**2,prior)})
        st.line_chart(df.set_index("u/M"));table(df,"synthetic_posterior")
        st.caption("Toy Gaussian likelihood, noiseless synthetic central values. Not a telescope forecast.")
    elif panel=="Mathematical laboratory":
        n=st.slider("Lapse power n",1,12,4)
        h=r**(-n);res=response(h)
        table(pd.DataFrame({"Observable":list(res),"Exact derivative":[str(v) for v in res.values()]}),"response")
        st.latex(r"\alpha_n=-\frac{4^n}{2n^2-n+1}")
    elif panel=="Reconstruction Observatory":
        st.caption("Synthetic momentum-parametrized interior data; assume reciprocal metric and known outer radius.")
        try:
            from vig.geometry import critical
            from vig.inverse import forward,density,cumulative_from_linear_data
            name=st.selectbox("Reciprocal metric",["schwarzschild","hayward","bardeen","reissner_nordstrom"])
            u=0. if name=="schwarzschild" else .5*MODELS[name].u_ext
            f=critical(name,u)
            h=st.slider("Assumed horizon radius",.95*f["r_outer"],1.05*f["r_outer"],f["r_outer"])
            if st.button("Reconstruct geometry"):
                z=np.linspace(0,.95*f["W"],129)[1:]
                y=[forward(name,u,w)[0] for w in z]
                r,A=cumulative_from_linear_data(z,y,h)
                df=pd.DataFrame({"z":z,"reconstructed radius":r,"true radius":[density(name,u,w)[1] for w in z]})
                st.line_chart(df.set_index("z"));table(df,"inverse_geometry")
        except ImportError:st.info("Install pinned VIG Alpha.3 source.")
    elif panel=="Unified consistency":
        st.caption("Pinned BHRuler, VIG and BHCodex comparisons in declared dimensionless geometry.")
        try:
            from bhcodex.unified import comparison
            name=st.selectbox("Shared spherical metric",list(MODELS))
            p=0. if name=="schwarzschild" else .5*MODELS[name].u_ext
            if st.button("Compare three repositories"):
                x=comparison(name,p)
                table(pd.DataFrame({"quantity":list(x),"value":[str(v) for v in x.values()]}),"consistency")
        except ImportError:st.info("Install pinned BHRuler and VIG source.")
    elif panel=="Research catalog":
        dirs=[ROOT/x for x in ("alpha2_artifacts","alpha3_artifacts","alpha4_artifacts","beta1_artifacts","research_artifacts")]
        files=[p for d in dirs if d.is_dir() for p in sorted(d.glob("*.csv"))]
        if not files:st.info("Generate or extract a workflow artifact directory in this project to browse its tables.")
        else:
            f=st.selectbox("Generated CSV",files,format_func=lambda p:str(p.relative_to(ROOT)))
            table(pd.read_csv(f),f.stem)
    else:
        st.markdown("Read the definitions, assumptions, proofs and limitations before using outputs.")
        for name,path in [("Review manuscript","Paper/bhcodex_v2_beta1_review.md"),("Proof audit","docs/BETA1_THEOREMS.md"),("Claim ledger","docs/claim_ledger.csv"),("Review protocol","docs/INDEPENDENT_REVIEW.md"),("Interoperability standard","docs/INTEROPERABILITY_STANDARD.md")]:
            st.markdown(f"[{name}](https://github.com/SNagy3/BHCodex/blob/research/v2-foundations/{path})")
except (ValueError,ArithmeticError) as exc:
    st.error(str(exc))
