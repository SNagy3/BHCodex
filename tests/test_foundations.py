import numpy as np
import pandas as pd
import pytest
import sympy as sp
from bhcodex.geometry import r,MODELS,K0,C0,fingerprint,dymnikova_limit
from bhcodex.fingerprints import linear_response,local_polynomial
from bhcodex.forecast import thresholds
from bhcodex.rotating import candidate_volume,extremal_u
from bhcodex.inference import grid_posterior,identifiability

@pytest.mark.parametrize("name",list(MODELS))
def test_anchor(name):
    f=fingerprint(name,0.)
    assert f["K_norm"]==pytest.approx(1,abs=1e-7)
    assert f["C_rate"]==pytest.approx(C0,rel=1e-8)
    assert f["shadow_norm"]==pytest.approx(1,rel=1e-7)
    assert f["efficiency"]==pytest.approx(1-np.sqrt(8/9),rel=1e-7)

def test_sv():
    f=fingerprint("simpson_visser",1.)
    assert f["R_isco"]==pytest.approx(6,rel=1e-7)
    assert f["K_norm"]==pytest.approx(1,abs=1e-7)
    assert f["C_norm"]==pytest.approx(1,abs=1e-7)
    g=fingerprint("simpson_visser",1.8)
    assert 0<g["C_norm"]<1

def test_extremal():
    assert dymnikova_limit()==pytest.approx(1.13792241178,rel=1e-10)
    assert extremal_u(0)==pytest.approx(4/(3*np.sqrt(3)),rel=1e-8)
    assert candidate_volume(0,0)["C_rate"]==pytest.approx(C0,rel=1e-8)

@pytest.mark.parametrize("n",range(1,7))
def test_slope(n):
    assert linear_response(3/r**n)[2]==-sp.Rational(4**n,2*n*n-n+1)

def test_per_spin_domain():
    d=pd.DataFrame([(0.,0.,1.,"anchor"),(0.,.2,1.01,"ok"),(0.,.6,1.1,"ok"),
                    (.99,0.,5.,"anchor"),(.99,.02,5.1,"ok"),(.99,.05,5.4,"ok")],
                    columns=["a","u","K_norm","domain_flag"])
    out=thresholds(d,floors=[.05])
    assert .2<out.iloc[0].u_min<.6
    assert .02<out.iloc[1].u_min<.05

def test_inverse():
    w=grid_posterior([[0],[1]],[0],[[1]],np.log([.5,.5]))
    assert w.sum()==pytest.approx(1)
    assert w[0]>w[1]
    assert identifiability([[1,1]],[[1]])["rank"]==1

def test_degenerate_fit():
    with pytest.raises(ValueError): local_polynomial([1,1,1],[1,.9,.8])

def test_photon_pole_is_regular_for_geometric_quantities():
    from bhcodex.geometry import MODELS
    A,R,Ap,Hp,N,S,D=MODELS["schwarzschild"].values(3.,0.)
    assert A==pytest.approx(1/3)
    assert D==pytest.approx(0.)
    assert np.isfinite(S)
