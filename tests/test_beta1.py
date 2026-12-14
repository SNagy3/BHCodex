import numpy as np
import pytest
from bhcodex.horizon_audit import horizons_core,triple_core,triple_horizon
from bhcodex.tensor_audit import reciprocal,pullback_schwarzschild
from bhcodex.observables import derivatives,curvature
from bhcodex.admissibility import stress
from bhcodex.spectral import spectrum
from bhcodex.nonuniqueness import core
from bhcodex.proof_audit import certificate

def test_proof():
    c=certificate()
    assert c["m_at_0"]=="0" and c["m_at_1"]=="1"
    assert c["matching_derivatives"]==["0","0","0"]
    assert c["volume_max"]=="27/16"

@pytest.mark.parametrize("b",[.3,.8,1.4])
def test_horizons(b):
    h=horizons_core(b);x=h["r_inner"]
    assert 0<x<b and h["kappa_inner"]>0
    assert abs(core(x,b)["A"])<1e-10
    z=triple_horizon(b)
    assert z["kappa_inner"]==0 and z["A_third_derivative"]<0
    f=triple_core(x,b,x)
    assert abs(f["A"])<1e-20 and abs(f["Ap"])<1e-15
    assert abs(f["App"])<1e-8
    assert triple_core(x*.999,b,x)["A"]>0>triple_core(x*1.001,b,x)["A"]
    for y in np.linspace(0,2,301):
        f=triple_core(y,b,x)
        assert f["mass"]<=1+1e-12
        assert -y**4*f["A"]<=27/16+1e-12
    assert -1.5**4*triple_core(1.5,b,x)["A"]==pytest.approx(27/16)

@pytest.mark.parametrize("name,x,p",[
    ("schwarzschild",4,0),("reissner_nordstrom",4,.6),("hayward",1,.3),
    ("bardeen",1,.3),("dymnikova",4,.9),("simpson_visser",.5,1.)])
def test_independent_tensor(name,x,p):
    a=reciprocal(*derivatives(name,x,p));b=stress(name,x,p)
    for k in ("rho","pr","pt"):
        assert a[k]==pytest.approx(b[k],abs=1e-10)
    assert a["kretschmann"]==pytest.approx(curvature(name,x,p),rel=1e-8)

@pytest.mark.parametrize("x,e",[(1.,.1),(3.,.5),(8.,-.5)])
def test_nonlinear_gauge(x,e):
    a=pullback_schwarzschild(x,e)
    assert abs(a["ricci_scalar"])<1e-10
    assert a["kretschmann"]==pytest.approx(48/a["R"]**6,rel=1e-8)

def test_schwarzschild_spectrum():
    s=spectrum(0.,0.,modes=8,nodes=64)
    # Analytic L²(dx)-normalized Hessian eigenvalues in Schwarzschild.
    exact=[-2*np.pi*np.sqrt(3)*(2+l*(l+1)) for l in range(8)]
    assert np.allclose(s["eigenvalues"],exact,rtol=1e-6)
