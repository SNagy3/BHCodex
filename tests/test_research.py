import numpy as np
import pytest
import sympy as sp
from bhcodex.geometry import fingerprint,r
from bhcodex.observables import curvature,radial_epicyclic,surface_gravity,sv_exact
from bhcodex.precision import dymnikova_shift
from bhcodex.higher_order import second_order
from bhcodex.variational import trial_volume
from bhcodex.rotating import candidate_volume
from bhcodex.validation import alternate

@pytest.mark.parametrize("p",[0.,.3,1.,1.5,1.8,1.98])
def test_sv_exact(p):
    f=fingerprint("simpson_visser",p); exact=sv_exact(p)
    for k in ("K_norm","C_norm","shadow_norm","horizon_area_norm","efficiency"):
        assert f[k]==pytest.approx(exact[k],abs=1e-7)
    assert 4*surface_gravity("simpson_visser",p)==pytest.approx(exact["surface_gravity_norm"],abs=1e-7)
    assert radial_epicyclic("simpson_visser",p)/radial_epicyclic("schwarzschild",0)==pytest.approx(exact["radial_epicyclic_norm_R8"],rel=1e-7)

def test_curvature():
    assert curvature("schwarzschild",4,0)==pytest.approx(48/4**6)
    assert curvature("simpson_visser",0,1)>0
    assert np.isfinite(curvature("simpson_visser",0,1))

def test_dymnikova():
    result=dymnikova_shift("1.1")
    assert float(result["delta_K"])==pytest.approx(1.22916804144e-34,rel=1e-8,abs=0)

def test_second_order():
    alpha,beta=second_order(4/r**4,-8/r**7)
    assert alpha==-sp.Rational(256,29)
    assert beta.is_finite

@pytest.mark.parametrize("a,p",[(0,0),(.5,0),(.9,.03)])
def test_trial_constant(a,p):
    base=candidate_volume(a,p)
    rate,_=trial_volume(a,p,[base["r_candidate"]],1601)
    assert rate==pytest.approx(base["C_rate"],rel=1e-6)

@pytest.mark.parametrize("model,p",[("hayward",.5),("bardeen",.5),("dymnikova",.9),("simpson_visser",1.8),("reissner_nordstrom",.8)])
def test_independent_solver(model,p):
    f=fingerprint(model,p);k,c=alternate(model,p)
    assert k==pytest.approx(f["K_norm"],rel=1e-6)
    assert c==pytest.approx(f["C_norm"],rel=1e-6)
