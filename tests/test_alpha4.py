import numpy as np
import pytest
from bhcodex.admissibility import stress,areal_stress
from bhcodex.nonuniqueness import core,exact_fingerprint,volume_integrand_squared,exterior_bump
from bhcodex.replication import convergence
from bhcodex.information import fisher,subsets

@pytest.mark.parametrize("b",[.5,1.,1.4])
def test_regular_core(b):
    assert np.isfinite(core(0,b)["kretschmann"])
    assert core(0,b)["kretschmann"]==pytest.approx(core(1e-6,b)["kretschmann"],rel=1e-8)
    assert core(b,b)["mass"]==1
    assert core(b,b)["A"]==pytest.approx(core(b*(1-1e-8),b)["A"],abs=1e-7)
    assert min(core(x,b)["NEC"] for x in np.linspace(0,3,200))>=-1e-12
    assert min(core(x,b)["WEC"] for x in np.linspace(0,3,200))>=-1e-12
    assert core(0,b)["SEC"]<0
    assert all(v==1 for v in exact_fingerprint(b).values())
    assert volume_integrand_squared(1.5,b)==pytest.approx(27/16)
    assert max(volume_integrand_squared(x,b) for x in np.linspace(0,2,301))<=27/16+1e-12

def test_stress():
    assert abs(stress("schwarzschild",4,0)["rho"])<1e-15
    f=stress("reissner_nordstrom",4,.6)
    assert f["rho"]==pytest.approx(.6**2/(8*np.pi*4**4))
    assert f["pr"]==pytest.approx(-f["rho"])
    assert f["pt"]==pytest.approx(f["rho"])
    assert stress("simpson_visser",4,1)["NEC"]<0

def test_bump():
    assert exterior_bump(8)["mass"]==pytest.approx(1)
    assert exterior_bump(9.5)["mass"]!=pytest.approx(1)
    assert exterior_bump(9.75)["NEC"]<0

@pytest.mark.parametrize("name,u",[("hayward",.5),("bardeen",.5),("dymnikova",.9),("simpson_visser",1.8),("reissner_nordstrom",.8)])
def test_high_precision(name,u):
    f=convergence(name,u)
    assert max(f["delta_K"],f["delta_C"])<1e-6
    assert f["precision_agreement"]<1e-35

def test_fisher():
    J=np.eye(2);C=np.eye(2)
    assert np.allclose(fisher(J,C),J)
    f=subsets(J,C,["x","y"],1,np.eye(2))
    assert len(f)==2 and (f["rank"]==1).all()
