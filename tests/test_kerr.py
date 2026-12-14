import pytest
from bhcodex.kerr import solve,kerr_reference,build_kerr
from bhcodex.geometry import fingerprint

@pytest.mark.parametrize("a",[0,.3,.7,.95,.99])
def test_kerr_anchor(a):
    f=solve(a,0);r,k=kerr_reference(a)
    assert f["K_norm"]==pytest.approx(k,rel=1e-6)
    assert f["r_isco"]==pytest.approx(r,rel=1e-6)

@pytest.mark.parametrize("u",[.1,.3,.6])
def test_static_hayward_limit(u):
    f=solve(0,u)
    assert f["K_norm"]==pytest.approx(fingerprint("hayward",u)["K_norm"],rel=1e-6)
