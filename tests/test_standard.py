import pytest
from bhcodex.standard import record,REQUIRED
def test_contract():
    r=record("schwarzschild",10.,None,False,0.,1.,1.,"example")
    assert set(REQUIRED)<=set(r)
    assert r["spin_a"] is None
    assert r["quantity_origin"]=="computed_geometry"
    assert r["Invariant_fISCO_tg"]==pytest.approx(.010829122239356613)
def test_missing_known_spin():
    with pytest.raises(ValueError):record("test",10.,None,True,0.,1.,1.,"example")
