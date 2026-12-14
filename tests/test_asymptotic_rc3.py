import pytest
import sympy as sp
from bhcodex.geometry import r
from bhcodex.response import A0,NAMES
from bhcodex.asymptotic_response import local,offset_response,matrix_audit
pytest.importorskip("vig")
from bhcodex.asymptotic import extended,sv_inverse,EXTENDED_NAMES,distance

def test_rank():
    a=matrix_audit()
    assert a["old_rank"]==8 and a["local_rank"]==10 and a["local_nullity"]==2
    assert max(abs(v) for v in a["offset_projections"])>1e-14
def test_gauge():
    q=1/r**2
    assert local(sp.diff(A0,r)*q,sp.diff(q,r),q)==(0,0)
    assert abs(offset_response(sp.diff(A0,r)*q,sp.diff(q,r),q))<1e-20
def test_null_semantics_and_inverse():
    x=extended("simpson_visser",1.5)
    assert len(EXTENDED_NAMES)==13 and x["log_coefficient_norm"] is None
    assert x["power_amplitude"]>0 and x["deficit_exponent"]==-.25
    a=extended("simpson_visser",1.)
    assert sv_inverse(a["log_coefficient_norm"])==pytest.approx(1.)
    with pytest.raises(ValueError):distance(a,x,["log_coefficient_norm"])
def test_compact_core():
    a=extended("schwarzschild",0.)
    for b in [.3,1.,1.4]:
        c=extended("compact_core",b)
        assert distance(a,c,NAMES+("R_star_norm","log_coefficient_norm","finite_offset_norm"))<1e-12
def test_local_RN():
    a=extended("reissner_nordstrom",.001)
    s=extended("schwarzschild",0.)
    x,y=local(1/r**2)
    assert (a["R_star_norm"]-s["R_star_norm"])/1e-6==pytest.approx(float(x),rel=1e-4)
    assert (a["log_coefficient_norm"]-s["log_coefficient_norm"])/1e-6==pytest.approx(float(y),rel=1e-4)
    assert (a["finite_offset_norm"]-s["finite_offset_norm"])/1e-6==pytest.approx(float(offset_response(1/r**2)),rel=1e-4)
