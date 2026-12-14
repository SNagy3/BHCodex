import math
import numpy as np
import pytest
pytest.importorskip("bhruler3");pytest.importorskip("vig")
from bhcodex.observable_inference import *
def test_schema():
    d=record("hayward",math.log(10),.25)
    assert not d["observed"] and d["origin"]=="synthetic_metric_prediction"
    assert "C_norm" not in d
def test_fit():
    t=[math.log(10),.25];y=log_signature("hayward",t);C=np.eye(4)*.01**2
    f=fit("hayward",y,C)
    assert f["mass"]==pytest.approx(10,rel=1e-7) and f["q"]==pytest.approx(.25,rel=1e-6)
def test_sv_information():
    t=[math.log(10),1.];J=jacobian("simpson_visser",t)
    assert np.max(abs(J[[0,2,3],1]))<1e-8 and abs(J[1,1])>0
    F=fisher("simpson_visser",t,np.eye(4))
    assert np.linalg.matrix_rank(F)==2
def test_posterior():
    y=log_signature("hayward",[math.log(10),.25])
    t,w,e=posterior("hayward",y,np.eye(4)*.01**2,9)
    assert len(w)==81 and w.sum()==pytest.approx(1)

def test_exterior_weak_resolution():
    from bhruler3.geometry import CAPS
    q=(.6*CAPS["dymnikova"])**2;t=[math.log(10),q];C=np.eye(4)*.01**2
    info=profile_information("dymnikova",t,C)
    assert info["range_snr"]<.01
    assert not info["numerical_recovery_gate"]
    y=log_signature("dymnikova",t)
    f=fit("dymnikova",y,C)
    assert f["chi2"]<1e-6
    # Parameter recovery is deliberately NOT a requirement here.
def test_profile_mass():
    y=log_signature("hayward",[math.log(10),.25])
    p=profile_curve("hayward",y,np.eye(4)*.01**2)
    assert min(r["chi2"] for r in p)<.1
