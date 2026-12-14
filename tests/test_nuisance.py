import math
import numpy as np
import pytest
pytest.importorskip("bhruler3")
from bhcodex.nuisance import marginal,H
from bhcodex.observable_inference import log_signature
from bhcodex.precision_exterior import dymnikova
def test_precision():
    a=dymnikova()
    assert a["log10_abs_frequency_difference"]<-200
    assert a["log10_abs_critical_impact_difference"]<-10
    assert a["log10_abs_critical_impact_difference"]>a["log10_abs_frequency_difference"]
def test_gaussian_marginal():
    C=np.eye(4)*.01**2
    y=log_signature("hayward",[math.log(10),.25],8,1000)
    p=marginal("hayward",y,C,n=9,rn=5)
    assert p["weights"].sum()==pytest.approx(1)
    P=np.diag([.2**2,.15**2])
    assert np.allclose(p["conditional_cov"],np.linalg.inv(np.linalg.inv(P)+H.T@np.linalg.solve(C,H)))
    assert np.all(p["predictive_sd"]>0)
