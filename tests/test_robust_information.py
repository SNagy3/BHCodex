import numpy as np
import pytest
pytest.importorskip("bhruler3")
from bhcodex.robust_information import q_information,local_derivatives,design,calibration
def test_gaussian_information():
    d=np.array([1.,2.]);J=np.array([[1.],[0.]])
    C=np.eye(2)
    x=q_information(d,J,C,.2,(.3,))
    assert x==pytest.approx(.5*np.log1p(.04*(1/1.09+4)))
    assert q_information(d,J,C,.2,(3.,))<x
def test_subset_monotone():
    d,J=local_derivatives("hayward",.2,8.)
    C=np.eye(4)*.01**2
    assert q_information(d,J,C)>=q_information(d[:2],J[:2],C[:2,:2])-1e-12
def test_design_and_calibration():
    C=np.eye(4)*.01**2
    r=design("hayward",C)
    assert len(r)==162 and min(x["information_nats"] for x in r)>=0
    a=calibration("hayward",C,n=5,rn=5,draws=4)
    assert all(0<=x["pit"]<=1 for x in a)
