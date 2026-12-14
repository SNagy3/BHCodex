import pytest
import numpy as np
pytest.importorskip("vig")
pytest.importorskip("bhruler3")
from bhcodex.unified import comparison,unit_comparison,rotation_comparison,gap_profile,whitened_scores
@pytest.mark.parametrize("m,p",[("schwarzschild",0.),("hayward",.6),("bardeen",.6),("dymnikova",.9),("simpson_visser",1.5),("simpson_visser",1.8),("reissner_nordstrom",.9)])
def test_three_repo(m,p):
    a=comparison(m,p)
    assert max(v for k,v in a.items() if k.startswith("delta_"))<1e-6
def test_units():
    for m in [5.,1e6,1e11]:assert unit_comparison(m)["error"]<1e-12
def test_rotating():
    a=rotation_comparison(.7,0.)
    assert a["delta_trial"]<1e-6 and a["delta_stationary"]<1e-6 and a["delta_K"]<1e-6
def test_gap():
    r=np.linspace(2.01,6,1000);D,N,m=gap_profile(r)
    assert np.all(D[(r<=2.2)|(r>=2.8)]==1)
    assert N.min()<0<N.max() and abs(m-1).max()>1e-4
def test_covariance():
    C=np.array([[2.,.7],[.7,1.]])
    p=np.array([[1.,2.],[3.,4.]]);y=np.array([.4,1.])
    assert np.allclose(whitened_scores(p,y,C),np.einsum("ij,jk,ik->i",p-y,np.linalg.inv(C),p-y))
