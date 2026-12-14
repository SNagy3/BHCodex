import numpy as np
import pytest
pytest.importorskip("vig")
from bhcodex.inverse_geometry import curve,linear_kernel,modes,constrained_radius
from vig.geometry import critical
from vig.inverse import density

def test_exact_kernel():
    assert linear_kernel()==0

def test_function_fingerprint():
    z=np.linspace(.01,1.5,40)
    a=curve("schwarzschild",0.,z);b=curve("compact_core",.8,z)
    assert np.max(abs(a["y"]-b["y"]))<1e-10
    assert np.max(abs(a["v"]-b["v"]))<1e-10
    with pytest.raises(ValueError):curve("schwarzschild",0.,[1.,2.])

def test_conditional_metric():
    z=np.linspace(0,1.5,129)[1:]
    a=curve("schwarzschild",0.,z);r,_=constrained_radius(z,a["y"],2.)
    truth=np.array([density("schwarzschild",0.,w)[1] for w in z])
    assert np.max(abs(r-truth))<.003
    alt,_=constrained_radius(z,a["y"],2.02)
    assert np.min(abs(alt-r))>.019

def test_spectrum():
    _,a,_=modes(32);_,b,_=modes(128)
    assert a[0]/a[-1]<b[0]/b[-1]
