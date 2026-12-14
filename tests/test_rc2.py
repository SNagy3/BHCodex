import sympy as s
import pytest
import numpy as np
from bhcodex.euler_lagrange import solve_stationary
from bhcodex.geometry import C0

def test_small_parameter_symbolic():
    r,x,e,d,z=s.symbols("r x e d z",real=True)
    L=s.sqrt((r*r+e*x*x)*(2*r**4/(r**3+2*d)-r*r-e-z*z))
    at={r:s.Rational(3,2),e:0,d:0,z:0}
    assert s.simplify(s.diff(L,r,2).subs(at))==-2*s.sqrt(3)
    assert s.simplify(s.diff(L,z,2).subs(at))==-s.sqrt(3)
    f=-(13+x*x)/36
    lap=s.diff((1-x*x)*s.diff(f,x),x)
    assert s.simplify(s.sqrt(3)*(lap-2*f)+s.diff(L,r,e).subs(at))==0
    assert s.simplify(s.diff(L,r,d).subs(at))==0
    for p,v in [(e,-s.Rational(16,27)),(d,-s.Rational(32,27))]:
        assert s.simplify(s.integrate(s.diff(L,p).subs(at),(x,-1,1))*2/(3*s.sqrt(3)))==v

@pytest.mark.parametrize("a",[.02,.04,.08])
def test_published_kerr_small_spin(a):
    f=solve_stationary(a,0.,edge=1e-5,tol=1e-9,profile=True)
    x,r,q=f["profile"]
    predicted=1.5-a*a*(13+x*x)/36
    # O(a^4) residual, not an exact finite-spin equality.
    assert np.max(abs(r-predicted))<2*a**4
    assert abs(f["rate"]/C0-(1-16*a*a/27))<2*a**4
