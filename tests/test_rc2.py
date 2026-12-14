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
    # Documented BVP tolerance, two pole cutoffs, and a separate truncation test.
    # At a=.08, edge=1e-5, tol=1e-9 may exhaust mesh nodes; see review status.
    solutions=[solve_stationary(a,0.,edge=edge,tol=1e-7,profile=True) for edge in (1e-4,1e-5)]
    for f in solutions:
        x,r,q=f["profile"]
        predicted=1.5-a*a*(13+x*x)/36
        assert f["max_rms_residual"]<=1e-7
        assert np.max(abs(r-predicted))<.2*a**4
        assert abs(f["rate"]/C0-(1-16*a*a/27))<.2*a**4
    assert abs(solutions[0]["rate"]-solutions[1]["rate"])/C0<.02*a**4
    assert abs(solutions[0]["pole_radius"]-solutions[1]["pole_radius"])<.02*a**4
