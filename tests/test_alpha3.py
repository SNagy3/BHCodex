import numpy as np
import pytest
import sympy as sp
from bhcodex.geometry import r
from bhcodex.response import response,response_matrix,NAMES,A0
from bhcodex.multidimensional import vector,adaptive_model
from bhcodex.euler_lagrange import solve_stationary
from bhcodex.integration import bhruler_export,vig_export
from bhcodex.observables import sv_exact

def test_gauge():
    q=1/r**2
    assert all(x==0 for x in response(sp.diff(A0,r)*q,sp.diff(q,r),q).values())

def test_sv_linear_response():
    # In areal gauge SV has unmodified lapse and B=(1-u²/R²)^(-1)/A.
    out=response(0,1/(2*r*r))
    assert out["K_norm"]==out["C_norm"]==out["shadow_norm"]==0
    assert out["kappa_norm"]==-sp.Rational(1,8)
    assert out["radial_epicyclic_norm_R8"]==-sp.Rational(1,128)

@pytest.mark.parametrize("model,h", [("hayward",4/r**4),("bardeen",3/r**3),("reissner_nordstrom",1/r**2)])
def test_response_finite_difference(model,h):
    p=.003
    num=(vector(model,p)-1)/p**2
    analytic=np.array(list(response(h).values()),float)
    assert np.allclose(num,analytic,rtol=3e-3,atol=3e-4)

def test_matrix_kernel():
    basis=[(r**(-n),0,0) for n in range(2,12)]
    J=response_matrix(basis)
    assert J.shape==(8,10)
    assert len(J.nullspace())>=2
    assert all(J*x==sp.zeros(8,1) for x in J.nullspace())

def test_vector_anchor():
    assert np.allclose(vector("schwarzschild",0),1,rtol=1e-7)

def test_bvp_spherical():
    f=solve_stationary(0,0)
    assert f["rate"]==pytest.approx(f["constant_rate"],rel=1e-6)

def test_units():
    f=bhruler_export(10,1)
    g=bhruler_export(100,1)
    assert f["Invariant_fISCO_tg"]==g["Invariant_fISCO_tg"]
    assert g["Orbital_Period_s"]/f["Orbital_Period_s"]==pytest.approx(10)
    assert vig_export(100,1)["Ccrit_geometric_m2"]/vig_export(10,1)["Ccrit_geometric_m2"]==pytest.approx(100)
