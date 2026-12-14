"""Exact algebra checks for the compact-core construction and DEC obstruction."""
import sympy as sp

def certificate():
    x,b=sp.symbols("x b", positive=True)
    m=sp.Rational(315,16)*(x**3/3-3*x**5/5+3*x**7/7-x**9/9)
    rho=sp.simplify(sp.diff(m,x)/(4*sp.pi*b**3*x*x))
    pt=sp.simplify(-rho-x*sp.diff(rho,x)/2)
    nec=sp.factor(rho+pt)
    dec=sp.factor(rho-pt)
    W=2*x**3-x**4
    return dict(m_at_0=str(m.subs(x,0)),m_at_1=str(m.subs(x,1)),
        matching_derivatives=[str(sp.diff(m,x,n).subs(x,1)) for n in (1,2,3)],
        mass_derivative=str(sp.factor(sp.diff(m,x))),density=str(sp.factor(rho)),
        tangential_NEC=str(nec),DEC_upper_margin=str(dec),
        volume_max=str(W.subs(x,sp.Rational(3,2))),
        volume_bound_factor=str(sp.factor(sp.Rational(27,16)-W)))
