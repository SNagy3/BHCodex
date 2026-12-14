"""Second-order Taylor descriptor via implicit differentiation.
Valid for smooth families, nondegenerate persistent extrema and K'(0)≠0.
"""
import sympy as sp

def implicit_derivatives(F,Q,x,e,x0):
    """Derivatives of Q(x(e),e), with F(x(e),e)=0."""
    at=lambda expr:sp.simplify(expr.subs({x:x0,e:0}))
    Fx=at(sp.diff(F,x))
    if Fx==0: raise ValueError("degenerate stationary point")
    x1=-at(sp.diff(F,e))/Fx
    x2=-(at(sp.diff(F,e,2))+2*at(sp.diff(F,x,e))*x1+at(sp.diff(F,x,2))*x1*x1)/Fx
    q1=at(sp.diff(Q,e))+at(sp.diff(Q,x))*x1
    q2=at(sp.diff(Q,e,2))+2*at(sp.diff(Q,x,e))*x1+at(sp.diff(Q,x,2))*x1*x1+at(sp.diff(Q,x))*x2
    return sp.simplify(q1),sp.simplify(q2)

def second_order(h,j):
    """A=1-2/r+e h+e² j, R=r; returns α,β for C=1+αX+βX²."""
    from .geometry import r
    e=sp.Symbol("e",real=True)
    A=1-2/r+e*h+e**2*j
    Ap=sp.diff(A,r)
    F=3*A*Ap+r*A*sp.diff(A,r,2)-2*r*Ap**2
    K=sp.sqrt(Ap/(2*r))*6**sp.Rational(3,2)
    W=-r**4*A
    C=sp.sqrt(W/sp.Rational(27,16))
    k1,k2=implicit_derivatives(F,K,r,e,6)
    c1,c2=implicit_derivatives(sp.diff(W,r),C,r,e,sp.Rational(3,2))
    if k1==0: raise ValueError("exterior-degenerate expansion")
    return sp.simplify(c1/k1),sp.simplify((c2*k1-c1*k2)/(2*k1**3))
