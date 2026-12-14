"""Analytic second variation, Galerkin spectrum on stationary axisymmetric profiles.
Even and odd angular modes on [-1,1], L²(dx) inner product. Finite-dimensional
Ritz estimates cannot certify absence of positive infinite-dimensional modes.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre
from scipy.interpolate import CubicHermiteSpline
from numpy.polynomial.legendre import legvander,legder,legval
from .euler_lagrange import solve_stationary,delta_derivative

def coefficients(a,u,x,r,q):
    d,dp=delta_derivative(r,a,u)
    den=r**3+2*u*u;m=r**3/den
    mp=6*u*u*r*r/den**2
    mpp=12*u*u*r/den**2-36*u*u*r**4/den**3
    dd=2-4*mp-2*r*mpp
    t=1-x*x;S=r*r+a*a*x*x;W=-d-t*q*q;Z=S*W
    if np.min(Z)<=0:raise ValueError("nonspacelike profile")
    zr=2*r*W-S*dp;zq=-2*S*t*q
    zrr=2*W-4*r*dp-S*dd;zrq=-4*r*t*q;zqq=-2*S*t
    root=np.sqrt(Z)
    hrr=zrr/(2*root)-zr*zr/(4*Z*root)
    hrq=zrq/(2*root)-zr*zq/(4*Z*root)
    hqq=zqq/(2*root)-zq*zq/(4*Z*root)
    return hrr,hrq,hqq

def spectrum(a,u,modes=16,nodes=128,edge=1e-5,profile=None):
    if not 2<=modes<=nodes//2:raise ValueError("invalid spectral resolution")
    if profile is None:profile=solve_stationary(a,u,edge=edge,profile=True)["profile"]
    z,r,q=profile;s=CubicHermiteSpline(z,r,q)
    x,w=roots_legendre(nodes);rr=s(abs(x));qq=s(abs(x),1)*np.sign(x)
    P=legvander(x,modes-1);D=np.column_stack([legval(x,legder(np.eye(modes)[i])) for i in range(modes)])
    A,B,C=coefficients(a,u,x,rr,qq)
    def gram(X,Y,f):return X.T@((w*f)[:,None]*Y)
    H=2*np.pi*(gram(P,P,A)+gram(P,D,B)+gram(D,P,B)+gram(D,D,C))
    M=gram(P,P,np.ones_like(w));H=(H+H.T)/2
    ev=eigh(H,M,eigvals_only=True)[::-1]
    return dict(a=a,u=u,modes=modes,nodes=nodes,edge=edge,largest_eigenvalue=float(ev[0]),
                eigenvalues=ev.tolist(),positive_count=int(np.sum(ev>1e-6)),
                max_derivative_coefficient=float(np.max(C)),status="finite Galerkin estimate")

def convergence(a,u):
    p1=solve_stationary(a,u,edge=1e-4,profile=True)["profile"]
    p2=solve_stationary(a,u,edge=1e-5,profile=True)["profile"]
    a1=spectrum(a,u,8,64,1e-4,p1);a2=spectrum(a,u,16,128,1e-5,p2);a3=spectrum(a,u,32,256,1e-5,p2)
    return dict(a=a,u=u,lambda8=a1["largest_eigenvalue"],lambda16=a2["largest_eigenvalue"],lambda32=a3["largest_eigenvalue"],
                change=abs(a3["largest_eigenvalue"]-a2["largest_eigenvalue"]),positive_count=a3["positive_count"])
