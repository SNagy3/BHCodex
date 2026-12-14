"""Stationary axisymmetric Euler-Lagrange BVP, equatorial symmetry.
Solves on x=cos(theta) in [0,1-edge]; approximate regular pole condition.
Restricted stationary family only; not a global volume proof.
"""
import numpy as np
from scipy.integrate import solve_bvp,trapezoid
from .rotating import candidate_volume,extremal_u

def delta_derivative(r,a,u):
    denom=r**3+2*u*u
    m=r**3/denom
    mp=6*u*u*r*r/denom**2
    return r*r-2*m*r+a*a,2*r-2*m-2*r*mp

def solve_stationary(a,u,edge=1e-4,tol=1e-7,profile=False):
    if not 0<=u<extremal_u(a):raise ValueError("outside domain")
    base=candidate_volume(a,u)
    def ode(x,y):
        r,q=y; t=1-x*x; tp=-2*x
        D,Dp=delta_derivative(r,a,u)
        S=r*r+a*a*x*x; Sd=2*r*q+2*a*a*x
        W=-D-t*q*q
        # Invalid iterates are not accepted; clipping merely stabilizes Newton.
        Wc=np.maximum(W,1e-14); Sc=np.maximum(S,1e-14)
        num=-(2*r*Wc-S*Dp)/(2*t*Sc)-q*(tp/t+Sd/(2*Sc)+(Dp*q+tp*q*q)/(2*Wc))
        return np.vstack((q,num/(1+t*q*q/Wc)))
    def bc(left,right):
        r,q=right; D,Dp=delta_derivative(r,a,u)
        S=r*r+a*a
        pole=(2*r*(-D)-S*Dp)/(4*S)
        return np.array([left[1],q-pole])
    x=np.linspace(0,1-edge,100)
    y=np.vstack((np.full_like(x,base["r_candidate"]),np.zeros_like(x)))
    sol=solve_bvp(ode,bc,x,y,tol=tol,max_nodes=10000)
    xx=np.linspace(0,1-edge,4001); rr,qq=sol.sol(xx)
    D,_=delta_derivative(rr,a,u);W=-D-(1-xx*xx)*qq*qq
    if not sol.success or np.min(rr)<=0 or np.min(W)<=0:raise ValueError("BVP not converged or not sampled-spacelike: "+sol.message)
    # Extrapolate last small interval using endpoint derivative; validate margin.
    rp=rr[-1]+edge*qq[-1];Dp,_=delta_derivative(rp,a,u)
    if rp<=0 or Dp>=0:raise ValueError("invalid extrapolated pole")
    integrand=np.sqrt((rr*rr+a*a*xx*xx)*W)
    tail=edge*(integrand[-1]+np.sqrt((rp*rp+a*a)*(-Dp)))/2
    rate=4*np.pi*(trapezoid(integrand,xx)+tail)
    result=dict(a=a,u=u,edge=edge,rate=rate,constant_rate=base["C_rate"],
        pole_radius=rp,equatorial_radius=float(rr[0]),min_margin=float(np.min(W)),
        max_rms_residual=float(np.max(sol.rms_residuals)),nodes=len(sol.x),
        status="stationary BVP; approximate pole and sampled constraints")
    if profile:
        result["profile"]=(np.r_[xx,1.],np.r_[rr,rp],np.r_[qq,qq[-1]])
    return result
