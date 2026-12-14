"""Experimental Kerr-Hayward constant-r interior volume-rate ansatz.
NOT a variational proof of maximal hypersurfaces; assumes ingoing Kerr-like
metric with radial mass function m=r^3/(r^3+2u^2), Δ=r²-2mr+a².
"""
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from .geometry import C0

def extremal_u(a):
    if not 0<=a<1: raise ValueError("require 0<=a<1")
    lo,hi=1-np.sqrt(1-a*a),1+np.sqrt(1-a*a)
    def usq(r): return r**3*(2*r-r*r-a*a)/(2*(r*r+a*a))
    res=minimize_scalar(lambda r:-usq(r),bounds=(max(lo,1e-10),hi),method="bounded")
    return np.sqrt(-res.fun)

def candidate_volume(a,u):
    if not 0<=u<extremal_u(a): raise ValueError("outside subextremal domain")
    def delta(r): return r*r-2*r*(r**3/(r**3+2*u*u))+a*a
    lo,hi=max(1-np.sqrt(1-a*a),1e-10),1+np.sqrt(1-a*a)
    res=minimize_scalar(delta,bounds=(lo,hi),method="bounded")
    if res.fun>=0: raise ValueError("no trapped interval resolved")
    x=res.x
    if delta(lo)<0: left=lo
    else: left=brentq(delta,lo,x)
    if delta(hi)<0: right=hi
    else: right=brentq(delta,x,hi)
    def rate(r):
        angular=2*r if a==0 else np.hypot(r,a)+r*r/a*np.arcsinh(a/r)
        return 2*np.pi*np.sqrt(max(0.,-delta(r)))*angular
    sol=minimize_scalar(lambda r:-rate(r),bounds=(left,right),method="bounded")
    return {"r_candidate":sol.x,"C_rate":-sol.fun,"C_norm":-sol.fun/C0,
            "status":"constant-r ansatz; global maximality unproved"}
