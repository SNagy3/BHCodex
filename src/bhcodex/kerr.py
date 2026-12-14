"""Independent equatorial Kerr–Hayward circular energy solver.
Radial mass-function family, prograde outer branch, G=c=M=1.
"""
import numpy as np
from scipy.optimize import minimize_scalar,brentq
import pandas as pd
from .geometry import K0
from .rotating import extremal_u

def kerr_reference(a):
    z1=1+np.cbrt(1-a*a)*(np.cbrt(1+a)+np.cbrt(1-a))
    z2=np.sqrt(3*a*a+z1*z1)
    r=3+z2-np.sqrt((3-z1)*(3+z1+2*z2))
    return r,1/(r**1.5+a)/(2*np.pi*K0)

def outer_horizon(a,u):
    hi=1+np.sqrt(1-a*a)
    if u==0:return hi
    lo=max(1-np.sqrt(1-a*a),1e-9)
    def d(r):return r*r-2*r**4/(r**3+2*u*u)+a*a
    sol=minimize_scalar(d,bounds=(lo,hi),method="bounded")
    if sol.fun>=0:raise ValueError("no resolved trapped interval")
    return brentq(d,sol.x,hi,xtol=1e-13)

def circular(r,a,u):
    r=np.asarray(r,dtype=float)
    m=r**3/(r**3+2*u*u)
    mp=6*u*u*r*r/(r**3+2*u*u)**2
    q=m/r; qp=mp/r-m/r**2
    tt=-1+2*q; tp=-2*a*q; pp=r*r+a*a+2*a*a*q
    ttd=2*qp; tpd=-2*a*qp; ppd=2*r+2*a*a*qp
    with np.errstate(invalid="ignore",divide="ignore"):
        rad=tpd*tpd-ttd*ppd
        omega=(-tpd+np.sqrt(rad))/ppd
        norm=-tt-2*omega*tp-omega*omega*pp
        energy=-(tt+omega*tp)/np.sqrt(norm)
    valid=(rad>=0)&(ppd>0)&(norm>0)&(omega>0)&(energy>0)&np.isfinite(energy)
    return np.where(valid,energy,np.inf),np.where(valid,omega,np.nan)

def solve(a,u):
    if not 0<=a<1 or not 0<=u<extremal_u(a):raise ValueError("outside domain")
    rh=outer_horizon(a,u)
    grid=np.geomspace(rh*(1+1e-7),30,1800)
    E,omega=circular(grid,a,u)
    # Work only on the contiguous physical branch connected to large radius.
    bad=np.flatnonzero(~np.isfinite(E));start=bad[-1]+1 if len(bad) else 0
    if start>=len(grid)-3:raise ValueError("outer physical branch unresolved")
    i=start+int(np.argmin(E[start:]))
    if i<=start or i>=len(grid)-1:raise ValueError("minimum not bracketed")
    sol=minimize_scalar(lambda r:float(circular(r,a,u)[0]),bounds=(grid[i-1],grid[i+1]),method="bounded",options={"xatol":1e-12})
    if not sol.success:raise ValueError("ISCO minimization failed")
    x=sol.x; e,w=circular(x,a,u)
    return dict(r_horizon=rh,r_isco=x,K_norm=float(w)/(2*np.pi*K0),efficiency=1-float(e))

def build_kerr(n_spin=101,n_u=101,fraction=.99):
    if n_spin<2 or n_u<2 or not 0<fraction<1:raise ValueError("invalid grid")
    rows=[]
    for a in np.linspace(0,.99,n_spin):
        a=float(a); limit=extremal_u(a)
        for u in np.linspace(0,fraction*limit,n_u):
            p=float(u)
            try:
                f=solve(a,p)
                if p==0:
                    r,k=kerr_reference(a)
                    if max(abs(f["r_isco"]/r-1),abs(f["K_norm"]/k-1))>1e-6:
                        raise ValueError("analytic Kerr anchor mismatch")
                rows.append(dict(a=a,u=p,u_ext=limit,**f,domain_flag="anchor" if p==0 else "ok"))
            except Exception as e:
                if p==0:raise
                rows.append(dict(a=a,u=p,u_ext=limit,domain_flag="failed",error=str(e)))
    return pd.DataFrame(rows)
