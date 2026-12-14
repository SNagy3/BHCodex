"""Joint stationary fingerprint surface and finite-mode stability checks."""
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from numpy.polynomial.legendre import legval,legder
from .euler_lagrange import solve_stationary,delta_derivative
from .geometry import C0
from .kerr import solve
from .rotating import extremal_u

def stability(a,u,profile,step=1e-5,modes=3):
    """Sampled second variation on even Legendre modes only."""
    x,r,q=profile;t=1-x*x
    B=[];D=[]
    for n in range(modes):
        c=np.zeros(2*n+1);c[-1]=1
        B.append(legval(x,c));D.append(legval(x,legder(c)))
    B=np.array(B);D=np.array(D)
    def V(c):
        rr=r+c@B;qq=q+c@D
        delta,_=delta_derivative(rr,a,u)
        W=-delta-t*qq**2
        if np.min(W)<=0 or np.min(rr)<=0:raise ValueError("trial leaves spacelike domain")
        return 4*np.pi*trapezoid(np.sqrt((rr*rr+a*a*x*x)*W),x)
    z=np.zeros(modes);v0=V(z);H=np.empty((modes,modes));grad=[]
    E=np.eye(modes)*step
    for i in range(modes):
        grad.append((V(E[i])-V(-E[i]))/(2*step))
        for j in range(modes):
            H[i,j]=(V(E[i]+E[j])-V(E[i]-E[j])-V(-E[i]+E[j])+V(-E[i]-E[j]))/(4*step**2)
    return dict(max_hessian_eigenvalue=float(np.linalg.eigvalsh(H).max()),
                max_gradient=float(np.max(np.abs(grad))),modes=modes,step=step)

def build_surface(n_spin=21,n_u=21):
    rows=[]
    for a in np.linspace(0,.99,n_spin):
        for frac in np.linspace(0,.9,n_u):
            u=float(frac*extremal_u(float(a)))
            try:
                f=solve_stationary(a,u,edge=1e-5,profile=True)
                prof=f.pop("profile")
                e=solve(float(a),u)
                s=stability(a,u,prof)
                rows.append(dict(a=a,u=u,fraction=frac,K_norm=e["K_norm"],C_norm=f["rate"]/C0,
                    constant_C_norm=f["constant_rate"]/C0,**s,margin=f["min_margin"],
                    residual=f["max_rms_residual"],status="ok"))
            except Exception as exc:rows.append(dict(a=a,u=u,fraction=frac,status="failed",error=str(exc)))
    return pd.DataFrame(rows)
