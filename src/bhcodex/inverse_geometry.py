"""RC4 function-valued fingerprint. Explicit VIG dependency and domain.
C-parametrized classical data, not measured black hole volume.
"""
import math
import numpy as np
import sympy as sp
VIG_INVERSE_COMMIT="c018be076a399b3a5e695a4c5faba198523d91c0"
def curve(model,u,z):
    from vig.inverse import forward
    from vig.geometry import critical
    z=np.asarray(z,float)
    f=critical(model,u)
    if z.ndim!=1 or len(z)==0 or np.any(np.diff(z)<=0) or z[0]<=0 or z[-1]>=f["W"]:
        raise ValueError("common physical momentum grid required")
    data=np.array([forward(model,u,v) for v in z])
    return dict(model=model,u=float(u),z=z,y=data[:,0],v=data[:,1],
                w_star=f["W"],vig_commit=VIG_INVERSE_COMMIT,
                prescription="outer_turn_to_outer_horizon; M=1; z=(C/4pi)^2; y=V/(4pi)")
def linear_kernel():
    """Symbolic fixed-w density response along an exact equivalence orbit."""
    r=sp.symbols("r",positive=True)
    w,D,xi=[sp.Function(n)(r) for n in ["w","D","xi"]]
    wp=sp.diff(w,r)
    dw=wp*xi;dD=sp.diff(D,r)*xi+D*(sp.diff(xi,r)+4*xi/r)
    shift=-dw/wp
    dlogJ=dD/D-sp.diff(dw,r)/wp+(sp.diff(D,r)/D+4/r-sp.diff(w,r,2)/wp)*shift
    return sp.simplify(dlogJ)
def modes(n=128,upper=1.):
    from vig.inverse import matrix
    e=np.linspace(0,upper,n+1)
    A=matrix(e)
    U,s,Vh=np.linalg.svd(A,full_matrices=False)
    return U,s,Vh
def constrained_radius(z,y,rh):
    """Conditional inverse with known horizon and reciprocal class."""
    from vig.inverse import cumulative_from_linear_data
    return cumulative_from_linear_data(z,y,rh)
