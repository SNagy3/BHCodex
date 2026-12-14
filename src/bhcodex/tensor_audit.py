"""Independent coordinate tensor contraction from metric jets.
Evaluates at theta=pi/2 (spherical symmetry); does not import closed-form
Einstein or Kretschmann expressions. Singular coordinate points excluded.
"""
import numpy as np

def tensor(A,Ap,App,B,Bp,Bpp,R,Rp,Rpp):
    if A==0 or B==0 or R<=0:raise ValueError("singular coordinate chart")
    g=np.diag([-A,B,R*R,R*R]);inv=np.linalg.inv(g)
    d=np.zeros((4,4,4));dd=np.zeros((4,4,4,4))
    d[:,:,1]=np.diag([-Ap,Bp,2*R*Rp,2*R*Rp])
    dd[:,:,1,1]=np.diag([-App,Bpp,2*(Rp*Rp+R*Rpp),2*(Rp*Rp+R*Rpp)])
    dd[3,3,2,2]=-2*R*R
    dinv=np.stack([-inv@d[:,:,c]@inv for c in range(4)],axis=2)
    gamma=np.zeros((4,4,4));dg=np.zeros((4,4,4,4))
    for a,b,c in np.ndindex(4,4,4):
        v=np.array([d[e,c,b]+d[e,b,c]-d[b,c,e] for e in range(4)])
        gamma[a,b,c]=.5*inv[a]@v
        for k in range(4):
            dv=np.array([dd[e,c,b,k]+dd[e,b,c,k]-dd[b,c,e,k] for e in range(4)])
            dg[a,b,c,k]=.5*(dinv[a,:,k]@v+inv[a]@dv)
    riem=np.zeros((4,4,4,4))
    for a,b,c,e in np.ndindex(4,4,4,4):
        riem[a,b,c,e]=dg[a,e,b,c]-dg[a,c,b,e]+gamma[a,c,:]@gamma[:,e,b]-gamma[a,e,:]@gamma[:,c,b]
    ric=np.einsum("abad->bd",riem)
    scalar=float(np.trace(inv@ric))
    mixed=inv@ric-np.eye(4)*scalar/2
    factors=np.einsum("a,b,c,d->abcd",np.diag(g),np.diag(inv),np.diag(inv),np.diag(inv))
    kretschmann=float(np.sum(riem**2*factors))
    rho,pr,pt=-mixed[0,0],mixed[1,1],mixed[2,2]
    if A<0:rho,pr=-pr,-rho
    return dict(rho=rho/(8*np.pi),pr=pr/(8*np.pi),pt=pt/(8*np.pi),
                kretschmann=kretschmann,ricci_scalar=scalar)

def reciprocal(A,Ap,App,R,Rp,Rpp):
    return tensor(A,Ap,App,1/A,-Ap/A**2,2*Ap**2/A**3-App/A**2,R,Rp,Rpp)

def pullback_schwarzschild(x,epsilon):
    """Nonlinear radial reparam R=x+epsilon exp(-x), no time change."""
    s=epsilon*np.exp(-x);R=x+s;Rp=1-s;Rpp=s;Rppp=-s
    if Rp<=0 or R<=0 or R==2:raise ValueError("invalid chart")
    A=1-2/R;Ap=2*Rp/R**2;App=2*Rpp/R**2-4*Rp**2/R**3
    B=Rp**2/A
    Bp=2*Rp*Rpp/A-Rp**2*Ap/A**2
    Bpp=2*(Rpp**2+Rp*Rppp)/A-4*Rp*Rpp*Ap/A**2-Rp**2*App/A**2+2*Rp**2*Ap**2/A**3
    return dict(R=R,**tensor(A,Ap,App,B,Bp,Bpp,R,Rp,Rpp))
