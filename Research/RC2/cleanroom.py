"""Independent numerical implementation. No imports from bhcodex.
Run with --history pointing at extracted RC1 artifact directories.
Root, quadrature and finite-dimensional tests are not interval proofs.
"""
import argparse,json,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import sympy as s
from scipy.optimize import brentq,minimize_scalar,minimize
from scipy.special import roots_legendre
from scipy.linalg import eigh
from numpy.polynomial.legendre import legval,legder,legvander

r,u=s.symbols("r u",positive=True)
@lru_cache(None)
def jets(model):
    R=r
    if model=="schwarzschild": A=1-2/r
    elif model=="hayward": A=1-2*r*r/(r**3+2*u*u)
    elif model=="bardeen": A=1-2*r*r/(r*r+u*u)**s.Rational(3,2)
    elif model=="dymnikova": A=1-2/r*(1-s.exp(-r**3/(2*u*u)))
    elif model=="simpson_visser": R=s.sqrt(r*r+u*u);A=1-2/R
    elif model=="reissner_nordstrom": A=1-2/r+u*u/r**2
    else:raise ValueError(model)
    H=R*R
    D=A*s.diff(H,r)-H*s.diff(A,r)
    E=A*A*s.diff(H,r)/D
    L=H*H*s.diff(A,r)/D
    V2=s.diff(A,r,2)*(1+L/H)-2*s.diff(A,r)*L*s.diff(H,r)/H**2+A*L*(2*s.diff(H,r)**2/H**3-s.diff(H,r,2)/H**2)
    W=-A*H*H
    return s.lambdify((r,u),(A,R,s.diff(A,r),s.diff(H,r),D,E,L,s.diff(E,r),s.diff(L,r),V2,W,s.diff(W,r)),"numpy")

def roots(fun,grid):
    v=np.asarray([fun(x) for x in grid],float);out=[]
    for x,y,a,b in zip(grid[:-1],grid[1:],v[:-1],v[1:]):
        if np.isfinite(a) and np.isfinite(b):
            if a==0:out.append(x)
            elif a*b<0:out.append(brentq(fun,x,y,xtol=1e-13))
    return out

def static(model,p):
    f=jets("schwarzschild" if p==0 else model)
    def v(x):
        with np.errstate(all="ignore"):return np.asarray(f(x,p),float)
    # Independently bracket outer horizon via dense grid; avoid extremal endpoint.
    h=roots(lambda x:v(x)[0],np.geomspace(1e-7,4,1800))
    if not h:raise ValueError("no horizon")
    rh=h[-1]
    # Scan physical circular branch first, then find three independent criteria.
    grid=np.geomspace(rh*(1+1e-6),40,1000)
    valid=[x for x in grid if (lambda a:a[0]>0 and a[4]>0 and a[5]>0 and a[6]>0)(v(x))]
    if len(valid)<4:raise ValueError("no circular branch")
    answers=[]
    for j in (7,8,9):
        rr=roots(lambda x:v(x)[j],valid)
        rr=[x for x in rr if v(x)[4]>0 and v(x*(1-1e-6))[j]<0<v(x*(1+1e-6))[j]]
        if not rr:raise ValueError("no marginal stability crossing")
        answers.append(max(rr))
    x=answers[0];a=v(x)
    k=6**1.5*np.sqrt(a[2]/a[3])
    # Independent derivative roots and bounded maximization of W on trapped domains.
    if model=="simpson_visser" and p>0:
        low=0.
    else:low=h[-2] if len(h)>1 else max(1e-10,rh*1e-8)
    # Horizon searches can miss tiny inner roots; the W objective is tested throughout.
    def W(x):
        if x==0:return p**4*(2/p-1)
        return v(x)[10]
    lo=max(low,1e-10)
    rr=roots(lambda z:v(z)[11],np.linspace(lo,rh,1200))
    candidates=[(W(z),z) for z in [low,rh,*rr]]
    maximum=max(candidates)
    fit=minimize_scalar(lambda z:-W(z),bounds=(low,rh),method="bounded",options={"xatol":1e-12})
    return dict(r_isco=x,K_norm=k,C_norm=np.sqrt(maximum[0]*16/27),
        r_volume=maximum[1],max_isco_method_difference=max(answers)-min(answers),
        volume_method_difference=abs(maximum[0]+fit.fun))

def delta(r,a,u):
    d=r**3+2*u*u
    m=r**3/d;mp=6*u*u*r*r/d**2;mpp=12*u*u*r/d**2-36*u*u*r**4/d**3
    return r*r-2*m*r+a*a,2*r-2*m-2*r*mp,2-4*mp-2*r*mpp

def local(a,u,x,r,q):
    t=1-x*x;S=r*r+a*a*x*x;d,dp,dd=delta(r,a,u);W=-d-t*q*q
    Z=S*W
    if np.min(r)<=0 or np.min(W)<=0:raise ValueError("not sampled-spacelike")
    root=np.sqrt(Z);zr=2*r*W-S*dp;zq=-2*S*t*q
    A=(2*W-4*r*dp-S*dd)/(2*root)-zr*zr/(4*root**3)
    B=-2*r*t*q/root-zr*zq/(4*root**3)
    C=-S*t/root-zq*zq/(4*root**3)
    return root,zr/(2*root),zq/(2*root),A,B,C,W

def stationary(a,u,modes=8,nodes=160):
    # Direct Rayleigh-Ritz action maximization, no BVP or existing profile.
    x,w=roots_legendre(nodes);t=1-x*x
    dmin=minimize_scalar(lambda z:delta(z,a,u)[0],bounds=(max(.001,1-np.sqrt(1-a*a)),2),method="bounded")
    if dmin.fun>=0:raise ValueError("no trapped interval")
    hi=brentq(lambda z:delta(z,a,u)[0],dmin.x,2.1)
    lo=brentq(lambda z:delta(z,a,u)[0],1e-10,dmin.x) if delta(1e-10,a,u)[0]>0 else 0.
    P=legvander(x,2*(modes-1))[:,::2]
    D=np.column_stack([legval(x,legder(np.eye(2*modes-1)[2*i])) for i in range(modes)])
    def action(c):
        try:root,fr,fq,*_=local(a,u,x,P@c,D@c)
        except ValueError:return 1e5+np.dot(c,c),2*c
        return -2*np.pi*np.dot(w,root),-2*np.pi*(P.T@(w*fr)+D.T@(w*fq))
    start=np.zeros(modes);start[0]=minimize_scalar(lambda z:action(np.r_[z,np.zeros(modes-1)])[0],bounds=(lo+1e-8,hi-1e-8),method="bounded").x
    res=minimize(action,start,jac=True,method="BFGS",options={"gtol":1e-9,"maxiter":400})
    grad=float(np.linalg.norm(action(res.x)[1],ord=np.inf))
    if grad>1e-5:raise ValueError("optimization residual too large")
    # Independent piecewise-linear finite element Hessian with Gauss integration.
    n=120;g,wg=roots_legendre(4);nodesx=np.linspace(-1,1,n+1)
    H=np.zeros((n+1,n+1));M=H.copy();schur=-np.inf;minW=np.inf
    poly=np.zeros(2*modes-1);poly[::2]=res.x
    for i,(l,h) in enumerate(zip(nodesx[:-1],nodesx[1:])):
        X=(h+l)/2+(h-l)*g/2;Wgt=wg*(h-l)/2
        R=legval(X,poly);Q=legval(X,legder(poly));_,_,_,A,B,C,W=local(a,u,X,R,Q)
        schur=max(schur,float(np.max(A-B*B/C)));minW=min(minW,float(np.min(W)))
        N=np.column_stack(((1-g)/2,(1+g)/2));G=np.tile([-1/(h-l),1/(h-l)],(len(g),1))
        def gram(U,V,f):return U.T@((Wgt*f)[:,None]*V)
        H[i:i+2,i:i+2]+=2*np.pi*(gram(N,N,A)+gram(N,G,B)+gram(G,N,B)+gram(G,G,C))
        M[i:i+2,i:i+2]+=gram(N,N,np.ones_like(g))
    ev=eigh(H,M,subset_by_index=[n,n],eigvals_only=True)[0]
    return dict(C_norm=-action(res.x)[0]/(3*np.sqrt(3)*np.pi),gradient=grad,
                fe_largest_eigenvalue=float(ev),sampled_schur_max=schur,margin=minW)

def run(history,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);history=Path(history)
    base=pd.read_csv(history/"alpha2/static_atlas.csv")
    rows=[]
    for model,g in base.groupby("model"):
        for i in np.unique(np.linspace(0,len(g)-1,7,dtype=int)):
            ref=g.iloc[i]
            try:
                f=static(model,float(ref.u))
                rows.append(dict(model=model,u=ref.u,**f,delta_K=abs(f["K_norm"]-ref.K_norm),delta_C=abs(f["C_norm"]-ref.C_norm),status="ok"))
            except Exception as e:rows.append(dict(model=model,u=ref.u,status="failed",error=str(e)))
    st=pd.DataFrame(rows);st.to_csv(out/"static_replication.csv",index=False)
    ref=pd.read_csv(history/"alpha4/rotating_surface.csv");rot=[]
    # Exact archived parameter pairs, selected on each of five spin slices.
    for a in ref.a.unique()[::5]:
        for _,row in ref[ref.a==a].iloc[::5].iterrows():
            try:
                f=stationary(float(a),float(row.u))
                rot.append(dict(a=a,u=row.u,**f,delta_C=abs(f["C_norm"]-row.C_norm),status="ok"))
            except Exception as e:rot.append(dict(a=a,u=row.u,status="failed",error=str(e)))
    rot=pd.DataFrame(rot);rot.to_csv(out/"rotating_replication.csv",index=False)
    report=dict(static_cases=len(st),static_failures=int((st.status!="ok").sum()),
        max_delta_K=float(st.delta_K.max()),max_delta_C=float(st.delta_C.max()),
        max_isco_method_difference=float(st.max_isco_method_difference.max()),
        rotating_cases=len(rot),rotating_failures=int((rot.status!="ok").sum()),
        max_rotating_delta_C=float(rot.delta_C.max()),max_fe_eigenvalue=float(rot.fe_largest_eigenvalue.max()),
        max_sampled_schur=float(rot.sampled_schur_max.max()),
        scope="independently coded numerical methods; not independent human review or interval proof")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    (out/"sha256.txt").write_text("\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.glob("*")) if p.is_file() and p.name!="sha256.txt")+"\n")
    print(json.dumps(report))
    if report["static_failures"] or report["rotating_failures"] or max(report["max_delta_K"],report["max_delta_C"],report["max_rotating_delta_C"])>1e-5:raise SystemExit("replication gate failed")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--history",required=True);p.add_argument("--output",required=True);a=p.parse_args();run(a.history,a.output)
