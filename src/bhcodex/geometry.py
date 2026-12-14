"""Static spherical geometry with independent areal radius.
Current interior backend explicitly requires B=1/A; general B is not yet supported.
All lengths are in units of M; positive-r exterior branch only.
"""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

r, u = sp.symbols("r u", real=True)
K0 = 1/(2*np.pi*6**1.5)
C0 = 3*np.sqrt(3)*np.pi

@dataclass(frozen=True)
class Metric:
    name: str
    A: sp.Expr
    R: sp.Expr
    u_ext: float
    @cached_property
    def functions(self):
        A, R = self.A, self.R
        H = R**2
        N = H**2*sp.diff(A,r)
        D = A*sp.diff(H,r)-H*sp.diff(A,r)
        # Marginal stability numerator; no divisions by the photon pole D=0.
        S = sp.diff(N,r)*D-N*sp.diff(D,r)
        return sp.lambdify((r,u), [A,R,sp.diff(A,r),sp.diff(H,r),N,S,D], "numpy")
    def values(self,x,p):
        if not 0 <= p < self.u_ext:
            raise ValueError("outside open black-hole domain")
        # All parameterized metrics in this registry have a Schwarzschild anchor.
        return (MODELS["schwarzschild"] if p == 0 else self).functions(x,p)
    def lapse(self,x,p):
        return self.values(x,p)[0]

def dymnikova_limit():
    x=brentq(lambda x: -np.log1p(-x/2)-x/(6*(1-x/2)),1.,1.999)
    return np.sqrt(3*x*x*(1-x/2))

MODELS = {
    "schwarzschild": Metric("Schwarzschild",1-2/r,r,1.0),
    "hayward": Metric("Hayward",1-2*r**2/(r**3+2*u**2),r,4/(3*np.sqrt(3))),
    "bardeen": Metric("Bardeen",1-2*r**2/(r*r+u*u)**sp.Rational(3,2),r,4/(3*np.sqrt(3))),
    "dymnikova": Metric("Dymnikova",1-2/r*(1-sp.exp(-r**3/(2*u*u))),r,dymnikova_limit()),
    "simpson_visser": Metric("Simpson–Visser",1-2/sp.sqrt(r*r+u*u),sp.sqrt(r*r+u*u),2.0),
    "reissner_nordstrom": Metric("Reissner–Nordström",1-2/r+u*u/r**2,r,1.0),
}

def crossings(fn,grid):
    roots=[]
    with np.errstate(all="ignore"):
        vals=np.asarray(fn(grid),dtype=float)
        if vals.ndim==0: vals=np.full(len(grid),float(vals))
        for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
            if not np.isfinite(fa) or not np.isfinite(fb): continue
            if fa==0: roots.append(float(a))
            elif fa*fb<0: roots.append(brentq(fn,a,b,xtol=1e-13))
    return sorted(set(roots))

def horizons(metric,p):
    if metric.name=="Schwarzschild" and p!=0: raise ValueError("Schwarzschild has no deformation")
    if p==0: return [2.]
    # Bracket the two horizons around the analytic minimum of each lapse.
    if metric.name=="Simpson–Visser":return [np.sqrt((2-p)*(2+p))]
    if metric.name=="Reissner–Nordström":
        s=np.sqrt((1-p)*(1+p))
        return [p*p/(1+s),1+s]
    if metric.name=="Hayward":
        xmin=(4*p*p)**(1/3)
    elif metric.name=="Bardeen":
        xmin=np.sqrt(2)*p
    elif metric.name=="Dymnikova":
        z=brentq(lambda z:np.expm1(z)-3*z,1,3)
        xmin=(2*p*p*z)**(1/3)
    else:
        roots=crossings(lambda x:metric.lapse(x,p),np.geomspace(1e-8,10,1600))
        if not roots:raise ValueError("no resolved horizon")
        return roots
    def f(x):
        if x==0:return 1.
        if metric.name=="Dymnikova":
            return 1+2*np.expm1(-x**3/(2*p*p))/x
        return metric.lapse(x,p)
    if f(xmin)>=0:raise ValueError("horizon minimum not negative; precision limit")
    return [brentq(f,0,xmin,xtol=1e-14),brentq(f,xmin,3,xtol=1e-14)]

def exterior(metric,p):
    rh=horizons(metric,p)[-1]
    grid=np.geomspace(rh*(1+1e-7),100.,1800)
    def dl(x): return metric.values(x,p)[5]
    roots=crossings(dl,grid)
    stable=[]
    for x in roots:
        A,R,Ap,Hp,N,_,D=metric.values(x,p)
        if A>0 and D>0 and N>0 and Hp>0 and Ap>0 and dl(x*(1-1e-5))<0<dl(x*(1+1e-5)):
            stable.append(x)
    if not stable: raise ValueError("no resolved physical ISCO")
    x=max(stable) # outermost stable branch, not all possible disconnected branches
    A,R,Ap,Hp,N,_,D=metric.values(x,p)
    L2=N/D
    omega=np.sqrt(Ap/Hp)
    E=np.sqrt(A*(1+L2/R**2))
    def photon(x):
        A,R,Ap,Hp,*_=metric.values(x,p)
        return Ap*R**2-A*Hp
    pr=[q for q in crossings(photon,grid) if metric.lapse(q,p)>0]
    b=np.nan
    if pr:
        q=max(pr); aq,Rq,*_=metric.values(q,p); b=Rq/np.sqrt(aq)
    return dict(r_horizon=rh,R_horizon=metric.values(rh,p)[1],r_isco=x,R_isco=R,
                K_norm=omega/(2*np.pi*K0),shadow_norm=b/(3*np.sqrt(3)),
                efficiency=1-E,horizon_area_norm=(metric.values(rh,p)[1]/2)**2)

def interior(metric,p):
    """Late-time constant-coordinate-radius volume-rate candidate, B=1/A.
    Includes the throat endpoint for black-bounce geometries. Not a global
    maximal-slice existence proof; no rotating or horizonless extrapolation.
    """
    roots=horizons(metric,p)
    bounds=[0.,*roots]
    def objective(x):
        if x<=0 and metric.name!="Simpson–Visser": return 0.
        if p==0 and x<=0: return 0.
        A,R,*_=metric.values(x,p)
        return R**4*max(0.,-A)
    candidates=[]
    for l,h in zip(bounds[:-1],bounds[1:]):
        if metric.lapse((l+h)/2,p)>=0: continue
        grid=np.linspace(l,h,401); vals=np.zeros_like(grid)
        positive=grid>0
        A,R,*_=metric.values(grid[positive],p)
        vals[positive]=R**4*np.maximum(0.,-A)
        vals[0]=objective(grid[0])
        candidates.extend([(vals[0],l),(vals[-1],h)])
        for i in range(1,len(grid)-1):
            if vals[i]>=vals[i-1] and vals[i]>=vals[i+1] and vals[i]>0:
                sol=minimize_scalar(lambda x:-objective(x),bounds=(grid[i-1],grid[i+1]),method="bounded",options={"xatol":1e-13})
                candidates.append((-sol.fun,sol.x))
    if not candidates: raise ValueError("no resolved trapped interval")
    val,x=max(candidates)
    rate=4*np.pi*np.sqrt(val)
    return dict(r_volume=x,C_rate=rate,C_norm=rate/C0)

def fingerprint(model,p):
    m=MODELS[model]
    return {"model":model,"u":p,**exterior(m,p),**interior(m,p)}
