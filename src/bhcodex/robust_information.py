"""Local Gaussian design with nuisance priors, and discrete prior-predictive calibration.
No observation model is calibrated to an instrument.
"""
import itertools,math
import numpy as np
from scipy.special import logsumexp
from .nuisance import H,marginal
from .observable_inference import NAMES,log_signature
def local_derivatives(model,q,R):
    from bhruler3.geometry import CAPS
    h=min(1e-5,q/2,(CAPS[model]**2-q)/2)
    if h<=0:raise ValueError("interior q")
    def f(q,R):return log_signature(model,[math.log(10),q],R,1000)
    dq=(f(q+h,R)-f(q-h,R))/(2*h)
    dr=(f(q,R+1e-4)-f(q,R-1e-4))/2e-4
    return dq,np.column_stack([H,dr])
def q_information(dq,Jn,C,prior_q=.1,prior_n=(.2,.15,1.)):
    """I(q;y)=.5 log(1+variance_q*dq^T(C+Jn Pn Jn^T)^-1*dq)."""
    if prior_q<=0 or min(prior_n)<=0:raise ValueError("positive prior scales")
    S=C+Jn@np.diag(np.asarray(prior_n)**2)@Jn.T
    k=float(dq@np.linalg.solve(S,dq))
    return .5*math.log1p(prior_q**2*k)
def design(model,C,count=2):
    from bhruler3.geometry import CAPS
    if CAPS[model]<=0:raise ValueError("parameterized metric")
    rows=[]
    subsets=list(itertools.combinations(range(4),count))
    for f,R in itertools.product([.2,.5,.8],[7.5,9.,10.5]):
        q=(CAPS[model]*f)**2;dq,Jn=local_derivatives(model,q,R)
        for prior_n in [(.1,.05,.3),(.2,.15,1.),(.4,.3,2.)]:
            for ids in subsets:
                i=np.array(ids)
                rows.append(dict(model=model,q=q,R=R,prior_n=str(prior_n),subset=";".join(NAMES[k] for k in ids),
                    information_nats=q_information(dq[i],Jn[i],C[np.ix_(i,i)],prior_n=prior_n)))
    return rows
def calibration(model,C,n=15,rn=11,draws=60,seed=719):
    """Self-consistency under the same finite discrete q,R prior used by inference.
    Randomized PIT for discrete q: F(q-)+U p(q). Not real-data coverage."""
    from bhruler3.geometry import CAPS
    rng=np.random.default_rng(seed);mu=np.array([math.log(10),math.log(1000)]);sd=np.array([.2,.15])
    cap=CAPS[model]**2*.999
    qs=(np.arange(n)+.5)/n*cap;rs=7+(np.arange(rn)+.5)/rn*4
    L=np.linalg.cholesky(C);rows=[]
    for trial in range(draws):
        q=float(rng.choice(qs));R=float(rng.choice(rs));lm,ld=mu+sd*rng.normal(size=2)
        y=log_signature(model,[lm,q],R,math.exp(ld))+L@rng.normal(size=4)
        p=marginal(model,y,C,n=n,rn=rn)
        w=p["weights"];t=p["theta"][:,0];tol=1e-12*max(1,cap)
        less=w[t<q-tol].sum();equal=w[abs(t-q)<=tol].sum()
        pit=float(less+rng.random()*equal)
        rows.append(dict(model=model,trial=trial,true_q=q,true_R=R,pit=pit,central90=bool(.05<=pit<=.95)))
    return rows
