"""Fisher information and subset selection with explicit parameter prior.
For underdetermined systems report rank; regularized logdet is not raw det.
"""
import itertools
import numpy as np
import pandas as pd

def fisher(J,cov):
    J=np.asarray(J,float);L=np.linalg.cholesky(cov)
    W=np.linalg.solve(L,J)
    return W.T@W

def subsets(J,cov,names,budget,prior_precision):
    J=np.asarray(J,float);cov=np.asarray(cov,float);P=np.asarray(prior_precision,float)
    if not 1<=budget<=len(names):raise ValueError("invalid budget")
    Lp=np.linalg.cholesky(P)
    prior_logdet=2*np.log(np.diag(Lp)).sum()
    rows=[]
    for idx in itertools.combinations(range(len(names)),budget):
        indices=list(idx);W=np.linalg.solve(np.linalg.cholesky(cov[np.ix_(indices,indices)]),J[indices])
        I=W.T@W
        _,ld=np.linalg.slogdet(P+I)
        rows.append(dict(observables=",".join(names[i] for i in idx),rank=np.linalg.matrix_rank(W),
                         information_gain_nats=.5*(ld-prior_logdet),trace=float(np.trace(I))))
    return pd.DataFrame(rows).sort_values("information_gain_nats",ascending=False)
