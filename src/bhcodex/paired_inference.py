"""Paired, covariance-aware synthetic comparisons and family holdout.
All calibration and validation samples are independent, except deliberate
pairing across methods. A rejected held-out candidate is not new physics.
"""
import numpy as np
def experiments(F,H,known,held,seed=541):
    rng=np.random.default_rng(seed);results=[];cal=[];family=[]
    for sigma in [.01,.05]:
        cov=np.zeros((56,56));i=0
        for n in [8,16,16,16]:
            j=i+n;cov[i:j,i:j]=sigma**2*.65**abs(np.arange(n)[:,None]-np.arange(n));i=j
        L=np.linalg.cholesky(cov)
        def noisy(X,n):
            return X[:,None,:]+rng.normal(size=(len(X),n,56))@L.T
        calibration=noisy(F,60);validation=noisy(F,60);offgrid=noisy(H,60)
        for mode,idx in {"eight":np.arange(8),"exterior":np.arange(8,40),"interior":np.arange(40,56),"joint":np.arange(56)}.items():
            chol=np.linalg.cholesky(cov[np.ix_(idx,idx)])
            def white(x):
                shape=x.shape[:-1]
                return np.linalg.solve(chol,x[...,idx].reshape(-1,len(idx)).T).T.reshape(*shape,len(idx))
            P=white(F);C=white(calibration);Y=white(validation);Z=white(offgrid)
            def score(data,keep):
                return np.sum((data[...,None,:]-P[keep])**2,axis=-1)
            full=np.arange(len(F))
            threshold=float(np.quantile(score(C,full).min(axis=-1),.95,method="higher"))
            cal.append(dict(noise=sigma,mode=mode,threshold=threshold,calibration_n=C.shape[0]*C.shape[1]))
            for kind,data,keys in [("known",Y,known),("held",Z,held)]:
                q=score(data,full)
                for j,(m,p) in enumerate(keys):
                    for k,v in enumerate(q[j]):
                        best=np.isclose(v,v.min(),rtol=1e-10,atol=1e-12);accepted=v.min()<=threshold
                        correct=bool(best[j]) if kind=="known" else None
                        results.append(dict(noise=sigma,mode=mode,kind=kind,model=m,u=p,trial=k,rejected=not accepted,
                            true_in_set=correct,accepted_true=accepted and correct if kind=="known" else None,
                            unique_correct=bool(accepted and correct and best.sum()==1) if kind=="known" else None,best_size=int(best.sum())))
            # Omit every candidate of one parameterized family, then recalibrate.
            for m in sorted(set(x[0] for x in held)):
                drop=np.array([i for i,x in enumerate(known) if x[0]==m]);keep=np.array([i for i,x in enumerate(known) if x[0]!=m])
                t=float(np.quantile(score(C[keep],keep).min(axis=-1),.95,method="higher"))
                for kind,inds in [("omitted_family",drop),("retained_family",keep)]:
                    q=score(Y[inds],keep).min(axis=-1)
                    for pos,j in enumerate(inds):
                        for trial,v in enumerate(q[pos]):
                            family.append(dict(noise=sigma,mode=mode,omitted_model=m,kind=kind,model=known[j][0],u=known[j][1],trial=trial,rejected=bool(v>t),threshold=t))
    return results,cal,family
