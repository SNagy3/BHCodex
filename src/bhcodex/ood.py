"""Held-out metric experiments, not actual instrument observations."""
import numpy as np
import pandas as pd
from .response import NAMES
from .inference import grid_posterior

def held_out(atlas,indices,held,sigma=.01,draws=100,seed=2026):
    """Nearest-library rejection diagnostic; threshold calibrated in-library.
    Empirical 95th percentile of minimum Mahalanobis residual under same
    discrete model prior. This is not a universal chi-square test.
    """
    if sigma<=0 or draws<1:raise ValueError("invalid experiment")
    cols=[NAMES[i] for i in indices];train=atlas[atlas.model!=held];truth=atlas[atlas.model==held]
    X=train[cols].to_numpy(float);Y=truth[cols].to_numpy(float)
    if not len(X) or not len(Y):raise ValueError("missing training or truth")
    rng=np.random.default_rng(seed);labels=train.model.to_numpy()
    models=np.unique(labels);prior=np.array([-np.log(len(models)*sum(labels==m)) for m in labels])
    def draw_train():
        return rng.choice(np.flatnonzero(labels==rng.choice(models)))
    def residual(obs):return np.min(np.sum(((X-obs)/sigma)**2,axis=1))
    cal=[residual(X[draw_train()]+rng.normal(0,sigma,len(cols))) for _ in range(500)]
    threshold=float(np.quantile(cal,.95));rows=[]
    for kind in ["in_library","held_out"]:
        for _ in range(draws):
            obs=(X[draw_train()] if kind=="in_library" else Y[rng.integers(len(Y))])+rng.normal(0,sigma,len(cols))
            w=grid_posterior(X,obs,np.eye(len(cols))*sigma*sigma,prior)
            pm=[sum(w[labels==m]) for m in models]
            score=residual(obs)
            rows.append(dict(held_out=held,kind=kind,observables=",".join(cols),min_chi2=score,
                rejection_threshold=threshold,rejected=score>threshold,assigned=models[np.argmax(pm)],max_model_probability=max(pm)))
    return pd.DataFrame(rows)
