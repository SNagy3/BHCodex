"""Optional VIG Alpha.4 integration; install the pinned sibling source.
The original eight-dimensional API is unchanged. Nullable amplitudes must
not be imputed as zero. Only the declared outer turning-family prescription.
"""
import math
import numpy as np
from .response import NAMES
from .multidimensional import vector
VIG_COMMIT="fc5db5472798ef1af6fc37e57492390b5d792b57"
EXTRA=("R_star_norm","log_coefficient_norm","deficit_exponent","power_amplitude","finite_offset_norm")
EXTENDED_NAMES=NAMES+EXTRA

def extended(model,u):
    from vig.asymptotic import descriptor
    v=descriptor(model,float(u));o=descriptor("schwarzschild",0.)["finite_offset_over_M3"]
    if model=="compact_core":
        # Exact equality proven for b<1.5; do not pass unsupported model to exterior solver.
        base=dict(zip(NAMES,np.ones(len(NAMES))))
        origin="analytic compact-core equality"
    else:
        base=dict(zip(NAMES,vector(model,float(u))))
        origin="computed geometry"
    if not math.isclose(base["C_norm"],v["C_norm"],rel_tol=1e-8,abs_tol=1e-9):
        raise ValueError("cross-project volume normalization mismatch")
    return dict(model=model,u=float(u),**base,R_star_norm=v["R_star_norm"],
        log_coefficient_norm=v["log_coefficient_norm"],deficit_exponent=v["deficit_exponent"],
        power_amplitude=v["power_amplitude"],finite_offset_norm=v["finite_offset_over_M3"]/o,
        asymptotic_class=v["asymptotic_class"],maximum_order=v["maximum_order"],
        schema_version="2.0.0",vig_commit=VIG_COMMIT,origin=origin,
        prescription=v["prescription"])

def sv_inverse(Lnorm):
    from vig.asymptotic import sv_inverse as solve
    return solve(Lnorm)

def distance(a,b,keys):
    """Comparable-only distance. Refuse unlike asymptotic classes for amplitudes."""
    vals=[]
    for k in keys:
        if a[k] is None or b[k] is None:raise ValueError("inapplicable descriptor: "+k)
        if not math.isfinite(a[k]) or not math.isfinite(b[k]):raise ValueError("invalid descriptor")
        vals.append(a[k]-b[k])
    return float(np.linalg.norm(vals))
