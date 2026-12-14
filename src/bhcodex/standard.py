"""Versioned interoperability record; no upstream mutations or inferred spin."""
import math
from .geometry import K0,C0
from .integration import bhruler_export,vig_export
SCHEMA_VERSION="1.0.0"
REQUIRED=("schema_version","model","mass_msun","spin_a","spin_known","deformation_u_over_M","K_norm","C_norm","volume_prescription","source_commit","status")
def record(model,mass,spin,spin_known,u,K,C,commit,prescription="restricted_constant_radius",status="computed"):
    if not isinstance(spin_known,bool) or (spin_known and spin is None):raise ValueError("invalid spin metadata")
    if spin is not None and (not math.isfinite(spin) or abs(spin)>1):raise ValueError("invalid spin")
    if not all(math.isfinite(x) for x in (mass,u,K,C)) or mass<=0 or u<0 or K<=0 or C<0:raise ValueError("invalid numeric field")
    if not model or not commit or not prescription:raise ValueError("missing provenance")
    return dict(schema_version=SCHEMA_VERSION,model=model,mass_msun=mass,spin_a=spin,
        spin_known=spin_known,deformation_u_over_M=u,K_norm=K,C_norm=C,
        volume_prescription=prescription,source_commit=commit,status=status,
        quantity_origin="computed_geometry",**bhruler_export(mass,K),**vig_export(mass,C))
