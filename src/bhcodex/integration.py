"""Explicit, non-mutating BHRuler/VIG interface and unit conventions."""
from .geometry import K0,C0
import numpy as np

# IAU nominal solar mass parameter, SI. No assumed spins for missing data.
GM_SUN=1.3271244e20
C_LIGHT=299792458.

def physical_scales(mass_msun):
    if not np.isfinite(mass_msun) or mass_msun<=0:raise ValueError("positive mass required")
    gm=GM_SUN*mass_msun
    return gm/C_LIGHT**2,gm/C_LIGHT**3

def bhruler_export(mass_msun,K_norm):
    rg,tg=physical_scales(mass_msun)
    K=K_norm*K0
    return dict(Grav_Time_tg_s=tg,Schwarzschild_Rad_km=2*rg/1000,
        Invariant_fISCO_tg=K,Orbital_Period_s=tg/K,f_ISCO_Hz=K/tg)

def vig_export(mass_msun,C_norm):
    rg,tg=physical_scales(mass_msun)
    return dict(Ccrit_over_CR=C_norm,Ccrit_geometric_m2=C_norm*C0*rg**2,
        volume_rate_m3_per_s=C_norm*C0*rg**3/tg)
