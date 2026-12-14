"""Independent high-precision Dymnikova exterior differences.
Use log1p and expm1 to retain tiny differences instead of subtracting rounded lapses.
"""
import mpmath as mp
def dymnikova(q="0.4661",R="8",digits=320):
    with mp.workdps(digits):
        q=mp.mpf(q);R=mp.mpf(R);x=R**3/(2*q)
        delta_omega=mp.log1p(-(1+3*x)*mp.exp(-x))/2
        A=lambda r:1-2/r+2*mp.exp(-r**3/(2*q))/r
        Ap=lambda r:2/r**2*(1-(1+3*r**3/(2*q))*mp.exp(-r**3/(2*q)))
        rp=mp.findroot(lambda r:2*A(r)-r*Ap(r),(mp.mpf("2.9"),mp.mpf("3.1")))
        delta_b=mp.log(rp/(3*mp.sqrt(3)*mp.sqrt(A(rp))))
        return dict(q=str(q),R=str(R),digits=digits,log_frequency_difference=mp.nstr(delta_omega,30),
                    log_critical_impact_difference=mp.nstr(delta_b,30),
                    log10_abs_frequency_difference=float(mp.log10(abs(delta_omega))),
                    log10_abs_critical_impact_difference=float(mp.log10(abs(delta_b))))
