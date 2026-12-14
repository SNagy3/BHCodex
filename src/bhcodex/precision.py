"""Arbitrary-precision exterior check; units G=c=M=1."""
import mpmath as mp

def dymnikova_shift(u, extra_digits=35, max_digits=2000):
    """Resolve exponentially suppressed ISCO shift; return decimal strings.
    Requires 0<u<extremality; near-Schwarzschild outer ISCO branch only.
    """
    with mp.workdps(40):
        p=mp.mpf(str(u))
        if not 0<p<mp.mpf("1.13792241178"): raise ValueError("outside domain")
        digits=max(60,int(mp.ceil(108/(p*p*mp.log(10))))+extra_digits)
    if digits>max_digits: raise ValueError("requested precision exceeds configured limit")
    with mp.workdps(digits):
        p=mp.mpf(str(u))
        f=lambda r:1-2/r*(1-mp.exp(-r**3/(2*p*p)))
        fp=lambda r:mp.diff(f,r)
        fpp=lambda r:mp.diff(f,r,2)
        marginal=lambda r:3*f(r)*fp(r)+r*f(r)*fpp(r)-2*r*fp(r)**2
        x=mp.findroot(marginal,(mp.mpf("5.9"),mp.mpf("6.1")),tol=mp.mpf(10)**(-digits+10))
        shift=mp.sqrt(fp(x)/(2*x))*6**mp.mpf("1.5")-1
        if not shift: raise ArithmeticError("unresolved shift")
        return {"u":str(u),"digits":digits,"delta_K":mp.nstr(shift,18),
                "delta_r":mp.nstr(x-6,18),"log10_abs_delta_K":mp.nstr(mp.log10(abs(shift)),18)}
