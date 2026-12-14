"""Pinned read-only comparison samples from sibling repositories."""
import pytest
from bhcodex.geometry import fingerprint,MODELS,horizons
from bhcodex.integration import bhruler_export

# BHRuler main 223ac1426e6ce2b730e29aecff3b579871eb7279
# data/bh_ruler_check_2025.csv, rows 2–5; derived values, not observations.
@pytest.mark.parametrize("mass,tg,K",[
    (32.7,.000161068424532526,.010829122239356614),
    (225.,.0011082689761412337,.010829122239356613),
    (8200.,.04039024713048052,.010829122239356613),
    (9000000.,44.33075904564935,.010829122239356613)])
def test_bhruler(mass,tg,K):
    f=bhruler_export(mass,1.)
    assert f["Invariant_fISCO_tg"]==pytest.approx(K,rel=1e-12)
    assert f["Grav_Time_tg_s"]==pytest.approx(tg,rel=1e-4)

# VIG main f7d7e177f6908c18d45d08499b04e0b74733f1be
# Results/master_{hayward,bardeen}_atlas.csv; normalized u and Ccrit_over_CR.
@pytest.mark.parametrize("name,p,C",[
    ("hayward",.025,.9992592591576671),("hayward",.05,.9970370305386952),
    ("hayward",.075,.9933332593778073),("hayward",.1,.988147733097833),
    ("bardeen",0.,1.0000000000000002),("bardeen",.05,.9966666639185896),
    ("bardeen",.1,.9866664898920942),("bardeen",.15,.9699979687709509)])
def test_vig(name,p,C):
    assert fingerprint(name,p)["C_norm"]==pytest.approx(C,rel=1e-8)

@pytest.mark.parametrize("name",["hayward","bardeen","dymnikova","reissner_nordstrom","simpson_visser"])
def test_edge_horizon(name):
    m=MODELS[name];p=m.u_ext*(1-1e-8);roots=horizons(m,p)
    assert roots[-1]>0
    assert abs(m.lapse(roots[-1],p))<1e-9
